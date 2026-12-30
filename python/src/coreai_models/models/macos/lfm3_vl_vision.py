# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""LFM3-VL vision encoder + multimodal projector for CoreAI export.

Ports ``Lfm3VlVisionModel`` and ``Lfm3VlMultiModalProjector`` from Liquid's
``modeling_lfm3_vl.py`` for a FIXED single-image grid (the HF processor supports
variable resolution; the exported asset bakes one square grid, like the Qwen
``StaticVisionEncoder`` does).

Pipeline (all shapes static at export time):

- ``pixel_values`` ``[1, 3, image_size, image_size]`` f32, already
  rescale/normalized by the Swift ``ImagePreprocessor`` (mean=std=0.5 -> [-1, 1]).
- Patchify reproduces ``Lfm3VlImageProcessor.patchify`` exactly: merge-block
  order ``(grid/2, grid/2, 2, 2)`` with the temporal dim duplicated, giving
  ``patch_dim = 3 * 2 * 16 * 16 = 1536`` per patch.
- ``patchifier`` linear -> ``embedding_norm`` RMSNorm -> 14 hybrid layers
  (8 gated depthwise-conv2d + 6 bidirectional GQA with axial 2D RoPE).
- ``multi_modal_projector``: LayerNorm -> group-4 merge -> Linear -> GELU ->
  Linear -> ``[1, num_visual_tokens, text_hidden]`` f16.

Weight keys map from the checkpoint after stripping ``model.``:
``vision_tower.*`` and ``multi_modal_projector.*``. The MLP ``w1/w2/w3`` names
are remapped to the shared ``MLP`` primitive's ``gate_proj/up_proj/down_proj``.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from coreai_models.primitives.macos.mlp import MLP
from coreai_models.primitives.macos.rms_norm import RMSNorm
from coreai_models.primitives.macos.sdpa import SDPA


def _axial_rope_cos_sin(
    grid_h: int, grid_w: int, merge_size: int, head_dim: int, rope_theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Baked axial-RoPE cos/sin for one image, shape ``(num_patches, head_dim)``.

    Mirrors ``Lfm3VlVisionRotaryEmbedding`` + ``get_vision_position_ids``:
    per-patch (row, col) coordinates in merge-block order, frequencies over
    ``head_dim // 4`` per axis, recomposed as ``[h, w, h, w]``.
    """
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
    )  # (head_dim // 4,)

    hpos = torch.arange(grid_h).unsqueeze(1).expand(-1, grid_w)
    hpos = hpos.reshape(grid_h // merge_size, merge_size, grid_w // merge_size, merge_size)
    hpos = hpos.transpose(1, 2).flatten()
    wpos = torch.arange(grid_w).unsqueeze(0).expand(grid_h, -1)
    wpos = wpos.reshape(grid_h // merge_size, merge_size, grid_w // merge_size, merge_size)
    wpos = wpos.transpose(1, 2).flatten()
    position_ids = torch.stack([hpos, wpos], dim=-1).float()  # (N, 2)

    freqs = position_ids.unsqueeze(-1) * inv_freq  # (N, 2, head_dim//4)
    cos = freqs.cos()
    sin = freqs.sin()
    # recomposition_frequencies: [freq_h, freq_w] then duplicated -> (N, head_dim)
    cos = torch.cat([torch.cat([cos[:, 0], cos[:, 1]], dim=-1)] * 2, dim=-1)
    sin = torch.cat([torch.cat([sin[:, 0], sin[:, 1]], dim=-1)] * 2, dim=-1)
    return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class Lfm3VlVisionAttention(nn.Module):
    """Bidirectional GQA over one frame's patches, axial RoPE, QK RMSNorm.

    Input ``(num_patches, hidden)``; output ``(num_patches, hidden)``.
    cos/sin arrive as ``(num_patches, head_dim)`` buffers shared by all layers.
    """

    def __init__(self, config) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = hidden // self.n_heads
        self.q_proj = nn.Linear(hidden, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(self.n_heads * self.head_dim, hidden, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim, eps=config.norm_eps)
        self.k_layernorm = RMSNorm(self.head_dim, eps=config.norm_eps)
        self.sdpa = SDPA(is_causal=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        n_heads, n_kv, head_dim = self.n_heads, self.n_kv_heads, self.head_dim

        query = self.q_layernorm(
            self.q_proj(hidden_states).view(seq_length, n_heads, head_dim)
        )
        key = self.k_layernorm(
            self.k_proj(hidden_states).view(seq_length, n_kv, head_dim)
        )
        value = self.v_proj(hidden_states).view(seq_length, n_kv, head_dim)

        # HF applies vision RoPE in float32 (apply_rotary_pos_emb_vision).
        cos_u = cos.unsqueeze(1).float()  # (N, 1, head_dim)
        sin_u = sin.unsqueeze(1).float()
        query = (query.float() * cos_u + _rotate_half(query.float()) * sin_u).to(query.dtype)
        key = (key.float() * cos_u + _rotate_half(key.float()) * sin_u).to(key.dtype)

        # (N, heads, head_dim) -> (1, heads, N, head_dim); single frame.
        query = query.transpose(0, 1).unsqueeze(0)
        key = key.transpose(0, 1).unsqueeze(0)
        value = value.transpose(0, 1).unsqueeze(0)

        attn_output = self.sdpa(query, key, value)  # (1, n_heads, N, head_dim)
        attn_output = attn_output.permute(0, 2, 1, 3).reshape(seq_length, -1)
        return self.out_proj(attn_output)


class Lfm3VlVisionConv2d(nn.Module):
    """Gated depthwise 2x2-merge-aware 2D conv over one frame's patch grid.

    ``in_proj`` produces ``B * x`` gated features in merge-block order; they are
    folded into a raster ``(1, hidden, grid_h, grid_w)`` grid, convolved with a
    same-padding depthwise ``k x k`` kernel, and unfolded back.
    """

    def __init__(self, config, grid_h: int, grid_w: int, merge_size: int) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.merge = merge_size
        self.kernel = config.conv_kernel_size
        self.in_proj = nn.Linear(hidden, 3 * hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)
        # (hidden, kernel, kernel); checkpoint stores (hidden, 1, k, k).
        self.conv_weight = nn.Parameter(
            torch.zeros(hidden, self.kernel, self.kernel, dtype=torch.float32)
        )

    def _to_grid(self, gated: torch.Tensor) -> torch.Tensor:
        """Merge-block sequence ``(N, C)`` -> raster ``(1, C, grid_h, grid_w)``."""
        m, gh, gw = self.merge, self.grid_h, self.grid_w
        frames = gated.view(1, gh // m, gw // m, m, m, -1)
        frames = frames.permute(0, 5, 1, 3, 2, 4).reshape(1, -1, gh, gw)
        return frames

    def _to_sequence(self, frames: torch.Tensor) -> torch.Tensor:
        """Raster ``(1, C, grid_h, grid_w)`` -> merge-block sequence ``(N, C)``."""
        m, gh, gw = self.merge, self.grid_h, self.grid_w
        frames = frames.view(1, -1, gh // m, m, gw // m, m)
        frames = frames.permute(0, 2, 4, 3, 5, 1)
        return frames.reshape(gh * gw, -1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_b, gate_c, gate_x = self.in_proj(hidden_states).chunk(3, dim=-1)
        gated = gate_b * gate_x  # (N, C)

        grid = self._to_grid(gated)
        k = self.kernel
        pad = k // 2
        padded = F.pad(grid, (pad, pad, pad, pad))
        conv_out = torch.zeros_like(grid)
        for dy in range(k):
            for dx in range(k):
                conv_out = conv_out + padded[
                    :, :, dy : dy + self.grid_h, dx : dx + self.grid_w
                ] * self.conv_weight[:, dy, dx].view(1, -1, 1, 1)
        conv_seq = self._to_sequence(conv_out)
        return self.out_proj(gate_c * conv_seq)


class Lfm3VlVisionLayer(nn.Module):
    """Vision decoder layer: pre-norm residual around attn/conv and MLP (no sandwich)."""

    def __init__(self, config, layer_idx: int, grid_h: int, grid_w: int, merge_size: int) -> None:
        super().__init__()
        self.is_attention_layer = config.layer_types[layer_idx] == "full_attention"
        if self.is_attention_layer:
            self.self_attn = Lfm3VlVisionAttention(config)
        else:
            self.conv = Lfm3VlVisionConv2d(config, grid_h, grid_w, merge_size)
        self.feed_forward = MLP(config.hidden_size, config.intermediate_size)
        self.operator_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.operator_norm(hidden_states)
        if self.is_attention_layer:
            operator_output = self.self_attn(h, cos, sin)
        else:
            operator_output = self.conv(h)
        hidden_states = residual + operator_output
        return hidden_states + self.feed_forward(self.ffn_norm(hidden_states))


class Lfm3VlVisionModel(nn.Module):
    """Patchifier + embedding norm + 14 hybrid layers (no final norm)."""

    def __init__(self, config, grid_h: int, grid_w: int, merge_size: int) -> None:
        super().__init__()
        hidden = config.hidden_size
        patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size**2
        self.patchifier = nn.Linear(patch_dim, hidden, bias=False)
        self.embedding_norm = RMSNorm(hidden, eps=config.norm_eps)
        self.layers = nn.ModuleList(
            [
                Lfm3VlVisionLayer(config, i, grid_h, grid_w, merge_size)
                for i in range(config.num_hidden_layers)
            ]
        )

    def forward(
        self,
        patches: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        h = self.patchifier(patches)
        h = self.embedding_norm(h)
        for layer in self.layers:
            h = layer(h, cos, sin)
        return h


class Lfm3VlProjector(nn.Module):
    """Merge ``downsample_factor**2`` consecutive tokens into one language token."""

    def __init__(self, config) -> None:
        super().__init__()
        self.downsample_factor = config.downsample_factor
        vision_hidden = config.vision_config.hidden_size
        self.layer_norm = nn.LayerNorm(
            vision_hidden, eps=config.projector_layer_norm_eps
        )
        in_features = vision_hidden * self.downsample_factor**2
        self.linear_1 = nn.Linear(
            in_features, config.projector_hidden_size, bias=config.projector_bias
        )
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(
            config.projector_hidden_size,
            config.text_config.hidden_size,
            bias=config.projector_bias,
        )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        hidden_states = self.layer_norm(image_features)
        hidden_states = hidden_states.reshape(-1, self.linear_1.in_features)
        hidden_states = self.act(self.linear_1(hidden_states))
        return self.linear_2(hidden_states)


class Lfm3VlVisionEncoder(nn.Module):
    """Export wrapper: raw pixels -> patchify -> tower -> projector -> f16 features.

    Input ``pixel_values`` ``[1, 3, image_size, image_size]`` f32 (pre-normalized
    by the runtime). Output ``[1, num_visual_tokens, text_hidden]`` f16.
    """

    def __init__(
        self,
        vision_config,
        projector_config,
        *,
        image_size: int,
        patch_size: int,
        spatial_merge_size: int,
        temporal_patch_size: int,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.merge = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.grid_h = image_size // patch_size
        self.grid_w = image_size // patch_size
        if self.grid_h % spatial_merge_size or self.grid_w % spatial_merge_size:
            raise ValueError("image_size must be divisible by patch_size * merge_size")

        self.vision_tower = Lfm3VlVisionModel(
            vision_config, self.grid_h, self.grid_w, spatial_merge_size
        )
        self.multi_modal_projector = Lfm3VlProjector(projector_config)

        with torch.no_grad():
            cos, sin = _axial_rope_cos_sin(
                self.grid_h,
                self.grid_w,
                spatial_merge_size,
                vision_config.hidden_size // vision_config.num_attention_heads,
                vision_config.rope_parameters["rope_theta"],
            )
            # Baked constants, not checkpoint weights: non-persistent so
            # load_state_dict doesn't look for them in safetensors.
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def _patchify(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """``[1, 3, H, W]`` -> merge-block-order patches ``(num_patches, patch_dim)``."""
        gh, gw, m, p, t = (
            self.grid_h,
            self.grid_w,
            self.merge,
            self.patch_size,
            self.temporal_patch_size,
        )
        patches = pixel_values.reshape(1, 3, gh // m, m, p, gw // m, m, p)
        # [1, gh//m, gw//m, m, m, C, p, p] merge-block order
        patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
        # duplicate across the temporal dim (single image), then flatten
        patches = (
            patches.unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, t, -1, -1)
            .reshape(gh * gw, 3 * t * p * p)
        )
        return patches

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        patches = self._patchify(pixel_values)
        hidden = self.vision_tower(patches, self.rope_cos, self.rope_sin)
        features = self.multi_modal_projector(hidden)
        return features.unsqueeze(0).to(torch.float16)


def load_lfm3_vl_vision_from_safetensors(
    model_dir: str,
    vl_config,
    *,
    image_size: int,
) -> Lfm3VlVisionEncoder:
    """Build :class:`Lfm3VlVisionEncoder` and load vision/projector weights.

    Checkpoint keys ``model.vision_tower.*`` and ``model.multi_modal_projector.*``
    map onto the module tree after stripping ``model.``; the MLP ``w1/w2/w3``
    names become the shared ``MLP`` primitive's ``gate/up/down_proj`` and the
    depthwise ``spatial_conv`` kernel is squeezed to ``(hidden, k, k)``.
    """
    from safetensors import safe_open

    vision_config = vl_config.vision_config
    encoder = Lfm3VlVisionEncoder(
        vision_config,
        vl_config,
        image_size=image_size,
        patch_size=vision_config.patch_size,
        spatial_merge_size=vision_config.spatial_merge_size,
        temporal_patch_size=vision_config.temporal_patch_size,
    ).eval()

    state_dict: dict[str, torch.Tensor] = {}
    for filename in os.listdir(model_dir):
        if not filename.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(model_dir, filename), framework="pt") as f:
            for key in f.keys():  # noqa: SIM118
                if not (
                    key.startswith("model.vision_tower.")
                    or key.startswith("model.multi_modal_projector.")
                ):
                    continue
                new_key = key[len("model.") :]
                tensor = f.get_tensor(key)
                if ".feed_forward.w1." in new_key:
                    new_key = new_key.replace(".feed_forward.w1.", ".feed_forward.gate_proj.")
                elif ".feed_forward.w3." in new_key:
                    new_key = new_key.replace(".feed_forward.w3.", ".feed_forward.up_proj.")
                elif ".feed_forward.w2." in new_key:
                    new_key = new_key.replace(".feed_forward.w2.", ".feed_forward.down_proj.")
                elif new_key.endswith(".conv.spatial_conv.weight"):
                    new_key = new_key[: -len(".conv.spatial_conv.weight")] + ".conv.conv_weight"
                    tensor = tensor.squeeze(1)
                state_dict[new_key] = tensor.to(torch.float32)

    encoder.load_state_dict(state_dict, strict=True)
    return encoder
