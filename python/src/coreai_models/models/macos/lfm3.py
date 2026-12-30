# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""LFM3 / LFM3-VL text decoder for CoreAI model export.

Liquid AI's LFM3 family (e.g. LFM3-VL-2B-ComputerUse): a hybrid decoder with
three layer types interleaved in a fixed pattern:

- ``conv``: Lfm3ShortConv — gated width-7 depthwise causal conv
  (``B * x`` gate, ``C * conv`` output) plus a trailing conv window state.
- ``full_attention``: GQA attention (16Q / 4KV) with per-head-dim QK RMSNorm,
  a sigmoid per-head output gate, partial RoPE (``partial_rotary_factor``
  zero-tail) and a growing KV cache.
- ``sliding_attention``: same attention with a fixed sliding window, served by
  a ring KV cache plus an explicit window mask.

Every decoder layer uses sandwich norm (``use_sandwich_norm``): the operator
(norm -> attn/conv -> post norm) and the MLP (norm -> MLP -> post norm) each
carry pre- and post-norms around a residual add.

State layout (5 tensors, forward order):

- ``keyCache`` / ``valueCache``: growing KV for ``full_attention`` layers.
- ``slidingKeyCache`` / ``slidingValueCache``: ring KV at ``sliding_window``
  capacity for ``sliding_attention`` layers.
- ``convStates``: ``(n_conv_layers, batch, conv_kernel_size - 1, hidden)``
  trailing gated-conv inputs, indexed by position among conv layers.

Sliding attention is guarded by ``prefill_mode`` like muse_glimmer: prefill
reads before writing (concat + concat mask, correct for any query_len); decode
writes first (cheaper; a multi-token step is correct only while it stays within
the ring, which the Swift engine enforces).
"""

import gc
import json
import os
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
from typing_extensions import Self, override

from coreai_models._constants import (
    CONV_STATES_NAME,
    KEY_CACHE_NAME,
    MAIN_GRAPH_NAME,
    SLIDING_KEY_CACHE_NAME,
    SLIDING_VALUE_CACHE_NAME,
    VALUE_CACHE_NAME,
)
from coreai_models.hub import BackendName, resolve_checkpoint_dir
from coreai_models.models.base import (
    BaseForCausalLM,
    EagerState,
    TraceSpec,
    load_tensors_for_keys,
    resolve_safetensors_files,
)
from coreai_models.primitives.macos.cache import (
    KVCache,
    RingKVCache,
    SSMState,
    concat_window_causal_mask,
    ring_window_causal_mask,
)
from coreai_models.primitives.macos.mlp import MLP
from coreai_models.primitives.macos.rms_norm import RMSNorm
from coreai_models.primitives.macos.rope import DecomposedRoPE
from coreai_models.primitives.macos.sdpa import SDPA

# Attention layer types that carry KV caches; everything else is a conv layer.
_ATTENTION_LAYER_TYPES = ("full_attention", "sliding_attention")


def _sliding_window_mask(
    prefill_mode: bool,
    query_len: int,
    capacity: int,
    offset: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Pick the sliding-window mask matching the ring access pattern.

    Same pairing as muse_glimmer: prefill reads before writing (concat mask);
    decode writes first (ring mask).
    """
    if prefill_mode:
        return concat_window_causal_mask(query_len, capacity, offset, window_size, device)
    return ring_window_causal_mask(query_len, capacity, offset, window_size, device)


def _growing_window_mask(
    query_len: int,
    seq_len: int,
    offset: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Sliding-window causal mask over a growing (non-ring) KV cache.

    Keys occupy absolute positions ``0..seq_len-1``; queries sit at
    ``offset..offset+query_len-1`` (the trailing ``query_len`` positions).
    Semantically identical to the ring window — the ring is only a memory
    optimization — but needs no capacity bookkeeping, so it works for both
    prefill chunks and decode steps.
    """
    q_pos = torch.arange(query_len, device=device).unsqueeze(-1) + offset
    k_pos = torch.arange(seq_len, device=device).unsqueeze(0)
    return (k_pos <= q_pos) & ((q_pos - k_pos) < window_size)


def _rope_inv_freq(rope_params: dict, head_dim: int) -> torch.Tensor:
    """LFM3 RoPE inverse frequencies in the zero-tail partial-rotation layout.

    Mirrors ``Lfm3RotaryEmbedding.compute_default_rope_parameters``: the first
    ``partial_rotary_factor * head_dim // 2`` frequencies follow the full-head
    progression and the rest are zero, leaving those rotary dims unrotated.
    Only ``rope_type == "default"`` is supported (the only type LFM3 ships).
    """
    if rope_params.get("rope_type", "default") != "default":
        raise ValueError(f"Unsupported LFM3 rope_type {rope_params.get('rope_type')!r}")
    base = rope_params["rope_theta"]
    partial_rotary_factor = rope_params.get("partial_rotary_factor", 1.0)
    rope_angles = int(partial_rotary_factor * head_dim) // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim)
    )
    return torch.cat(
        (inv_freq, torch.zeros(head_dim // 2 - rope_angles, dtype=torch.float32))
    )


class Lfm3Attention(nn.Module):
    """GQA attention with QK RMSNorm, sigmoid per-head gate and per-type RoPE.

    Handles both ``full_attention`` (growing KV cache, implicit causal mask) and
    ``sliding_attention`` (ring KV cache, explicit window mask) layers; the layer
    type selects the cache pool, mask and RoPE frequencies at construction.
    """

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cache_slot_idx: int = 0  # set by Lfm3Model.__init__ per pool

        dim = config.hidden_size
        self.n_heads = n_heads = config.num_attention_heads
        self.n_kv_heads = n_kv_heads = config.num_key_value_heads
        self.head_dim = head_dim = config.head_dim

        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, n_heads, bias=False)

        eps = config.norm_eps
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)

        layer_type = config.layer_types[layer_idx]
        # ``disable_sliding_window`` promotes sliding_attention layers to the
        # growing KV cache with a plain causal mask (the CoreAI VLM runtime
        # rejects engine-managed sliding rings). RoPE frequencies stay keyed on
        # the raw layer type, so promoted layers keep their own rotary params.
        self.is_sliding = layer_type == "sliding_attention" and not getattr(
            config, "disable_sliding_window", False
        )
        # ``sliding_window_masked`` keeps sliding semantics (own RoPE, masked
        # SDPA) but routes K/V through the growing cache under an explicit
        # window mask — identical attention to the ring, no ring state, so the
        # CoreAI VLM runtime accepts the decoder.
        self.windowed_sliding = self.is_sliding and getattr(
            config, "sliding_window_masked", False
        )
        self.sdpa = SDPA(is_causal=not self.is_sliding)

        # RoPE frequencies are per layer type (full: partial rotary, theta 1e6;
        # sliding: full rotary, theta 1e4). Kept as a plain attribute so it
        # stays constant under torch.export; moved to the input device in forward.
        # Built on CPU: __init__ runs under the meta device for weight loading.
        with torch.device("cpu"):
            inv_freq = _rope_inv_freq(config.rope_parameters[layer_type], head_dim)
        self.rope = DecomposedRoPE(dims=head_dim, inv_freq=inv_freq)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.IntTensor,
        offset: int,
        query_len: int,
        seq_len: int,
        global_cache: KVCache | None = None,
        sliding_kv_cache: RingKVCache | None = None,
        sliding_mask: torch.Tensor | None = None,
        prefill_mode: bool = False,
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        n_heads, n_kv_heads, head_dim = self.n_heads, self.n_kv_heads, self.head_dim

        # QK RMSNorm over head_dim, applied on (B, S, heads, head_dim) before
        # the head transpose, matching HF's Lfm3Attention.
        query = self.q_norm(
            self.q_proj(x).view(batch_size, query_len, n_heads, head_dim)
        ).permute(0, 2, 1, 3)
        key = self.k_norm(
            self.k_proj(x).view(batch_size, query_len, n_kv_heads, head_dim)
        ).permute(0, 2, 1, 3)
        value = (
            self.v_proj(x)
            .view(batch_size, query_len, n_kv_heads, head_dim)
            .permute(0, 2, 1, 3)
        )

        # HF applies RoPE in float32; DecomposedRoPE computes angles in f32 and
        # casts cos/sin to the input dtype, so upcast the values to match.
        rope_positions = position_ids.narrow(-1, offset, query_len)
        query = self.rope(query.float(), position_ids=rope_positions).to(query.dtype)
        key = self.rope(key.float(), position_ids=rope_positions).to(key.dtype)

        gate = torch.sigmoid(self.gate_proj(x)).unsqueeze(-1)  # (B, S, n_heads, 1)

        if self.is_sliding and sliding_kv_cache is not None:
            if prefill_mode:
                # Prefill: read before write (concat) -- writing first would
                # corrupt a multi-token chunk that still needs the evicted history.
                full_key, full_value = sliding_kv_cache.fetch_and_concat(
                    self.cache_slot_idx, key, value
                )
                attn_output = self.sdpa(
                    query=query, key=full_key, value=full_value, attn_mask=sliding_mask
                )
                sliding_kv_cache.update(
                    self.cache_slot_idx, offset, key, value, query_len=query_len
                )
            else:
                # Decode: write first (cheaper). A multi-token step is correct only
                # while offset + query_len <= capacity; Swift refuses evicting steps.
                full_key, full_value = sliding_kv_cache.update_and_fetch(
                    self.cache_slot_idx, offset, key, value, query_len=query_len
                )
                attn_output = self.sdpa(
                    query=query, key=full_key, value=full_value, attn_mask=sliding_mask
                )
        elif global_cache is not None:
            key, value = global_cache.update_and_fetch(
                self.cache_slot_idx,
                offset,
                key,
                value,
                seq_len=seq_len,
                query_len=query_len,
            )
            if self.windowed_sliding:
                attn_output = self.sdpa(
                    query, key, value, attn_mask=sliding_mask
                )
            else:
                attn_output = self.sdpa(query, key, value)
        else:
            attn_output = self.sdpa(query, key, value)

        # (B, n_heads, S, head_dim) -> (B, S, n_heads, head_dim); the per-head
        # sigmoid gate broadcasts over head_dim, then heads fold into the
        # projection input in q_proj's row-major (head, dim) layout.
        attn_output = attn_output.permute(0, 2, 1, 3)
        attn_output = (attn_output * gate).reshape(
            batch_size, query_len, n_heads * head_dim
        )
        return self.o_proj(attn_output)


class Lfm3ShortConv(nn.Module):
    """LFM3 gated short convolution: ``in_proj`` -> ``B * x`` gate -> width-7
    depthwise causal conv -> ``C *`` -> ``out_proj``.

    The conv reads a trailing window of ``conv_kernel_size - 1`` gated inputs
    held in ``convStates``; the state stores channels-last
    ``(batch, window, hidden)`` gated values, matching the ``(B, S, H)`` layout
    ``in_proj`` emits.
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.conv_kernel_size = config.conv_L_cache
        self.bias = getattr(config, "conv_bias", False)
        hidden = config.hidden_size

        self.in_proj = nn.Linear(hidden, 3 * hidden, bias=self.bias)
        self.out_proj = nn.Linear(hidden, hidden, bias=self.bias)
        # (kernel_size, hidden): element [tap, channel] is HF conv.weight[channel, 0, tap].
        self.conv_weight = nn.Parameter(
            torch.zeros(self.conv_kernel_size, hidden, dtype=torch.float32)
        )

    def forward(
        self,
        x: torch.Tensor,
        conv_cache: SSMState,
        slot_idx: int,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        window = self.conv_kernel_size - 1

        fused = self.in_proj(x)  # (B, S, 3H); HF chunks dim -2 of the transpose
        gate_b, gate_c, gate_x = fused.chunk(3, dim=-1)
        gated = gate_b * gate_x  # (B, S, H)

        # Trailing `window` gated inputs precede the new tokens.
        history = conv_cache.states.narrow(0, slot_idx, 1).squeeze(0)  # (B, window, H)
        conv_input = torch.cat([history, gated], dim=1)  # (B, window + S, H)

        # Causal depthwise conv, tap-major: output[j] = sum_tap w[tap] * input[j + tap].
        conv_out = conv_input[:, :seq_len, :] * self.conv_weight[0]
        for tap in range(1, self.conv_kernel_size):
            conv_out = conv_out + conv_input[:, tap : tap + seq_len, :] * self.conv_weight[
                tap
            ]

        conv_cache.update_states(slot_idx, conv_input[:, -window:, :])

        return self.out_proj(gate_c * conv_out)


class Lfm3DecoderLayer(nn.Module):
    """Sandwich-norm decoder layer: operator_norm -> attn/conv ->
    post_operator_norm -> residual; ffn_norm -> MLP -> post_ffn_norm -> residual."""

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.is_attention_layer = config.layer_types[layer_idx] in _ATTENTION_LAYER_TYPES

        if self.is_attention_layer:
            self.self_attn = Lfm3Attention(config, layer_idx=layer_idx)
            self.conv_slot_idx = -1
        else:
            self.conv = Lfm3ShortConv(config)
            self.attn_slot_idx = -1
            self.conv_slot_idx = 0  # set by Lfm3Model.__init__

        self.feed_forward = MLP(config.hidden_size, config.intermediate_size)

        eps = config.norm_eps
        self.operator_norm = RMSNorm(config.hidden_size, eps=eps)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=eps)
        self.post_operator_norm = RMSNorm(config.hidden_size, eps=eps)
        self.post_ffn_norm = RMSNorm(config.hidden_size, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.IntTensor,
        offset: int,
        query_len: int,
        seq_len: int,
        global_cache: KVCache | None = None,
        sliding_kv_cache: RingKVCache | None = None,
        conv_cache: SSMState | None = None,
        sliding_mask: torch.Tensor | None = None,
        prefill_mode: bool = False,
    ) -> torch.Tensor:
        residual = x
        h = self.operator_norm(x)
        if self.is_attention_layer:
            attn = self.self_attn(
                h,
                position_ids,
                offset,
                query_len,
                seq_len,
                global_cache,
                sliding_kv_cache,
                sliding_mask,
                prefill_mode,
            )
        else:
            attn = self.conv(h, conv_cache, self.conv_slot_idx)
        x = residual + self.post_operator_norm(attn)

        ffn = self.post_ffn_norm(self.feed_forward(self.ffn_norm(x)))
        return x + ffn


class Lfm3Model(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.sliding_window = config.sliding_window
        hidden_size = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                Lfm3DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.embedding_norm = RMSNorm(hidden_size, eps=config.norm_eps)

        # Assign dense cache slot indices per pool: full-attention layers share
        # the growing KV cache, sliding layers the ring, conv layers the window.
        # Windowed-sliding layers ride the growing cache too (mask does the
        # windowing), so they draw global slots.
        global_idx, sliding_idx, conv_idx = 0, 0, 0
        self.has_windowed_sliding = False
        for layer in self.layers:
            if layer.is_attention_layer:
                attn = layer.self_attn
                if attn.windowed_sliding:
                    self.has_windowed_sliding = True
                if attn.is_sliding and not attn.windowed_sliding:
                    attn.cache_slot_idx = sliding_idx
                    sliding_idx += 1
                else:
                    attn.cache_slot_idx = global_idx
                    global_idx += 1
            else:
                layer.conv_slot_idx = conv_idx
                conv_idx += 1
        self.n_global_layers = global_idx
        self.n_sliding_layers = sliding_idx
        self.n_conv_layers = conv_idx

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        global_cache: KVCache | None = None,
        sliding_kv_cache: RingKVCache | None = None,
        conv_cache: SSMState | None = None,
        prefill_mode: bool = False,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        return self.forward_hidden(
            h, position_ids, global_cache, sliding_kv_cache, conv_cache, prefill_mode
        )

    def forward_hidden(
        self,
        h: torch.Tensor,
        position_ids: torch.IntTensor,
        global_cache: KVCache | None = None,
        sliding_kv_cache: RingKVCache | None = None,
        conv_cache: SSMState | None = None,
        prefill_mode: bool = False,
    ) -> torch.Tensor:
        """Decoder stack over pre-embedded hidden states (VLM ``inputs_embeds`` path)."""
        query_len = h.shape[-2]
        seq_len = position_ids.shape[-1]
        torch._check_is_size(query_len)
        torch._check_is_size(seq_len)
        offset = seq_len - query_len
        torch._check_is_size(offset)

        sliding_mask = None
        if sliding_kv_cache is not None:
            sliding_mask = _sliding_window_mask(
                prefill_mode,
                query_len,
                sliding_kv_cache.capacity(),
                offset,
                self.sliding_window,
                h.device,
            )
        elif self.has_windowed_sliding:
            sliding_mask = _growing_window_mask(
                query_len, seq_len, offset, self.sliding_window, h.device
            )

        for layer in self.layers:
            h = layer(
                h,
                position_ids,
                offset,
                query_len,
                seq_len,
                global_cache,
                sliding_kv_cache,
                conv_cache,
                sliding_mask,
                prefill_mode,
            )
        return self.embedding_norm(h)


class Lfm3ForCausalLM(BaseForCausalLM):
    _HF_MODEL_CLASS = None

    supports_num_layers = False  # hybrid layer types: no uniform layer count
    # A flattened module derives ``prefill`` by trimming ``main``, which writes
    # the ring before attending; the ring needs prefill traced on its own.
    supports_graph_quantization = False
    exports_prefill_graph = True

    @classmethod
    def _get_reauthored_config(cls, hf_config, max_context_length=None, num_layers=None):
        if max_context_length is not None:
            hf_config.max_position_embeddings = max_context_length
        if num_layers is not None:
            hf_config.num_hidden_layers = num_layers
        return hf_config

    @override
    @classmethod
    def from_hf(
        cls,
        huggingface_model_id_or_path: str,
        max_context_length: int | None = None,
        target_dtype: torch.dtype = torch.float16,
        mmap_path: str | None = None,
        num_layers: int | None = None,
        disable_embedding_quantization: bool = False,
        backend: BackendName = "huggingface",
    ) -> Self:
        return cls.from_hf_memory_efficient(
            huggingface_model_id_or_path,
            max_context_length=max_context_length,
            target_dtype=target_dtype,
            mmap_path=mmap_path,
            num_layers=num_layers,
            hf_config_attr="text_config",
            hf_state_dict_prefix="model.language_model.",
            backend=backend,
        )

    @override
    @classmethod
    def from_hf_memory_efficient(
        cls,
        huggingface_model_id_or_path: str,
        max_context_length: int | None = None,
        target_dtype: torch.dtype = torch.float16,
        mmap_path: str | None = None,
        num_layers: int | None = None,
        hf_config_attr: str | None = "text_config",
        hf_state_dict_prefix: str = "model.language_model.",
        disable_embedding_quantization: bool = False,
        backend: BackendName = "huggingface",
    ) -> Self:
        """Load decoder weights shard-by-shard, skipping vision/projector keys.

        LFM3-VL checkpoints keep the text decoder under
        ``model.language_model.*``; vision tower, patchifier and multimodal
        projector weights are ignored entirely.
        """
        import re

        model_dir = resolve_checkpoint_dir(
            huggingface_model_id_or_path,
            backend,
            allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json"],
        )

        with open(os.path.join(model_dir, "config.json")) as f:
            raw = json.load(f)
        cfg_dict = raw.get(hf_config_attr, raw) if hf_config_attr else raw
        hf_config = SimpleNamespace(**cfg_dict) if isinstance(cfg_dict, dict) else cfg_dict

        config = cls._get_reauthored_config(hf_config, max_context_length, num_layers=num_layers)
        model = cls(config=config, model_device="meta")
        model.to(dtype=target_dtype)

        safetensors_files = resolve_safetensors_files(model_dir)

        # Only ``model.language_model.*`` keys belong to the decoder:
        #   model.language_model.layers.N.*  -> per-layer
        #   model.language_model.embed_tokens.weight / .embedding_norm.weight -> shared
        # Vision tower, patchifier and projector keys are dropped.
        prefix = hf_state_dict_prefix
        layer_pattern = re.compile(re.escape(prefix) + r"layers\.(\d+)\.")
        per_layer: dict[int, dict[str, str]] = {}
        shared: dict[str, str] = {}
        from safetensors import safe_open

        for path in safetensors_files:
            with safe_open(path, framework="pt", device="cpu") as f:
                for key in f.keys():  # noqa: SIM118
                    if not key.startswith(prefix):
                        continue
                    match = layer_pattern.match(key)
                    if match:
                        layer_idx = int(match.group(1))
                        if num_layers is not None and layer_idx >= num_layers:
                            continue
                        per_layer.setdefault(layer_idx, {})[key] = path
                    else:
                        shared[key] = path

        # Shared params (embed_tokens, embedding_norm). Strip the
        # ``model.language_model.`` prefix and re-root under ``model.``.
        shared_dict = load_tensors_for_keys(shared, target_dtype)
        normalized: dict[str, torch.Tensor] = {
            "model." + k[len(prefix) :]: v for k, v in shared_dict.items()
        }
        del shared_dict
        model.load_state_dict(normalized, assign=True, strict=False)
        del normalized
        gc.collect()

        # One layer at a time; keys arrive prefix-stripped as ``layers.N.*``.
        for layer_idx in sorted(per_layer.keys()):
            layer_key_to_file = per_layer.pop(layer_idx)
            layer_sd = load_tensors_for_keys(layer_key_to_file, target_dtype)
            del layer_key_to_file
            layer_sd = {k[len(prefix) :]: v for k, v in layer_sd.items()}
            model._mutate_state_dict(layer_sd)
            model.load_state_dict(layer_sd, assign=True, strict=False)
            del layer_sd
            gc.collect()

        meta_params = [n for n, p in model.named_parameters() if p.is_meta]
        if meta_params:
            raise RuntimeError(f"Parameters not loaded: {meta_params}")

        return model

    @override
    def _init_model(self, config) -> None:
        self.model = Lfm3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    @BaseForCausalLM.cast_logits_bfloat16_to_float16
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.IntTensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        sliding_key_cache: torch.Tensor,
        sliding_value_cache: torch.Tensor,
        conv_states: torch.Tensor,
    ) -> torch.Tensor | tuple:
        global_cache = KVCache(key_cache, value_cache)
        sliding_kv_cache = RingKVCache(sliding_key_cache, sliding_value_cache)
        conv_cache = SSMState(conv_states)
        out = self.model(
            input_ids,
            position_ids,
            global_cache,
            sliding_kv_cache,
            conv_cache,
            prefill_mode=self.prefill_mode,
        )
        if self.prefill_mode:
            return ()
        return self.lm_head(out)

    @classmethod
    @override
    def export_state_names(cls) -> dict[str, tuple[str, ...]]:
        return {
            MAIN_GRAPH_NAME: (
                KEY_CACHE_NAME,
                VALUE_CACHE_NAME,
                SLIDING_KEY_CACHE_NAME,
                SLIDING_VALUE_CACHE_NAME,
                CONV_STATES_NAME,
            )
        }

    @classmethod
    def export_state_classification(cls) -> dict[str, str]:
        return {
            KEY_CACHE_NAME: "kv_cache",
            VALUE_CACHE_NAME: "kv_cache",
            SLIDING_KEY_CACHE_NAME: "sliding_kv_cache",
            SLIDING_VALUE_CACHE_NAME: "sliding_kv_cache",
            CONV_STATES_NAME: "fixed",
        }

    # ------------------------------------------------------------------
    # Export contract: 5-state hybrid (global KV + sliding ring + conv window)
    # ------------------------------------------------------------------

    def _cache_shapes(self, config):
        """(n_full, n_sliding, n_conv) layer counts plus KV head geometry."""
        return (
            self.model.n_global_layers,
            self.model.n_sliding_layers,
            self.model.n_conv_layers,
            config.num_key_value_heads,
            config.head_dim,
        )

    @override
    def new_eager_state(
        self, *, dtype: torch.dtype, device: torch.device | str, max_seq_len: int | None = None
    ) -> EagerState:
        """Empty caches for one sequence: growing KV, ring KV and conv windows."""
        config = self.config
        ctx = max_seq_len or config.max_position_embeddings
        n_global, n_sliding, n_conv, n_kv_heads, head_dim = self._cache_shapes(config)
        with torch.device(device):
            key_cache = torch.zeros(
                n_global, 1, n_kv_heads, ctx, head_dim, dtype=dtype
            )
            value_cache = torch.zeros(
                n_global, 1, n_kv_heads, ctx, head_dim, dtype=dtype
            )
            sliding_key_cache = torch.zeros(
                n_sliding, 1, n_kv_heads, config.sliding_window, head_dim, dtype=dtype
            )
            sliding_value_cache = torch.zeros(
                n_sliding, 1, n_kv_heads, config.sliding_window, head_dim, dtype=dtype
            )
            conv_states = torch.zeros(
                n_conv, 1, config.conv_L_cache - 1, config.hidden_size, dtype=dtype
            )
        return EagerState((key_cache, value_cache, sliding_key_cache, sliding_value_cache, conv_states))

    @override
    def build_reference_inputs(
        self,
        config,
        target_dtype: torch.dtype,
        spec: TraceSpec,
    ) -> dict[str, dict[str, Any]]:
        """Reference tensors for the 5-state hybrid export.

        Global caches are dynamic at ``spec.cache_seq_len`` (grow up to context).
        Sliding caches and the conv window are STATIC -- they never grow.
        """
        n_global, n_sliding, n_conv, n_kv_heads, head_dim = self._cache_shapes(config)
        window_size = config.sliding_window

        input_ids = torch.randint(1, config.vocab_size, (1, spec.query_len), dtype=torch.int32)
        position_ids = torch.arange(spec.query_len + spec.offset, dtype=torch.int32).unsqueeze(0)

        key_cache = torch.zeros(
            n_global, 1, n_kv_heads, spec.cache_seq_len, head_dim, dtype=target_dtype
        )
        value_cache = torch.zeros(
            n_global, 1, n_kv_heads, spec.cache_seq_len, head_dim, dtype=target_dtype
        )
        sliding_key_cache = torch.zeros(
            n_sliding, 1, n_kv_heads, window_size, head_dim, dtype=target_dtype
        )
        sliding_value_cache = torch.zeros(
            n_sliding, 1, n_kv_heads, window_size, head_dim, dtype=target_dtype
        )
        conv_states = torch.zeros(
            n_conv, 1, config.conv_L_cache - 1, config.hidden_size, dtype=target_dtype
        )

        return {
            MAIN_GRAPH_NAME: {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "key_cache": key_cache,
                "value_cache": value_cache,
                "sliding_key_cache": sliding_key_cache,
                "sliding_value_cache": sliding_value_cache,
                "conv_states": conv_states,
            }
        }

    @override
    def build_dynamic_shapes(self, config, spec: TraceSpec) -> dict[str, Any]:
        """Dynamic shapes: only the growing KV caches take a dynamic seq dim."""
        max_ctx = spec.max_context_length
        seq_dim = KVCache.seq_len_dim()

        shapes: dict[str, Any] = {
            "input_ids": {1: torch.export.Dim("seq_ids", max=max_ctx - 2)},
            "position_ids": {1: torch.export.Dim("seq_pos", min=spec.query_len, max=max_ctx - 1)},
        }

        if spec.caches_are_static:
            shapes["key_cache"] = None
            shapes["value_cache"] = None
        else:
            shapes["key_cache"] = {
                seq_dim: torch.export.Dim("k_seq_len", min=spec.cache_seq_len, max=max_ctx)
            }
            shapes["value_cache"] = {
                seq_dim: torch.export.Dim("v_seq_len", min=spec.cache_seq_len, max=max_ctx)
            }

        # Sliding ring caches and the conv window are static — pinned shapes.
        shapes["sliding_key_cache"] = None
        shapes["sliding_value_cache"] = None
        shapes["conv_states"] = None

        return {MAIN_GRAPH_NAME: shapes}

    @override
    def _mutate_state_dict(self: Self, state_dict: dict[str, torch.Tensor]) -> None:
        # Keys arrive prefix-stripped as ``layers.N.*`` (per-layer slices) or raw
        # ``model.language_model.layers.N.*`` (whole-dict loads). Normalize all
        # to ``model.layers.N.*`` and rename the MLP / conv weights.
        prefix = "model.language_model."
        keys = list(state_dict.keys())
        for key in keys:
            value = state_dict.pop(key)
            if key.startswith(prefix):
                key = key[len(prefix) :]
            if key.startswith("layers.") or key in (
                "embed_tokens.weight",
                "embedding_norm.weight",
            ):
                key = "model." + key
            state_dict[key] = value

        for key in list(state_dict.keys()):
            if ".feed_forward.w1." in key:
                state_dict[key.replace(".feed_forward.w1.", ".feed_forward.gate_proj.")] = (
                    state_dict.pop(key)
                )
            elif ".feed_forward.w3." in key:
                state_dict[key.replace(".feed_forward.w3.", ".feed_forward.up_proj.")] = (
                    state_dict.pop(key)
                )
            elif ".feed_forward.w2." in key:
                state_dict[key.replace(".feed_forward.w2.", ".feed_forward.down_proj.")] = (
                    state_dict.pop(key)
                )
            elif key.endswith(".conv.conv.weight"):
                # (hidden, 1, kernel) depthwise -> (kernel, hidden) tap-major.
                state_dict[key[: -len(".conv.conv.weight")] + ".conv.conv_weight"] = (
                    state_dict.pop(key).squeeze(1).t()
                )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        super().load_state_dict(state_dict, strict=strict, assign=assign)
        if getattr(self.config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight


class Lfm3ForCausalLMEmbeddings(Lfm3ForCausalLM):
    """VLM text-decoder variant: ``forward(inputs_embeds, ...)``.

    The VLM bundle embeds tokens and scatters vision features into the embedding
    sequence itself, so the decoder consumes ``inputs_embeds`` directly. Same
    weights and state contract as :class:`Lfm3ForCausalLM`.
    """

    @override
    def export_input_names(self) -> dict[str, tuple[str, ...]]:
        _, *rest = super().export_input_names()[MAIN_GRAPH_NAME]
        return {MAIN_GRAPH_NAME: ("inputs_embeds", *rest)}

    @override
    def build_reference_inputs(
        self, config, target_dtype: torch.dtype, spec: TraceSpec
    ) -> dict[str, dict[str, Any]]:
        inputs = super().build_reference_inputs(config, target_dtype, spec)[MAIN_GRAPH_NAME]
        batch_size, query_len = inputs.pop("input_ids").shape
        inputs_embeds = torch.randn(
            batch_size, query_len, config.hidden_size, dtype=target_dtype
        )
        # First, to keep forward's parameter order.
        return {MAIN_GRAPH_NAME: {"inputs_embeds": inputs_embeds, **inputs}}

    @override
    def build_dynamic_shapes(self, config, spec: TraceSpec) -> dict[str, Any]:
        shapes = super().build_dynamic_shapes(config, spec)[MAIN_GRAPH_NAME]
        return {MAIN_GRAPH_NAME: {"inputs_embeds": shapes.pop("input_ids"), **shapes}}

    @BaseForCausalLM.cast_logits_bfloat16_to_float16
    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.IntTensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        sliding_key_cache: torch.Tensor,
        sliding_value_cache: torch.Tensor,
        conv_states: torch.Tensor,
    ) -> torch.Tensor | tuple:
        global_cache = KVCache(key_cache, value_cache)
        sliding_kv_cache = RingKVCache(sliding_key_cache, sliding_value_cache)
        conv_cache = SSMState(conv_states)
        out = self.model.forward_hidden(
            inputs_embeds,
            position_ids,
            global_cache,
            sliding_kv_cache,
            conv_cache,
            prefill_mode=self.prefill_mode,
        )
        if self.prefill_mode:
            return ()
        return self.lm_head(out)


class Lfm3ForCausalLMEmbeddingsNoSliding(Lfm3ForCausalLMEmbeddings):
    """VLM decoder variant with ``sliding_attention`` promoted to full attention.

    The CoreAI vision-language runtime rejects decoders with an
    engine-managed sliding-window cache, so this variant drops the ring states
    entirely: sliding layers read and write the growing ``keyCache`` /
    ``valueCache`` under a plain causal mask. Their RoPE frequencies are
    unchanged (still keyed on ``sliding_attention`` in ``layer_types``).

    Semantic delta vs the HF model: those layers attend beyond the 256-token
    sliding window. Set ``config.disable_sliding_window = True`` before model
    construction; the flag is read by :class:`Lfm3Attention`.
    """

    @override
    @classmethod
    def export_state_names(cls) -> dict[str, tuple[str, ...]]:
        return {MAIN_GRAPH_NAME: (KEY_CACHE_NAME, VALUE_CACHE_NAME, CONV_STATES_NAME)}

    @override
    @classmethod
    def export_state_classification(cls) -> dict[str, str]:
        return {
            KEY_CACHE_NAME: "kv_cache",
            VALUE_CACHE_NAME: "kv_cache",
            CONV_STATES_NAME: "fixed",
        }

    @override
    def new_eager_state(
        self, *, dtype: torch.dtype, device: torch.device | str, max_seq_len: int | None = None
    ) -> EagerState:
        """Empty caches: growing KV for all attention layers plus conv windows."""
        config = self.config
        ctx = max_seq_len or config.max_position_embeddings
        n_global, _, n_conv, n_kv_heads, head_dim = self._cache_shapes(config)
        with torch.device(device):
            key_cache = torch.zeros(
                n_global, 1, n_kv_heads, ctx, head_dim, dtype=dtype
            )
            value_cache = torch.zeros(
                n_global, 1, n_kv_heads, ctx, head_dim, dtype=dtype
            )
            conv_states = torch.zeros(
                n_conv, 1, config.conv_L_cache - 1, config.hidden_size, dtype=dtype
            )
        return EagerState((key_cache, value_cache, conv_states))

    @override
    def build_reference_inputs(
        self, config, target_dtype: torch.dtype, spec: TraceSpec
    ) -> dict[str, dict[str, Any]]:
        inputs = super().build_reference_inputs(config, target_dtype, spec)[MAIN_GRAPH_NAME]
        inputs.pop("sliding_key_cache")
        inputs.pop("sliding_value_cache")
        return {MAIN_GRAPH_NAME: inputs}

    @override
    def build_dynamic_shapes(self, config, spec: TraceSpec) -> dict[str, Any]:
        shapes = super().build_dynamic_shapes(config, spec)[MAIN_GRAPH_NAME]
        shapes.pop("sliding_key_cache")
        shapes.pop("sliding_value_cache")
        return {MAIN_GRAPH_NAME: shapes}

    @BaseForCausalLM.cast_logits_bfloat16_to_float16
    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.IntTensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        conv_states: torch.Tensor,
    ) -> torch.Tensor | tuple:
        out = self.model.forward_hidden(
            inputs_embeds,
            position_ids,
            KVCache(key_cache, value_cache),
            None,
            SSMState(conv_states),
            prefill_mode=self.prefill_mode,
        )
        if self.prefill_mode:
            return ()
        return self.lm_head(out)


class Lfm3ForCausalLMEmbeddingsWindowedSliding(Lfm3ForCausalLMEmbeddingsNoSliding):
    """VLM decoder variant with sliding attention as masked growing-cache reads.

    Unlike :class:`Lfm3ForCausalLMEmbeddingsNoSliding` (which promotes sliding
    layers to unbounded full attention), this variant preserves the 256-token
    sliding window exactly: sliding layers keep their own RoPE frequencies and
    attend through the growing ``keyCache``/``valueCache`` under an explicit
    window mask. The ring buffer is only a memory optimization of the same
    windowed attention, so results match the HF model while the exported state
    stays ring-free — which the CoreAI vision-language runtime requires.

    Cost: sliding layers' K/V grow to full context instead of 256 slots.
    Set ``config.sliding_window_masked = True`` before model construction.
    """
