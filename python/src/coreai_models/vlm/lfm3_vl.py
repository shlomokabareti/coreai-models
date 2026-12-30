# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""LFM3-VL (``lfm3_vl`` model_type) bundle export.

Liquid AI's VLM ships a hybrid text decoder (conv / full-attention /
sliding-attention layers) plus a hybrid conv+attention vision tower and an
MLP projector. This module wires both into the standard VLM bundle layout:
``<name>.aimodel`` (decoder, ``inputs_embeds`` entrypoint), ``embed.aimodel``,
``vision.aimodel``, ``tokenizer/`` and a ``metadata.json`` the Swift runner
already understands.

Differences from the shared :func:`vlm.export._run` path:

- The decoder uses ``Lfm3ForCausalLMEmbeddings`` with its faithful state
  contract: growing ``keyCache``/``valueCache`` for ``full_attention``
  layers, a 256-slot ``slidingKeyCache``/``slidingValueCache`` ring for
  ``sliding_attention`` layers, and ``convStates`` for the short convs.
  The Swift engine chunks multimodal prefill at ring boundaries and
  scatter-merges each chunk's own image rows.
- A ``prefill`` entrypoint is exported alongside ``main``.
- The vision encoder is our standalone :class:`Lfm3VlVisionEncoder`, loaded
  straight from safetensors (transformers has no ``lfm3_vl`` support).
"""

import asyncio
import json
import logging
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig

from coreai_models._constants import MAIN_GRAPH_NAME
from coreai_models.export.bundle import write_tokenizer
from coreai_models.export.macos import export_to_coreai
from coreai_models.export.metadata import build_aimodel_metadata
from coreai_models.models.base import TraceSpec
from coreai_models.models.macos.lfm3 import Lfm3ForCausalLMEmbeddings
from coreai_models.models.macos.lfm3_vl_vision import (
    load_lfm3_vl_vision_from_safetensors,
)
from coreai_models.vlm.export import (
    VLMSpec,
    export_embed_model,
    load_model_from_safetensors,
)

LFM3_VL_SPEC = VLMSpec(
    short_name="lfm3-vl",
    hf_model_id="Uddipan242/LFM3-VL-2B-ComputerUse",
    output_name="lfm3_vl_2b_computeruse",
    image_token_id=125030,  # <|image|>
    image_size=1024,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
    image_mean=(0.5, 0.5, 0.5),
    image_std=(0.5, 0.5, 0.5),
    rescale_factor=1.0,  # Swift pixels are already 0-1; (x - 0.5) / 0.5 -> [-1, 1]
    # Pad (not stretch/crop): LFM3-VL was trained with aspect-preserving
    # smart_resize, and pad keeps grounding coordinates unmapped-free.
    image_strategy="pad",
)

# Runner-visible state kinds for metadata.json `language.states`
# (Swift StateKind raw values): growing KV for full attention, ring for
# sliding attention, fixed for the conv windows.
_STATE_KINDS = {
    "keyCache": "kv_cache",
    "valueCache": "kv_cache",
    "slidingKeyCache": "sliding_cache",
    "slidingValueCache": "sliding_cache",
    "convStates": "fixed",
}


async def export_bundle(
    args,
    output_dir: Path,
    *,
    max_ctx: int,
    num_layers: int | None,
    overwrite: bool,
    compression: str = "none",
    vision_compression: str = "none",
    include_debug_info: bool,
) -> Path:
    """Full LFM3-VL bundle: text decoder + embed + tokenizer + vision + metadata."""
    spec = LFM3_VL_SPEC
    output_name = spec.output_name

    # ---- 1. Download weights + config ----
    logging.info(f"Downloading {spec.hf_model_id}...")
    model_dir = snapshot_download(
        spec.hf_model_id,
        allow_patterns=[
            "*.safetensors",
            "*.safetensors.index.json",
            "config.json",
            "tokenizer*",
            "chat_template.json",
            "*.jinja",
            "vocab.json",
            "merges.txt",
            "*.model",
        ],
    )
    raw_cfg = AutoConfig.from_pretrained(model_dir)
    text_cfg = raw_cfg.text_config
    hidden_size = text_cfg.hidden_size
    vocab_size = text_cfg.vocab_size
    logging.info(f"Text config: hidden={hidden_size}, vocab={vocab_size}, ctx={max_ctx}")

    # ---- 2. Text decoder (inputs_embeds entrypoint, 5-state hybrid contract) ----
    logging.info("Loading LFM3 text decoder from safetensors...")
    model = load_model_from_safetensors(
        model_class=Lfm3ForCausalLMEmbeddings,
        hf_config=text_cfg,
        model_dir=model_dir,
        max_ctx=max_ctx,
        num_layers=num_layers,
        dtype=torch.float16,
    )
    model = model.eval()
    logging.info("Model loaded.")

    # ---- 3. Apply quantization (text decoder only) ----
    if compression != "none":
        from coreai_models.export.compression import quantize_for_export
        from coreai_models.export.presets import get_preset

        preset = get_preset(compression)
        quant_cfg = preset.get("torch_quantization_config")
        if quant_cfg is None:
            raise ValueError(
                f"Preset '{compression}' has no torch_quantization_config. "
                "VLM text decoder quantization requires a macOS quantization preset."
            )
        quant_cfg = dict(quant_cfg)
        logging.info(f"Applying {compression} quantization to text decoder...")
        model = quantize_for_export(model, text_cfg, torch.float16, quant_cfg)
        logging.info("Quantization complete.")

    # ---- 4. Reference inputs via the model's export contract ----
    trace_spec = TraceSpec(
        max_context_length=max_ctx,
        cache_seq_len=min(model.trace_kv_cache_seq_len, max_ctx),
        batch_size=1,
    )
    reference_inputs = model.build_reference_inputs(text_cfg, torch.float16, trace_spec)
    dynamic_shapes = model.build_dynamic_shapes(text_cfg, trace_spec)
    model.validate_export_contract(reference_inputs, dynamic_shapes)
    ref = reference_inputs[MAIN_GRAPH_NAME]
    dyn = dynamic_shapes[MAIN_GRAPH_NAME]

    logging.info("Exporting text decoder to CoreAI format (5-state hybrid + prefill)...")
    program = export_to_coreai(
        model,
        ref,
        dynamic_shapes=dyn,
        input_names=model.export_input_names()[MAIN_GRAPH_NAME],
        output_names=model.export_output_names()[MAIN_GRAPH_NAME],
        state_names=model.export_state_names()[MAIN_GRAPH_NAME],
        include_debug_info=include_debug_info,
        export_prefill_graph=model.exports_prefill_graph,
        prefill_input_names=(
            model.export_prefill_input_names() if model.exports_prefill_graph else None
        ),
    )
    del model

    # ---- 4. Save decoder + embed + tokenizer + metadata ----
    bundle_path = output_dir / output_name
    bundle_path.mkdir(parents=True, exist_ok=True)
    aimodel_path = bundle_path / f"{output_name}.aimodel"
    if aimodel_path.exists():
        if not overwrite:
            raise FileExistsError(f"{aimodel_path} exists. Use --overwrite.")
        shutil.rmtree(aimodel_path)

    logging.info(f"Saving model to {aimodel_path}...")
    meta = build_aimodel_metadata(spec.hf_model_id)
    await asyncio.to_thread(program.save_asset, aimodel_path, meta)

    logging.info("Exporting embed.aimodel...")
    embed_rel = await export_embed_model(
        spec, bundle_path, model_dir, max_ctx, overwrite, include_debug_info=include_debug_info
    )
    write_tokenizer(bundle_path / "tokenizer", str(model_dir))

    metadata = {
        "metadata_version": "0.2",
        "kind": "vlm",
        "name": output_name,
        "assets": {
            "main": f"{output_name}.aimodel",
            "embedding": embed_rel,
        },
        "language": {
            "tokenizer": spec.hf_model_id,
            "vocab_size": vocab_size,
            "max_context_length": max_ctx,
            "embedded_tokenizer": True,
            "function_map": {"main": ["main"]},
            "states": _STATE_KINDS,
        },
        "vision": {
            "image_size": spec.image_size,
            "patch_size": spec.patch_size,
            "image_token_count": spec.num_visual_tokens,
            "image_token_id": spec.image_token_id,
            "image_mean": list(spec.image_mean),
            "image_std": list(spec.image_std),
            "rescale_factor": spec.rescale_factor,
            "image_strategy": spec.image_strategy,
            "include_image_info": spec.include_image_info,
        },
        "source": {
            "hf_model_id": spec.hf_model_id,
            "model_definition": "torch",
        },
    }
    with open(bundle_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logging.info(f"Text bundle complete: {bundle_path}")

    # ---- 5. Vision encoder ----
    if not args.skip_vision:
        logging.info("Exporting vision encoder...")
        await _export_vision_encoder(
            spec,
            bundle_path,
            model_dir,
            raw_cfg,
            overwrite,
            include_debug_info,
            compression=vision_compression,
        )
    return bundle_path


async def _export_vision_encoder(
    spec: VLMSpec,
    bundle_path: Path,
    model_dir: str,
    vl_config,
    overwrite: bool,
    include_debug_info: bool,
    compression: str = "none",
) -> str:
    """Export ``vision.aimodel``: pixels -> patchify -> tower -> projector -> f16."""
    logging.info("Loading LFM3-VL vision tower + projector from safetensors...")
    encoder = load_lfm3_vl_vision_from_safetensors(
        model_dir, vl_config, image_size=spec.image_size
    ).eval()

    pixel_values = torch.randn(1, 3, spec.image_size, spec.image_size, dtype=torch.float32)
    export_module = encoder
    if compression != "none":
        from coreai_models.export.compression import quantize_pytorch_model
        from coreai_models.export.presets import get_preset

        quant_cfg = get_preset(compression).get("torch_quantization_config")
        if quant_cfg is None:
            raise ValueError(
                f"Preset '{compression}' has no torch_quantization_config. "
                "Vision compression needs a weight-quantization preset (e.g. '4bit')."
            )
        logging.info(f"Applying {compression} quantization to vision encoder...")
        export_module = quantize_pytorch_model(
            encoder,
            (pixel_values,),
            {},
            dict(quant_cfg),
            cache_seq_len=1,
            state_indices=(),
        )
    num_visual_tokens = spec.num_visual_tokens
    text_hidden = vl_config.text_config.hidden_size

    with torch.no_grad():
        test_out = export_module(pixel_values)
        logging.info(
            f"Vision encoder output {tuple(test_out.shape)} {test_out.dtype}; "
            f"expected (1, {num_visual_tokens}, {text_hidden}) torch.float16"
        )
        if test_out.shape != (1, num_visual_tokens, text_hidden):
            raise RuntimeError(f"Vision output shape mismatch: {tuple(test_out.shape)}")

    program = export_to_coreai(
        export_module,
        {"pixel_values": pixel_values},
        dynamic_shapes=None,
        input_names=("pixel_values",),
        output_names=("image_features",),
        include_debug_info=include_debug_info,
    )
    del encoder, export_module

    vision_path = bundle_path / "vision.aimodel"
    if vision_path.exists():
        if not overwrite:
            raise FileExistsError(f"{vision_path} exists. Use --overwrite.")
        shutil.rmtree(vision_path)

    logging.info(f"Saving to {vision_path}...")
    build_meta = build_aimodel_metadata(spec.hf_model_id)
    await asyncio.to_thread(program.save_asset, vision_path, build_meta)

    with open(bundle_path / "metadata.json") as f:
        metadata = json.load(f)
    metadata["assets"]["vision"] = "vision.aimodel"
    with open(bundle_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logging.info("Updated metadata.json with vision asset")
    return "vision.aimodel"
