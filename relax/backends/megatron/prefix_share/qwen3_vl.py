# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen3-VL adapter for Prefix Share language execution."""

from __future__ import annotations

from argparse import Namespace
from typing import Any

import torch
from torch import nn

from relax.utils.logging_utils import get_logger

from .attention import PrefixShareCoreAttention, get_prefix_attention_backend
from .types import PrefixShareBatchMetadata


logger = get_logger(__name__)


def build_prefix_shared_position_ids(position_ids: torch.Tensor, metadata: PrefixShareBatchMetadata) -> torch.Tensor:
    """Convert Bridge's linear physical mRoPE positions into forest
    positions."""
    if position_ids.ndim != 3 or position_ids.size(0) != 3 or position_ids.size(1) != 1:
        raise ValueError(f"expected Qwen3-VL THD position_ids [3, 1, T], got {tuple(position_ids.shape)}")
    if position_ids.size(2) != metadata.padded_token_count:
        raise ValueError(f"position_ids contain {position_ids.size(2)} tokens, expected {metadata.padded_token_count}")

    physical_positions = torch.zeros_like(position_ids)
    for ranges in metadata.layout.group_ranges:
        prefix_start, prefix_stop = ranges.prefix
        prefix_positions = position_ids[:, :, prefix_start:prefix_stop]
        prefix_positions = prefix_positions - prefix_positions[:, :, :1]
        physical_positions[:, :, prefix_start:prefix_stop] = prefix_positions
        suffix_start_position = prefix_positions.amax() + 1
        for suffix_start, suffix_stop in ranges.suffixes:
            suffix_positions = torch.arange(
                suffix_stop - suffix_start,
                dtype=position_ids.dtype,
                device=position_ids.device,
            ).view(1, 1, -1)
            physical_positions[:, :, suffix_start:suffix_stop] = suffix_positions + suffix_start_position
    return physical_positions


def _position_ids_hook(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
    packed_seq_params = kwargs.get("packed_seq_params")
    metadata = getattr(packed_seq_params, "prefix_share_metadata", None)
    if not isinstance(metadata, PrefixShareBatchMetadata):
        raise RuntimeError("Qwen3-VL Prefix Share forward is missing per-microbatch metadata")
    position_ids = kwargs.get("position_ids")
    if not isinstance(position_ids, torch.Tensor):
        raise RuntimeError("Qwen3-VL Prefix Share requires explicit Bridge-generated mRoPE positions")
    kwargs["position_ids"] = build_prefix_shared_position_ids(position_ids, metadata)
    return args, kwargs


def install_qwen3_vl_prefix_share(args: Namespace, model: nn.Module) -> None:
    """Replace only Qwen3-VL language core attention and install mRoPE
    correction."""
    if not getattr(args, "train_prefix_share", False):
        return

    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel

    if not isinstance(model, Qwen3VLModel):
        raise TypeError(f"Prefix Share expected Qwen3VLModel, got {type(model).__name__}")
    if getattr(model, "use_dist_train", False):
        raise ValueError("Prefix Share phase one does not support distributed vision training")
    special_tokens = (model.image_token_id, model.video_token_id, model.vision_start_token_id)
    if special_tokens != (151655, 151656, 151652):
        raise ValueError(f"Prefix Share received unqualified Qwen3-VL special token ids: {special_tokens}")

    language_model = getattr(model, "language_model", None)
    decoder = getattr(language_model, "decoder", None)
    layers = getattr(decoder, "layers", None)
    if language_model is None or layers is None or not layers:
        raise TypeError("Prefix Share requires a Qwen3-VL model with a local language decoder")
    if len(layers) != args.num_layers:
        raise RuntimeError(f"Qwen3-VL language layer inventory mismatch: model={len(layers)}, args={args.num_layers}")

    backend = get_prefix_attention_backend(args.train_prefix_share_attention_backend)
    for layer_number, layer in enumerate(layers, start=1):
        self_attention = getattr(layer, "self_attention", None)
        original_core = getattr(self_attention, "core_attention", None)
        config = getattr(self_attention, "config", None)
        if original_core is None or config is None:
            raise TypeError(f"Qwen3-VL layer {layer_number} does not expose Megatron self-attention")
        if type(original_core).__name__ != "TEDotProductAttention":
            raise TypeError(
                f"Qwen3-VL layer {layer_number} expected TEDotProductAttention, got {type(original_core).__name__}"
            )
        if float(config.attention_dropout) != 0.0:
            raise ValueError("Prefix Share requires zero language attention dropout")
        if getattr(config, "softmax_type", "vanilla") != "vanilla":
            raise ValueError("Prefix Share phase one supports vanilla attention softmax only")
        if (
            config.num_attention_heads != 32
            or config.num_query_groups != 8
            or config.kv_channels != 128
            or not config.sequence_parallel
        ):
            raise ValueError("Prefix Share phase one requires the qualified Qwen3-VL-4B GQA and SP configuration")
        if getattr(self_attention, "checkpoint_core_attention", False):
            raise ValueError("Prefix Share phase one supports full uniform recompute, not selective core recompute")
        self_attention.core_attention = PrefixShareCoreAttention(
            backend,
            softmax_scale=getattr(config, "softmax_scale", None),
            expected_local_heads=(16, 4),
            expected_head_dim=128,
        )

    language_model.register_forward_pre_hook(_position_ids_hook, with_kwargs=True)
    logger.info(
        "Installed Prefix Share on %d Qwen3-VL language layers with backend=%s",
        len(layers),
        args.train_prefix_share_attention_backend,
    )
