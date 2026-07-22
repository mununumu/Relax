# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen3-VL adapter for prefix-tree execution."""

from __future__ import annotations

from argparse import Namespace
from typing import Any

import torch
from torch import nn

from .attention import PrefixTreeCoreAttention, get_prefix_attention_backend
from .types import PrefixTreeMetadata


def build_position_ids(position_ids: torch.Tensor, metadata: PrefixTreeMetadata) -> torch.Tensor:
    positions = torch.zeros_like(position_ids)
    plan = metadata.plan
    depths = position_ids.new_tensor(plan.depths).view(1, 1, -1)
    for component in plan.components:
        start, stop = component.span
        prefix_stop = start + component.shared_prefix_length
        prefix = position_ids[:, :, start:prefix_stop]
        prefix = prefix - prefix[:, :, :1]
        positions[:, :, start:prefix_stop] = prefix
        base = prefix.amax() + 1
        positions[:, :, prefix_stop:stop] = base + depths[:, :, prefix_stop:stop] - component.shared_prefix_length
    return positions


def _position_ids_hook(
    _module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    metadata = kwargs["packed_seq_params"].prefix_tree_metadata
    kwargs["position_ids"] = build_position_ids(kwargs["position_ids"], metadata)
    return args, kwargs


class Qwen3VLPrefixAdapter:
    @staticmethod
    def supports(model: nn.Module) -> bool:
        from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel

        return isinstance(model, Qwen3VLModel)

    @staticmethod
    def install(args: Namespace, model: nn.Module) -> None:
        backend = get_prefix_attention_backend(args.train_prefix_share_attention_backend)
        language_model = model.language_model
        for layer in language_model.decoder.layers:
            attention = layer.self_attention
            attention.core_attention = PrefixTreeCoreAttention(
                backend,
                softmax_scale=getattr(attention.config, "softmax_scale", None),
            )
        language_model.register_forward_pre_hook(_position_ids_hook, with_kwargs=True)
