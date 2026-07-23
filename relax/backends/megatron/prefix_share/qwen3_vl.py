# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen3-VL adapter for prefix-tree execution."""

from __future__ import annotations

from argparse import Namespace
from contextvars import ContextVar
from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
from torch import nn

from .attention import MagiPrefixExecution, PrefixTreeCoreAttention, get_prefix_attention_backend
from .types import PrefixTreePlan


@dataclass(slots=True)
class _QwenMagiContext:
    execution: MagiPrefixExecution
    packed_seq_params: Any
    attention_mask: torch.Tensor | None = None
    visual_mask: torch.Tensor | None = None
    reorganize_calls: int = 0


_magi_context: ContextVar[_QwenMagiContext | None] = ContextVar("prefix_share_magi_context", default=None)


def build_position_ids(position_ids: torch.Tensor, plan: PrefixTreePlan) -> torch.Tensor:
    positions = torch.zeros_like(position_ids)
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
    packed_seq_params = kwargs["packed_seq_params"]
    metadata = getattr(packed_seq_params, "prefix_tree_metadata", None)
    if metadata is None or getattr(packed_seq_params, "prefix_tree_execution", None) is not None:
        return args, kwargs
    kwargs["position_ids"] = build_position_ids(kwargs["position_ids"], metadata.plan)
    return args, kwargs


def _preprocess_packed_seqs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pre_process: bool = True,
    pg_collection: Any = None,
) -> tuple[torch.Tensor, Any]:
    context = _magi_context.get()
    if context is None:
        from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import model as qwen_model

        return qwen_model._relax_prefix_original_preprocess(
            input_ids,
            attention_mask,
            pre_process=pre_process,
            pg_collection=pg_collection,
        )

    context.attention_mask = attention_mask.bool()
    if input_ids.ndim == 3 and input_ids.size(-1) == 3 and input_ids.dtype == torch.long:
        input_ids = build_position_ids(input_ids.permute(2, 0, 1), context.execution.plan).permute(1, 2, 0)
    packed = input_ids[context.attention_mask]
    return context.execution.dispatch_replicated(packed).unsqueeze(0), context.packed_seq_params


def _reorganize_inputs(*args: Any, **kwargs: Any) -> tuple[Any, Any, torch.Tensor | None]:
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import model as qwen_model

    context = _magi_context.get()
    if context is None:
        return qwen_model._relax_prefix_original_reorganize(*args, **kwargs)

    context.reorganize_calls += 1
    if context.reorganize_calls == 1:
        result = qwen_model._relax_prefix_original_reorganize(*args, **kwargs)
        context.visual_mask = result[2]
        return result

    if context.visual_mask is None:
        return None, None, None
    visual_mask = context.visual_mask[context.attention_mask]
    return None, None, context.execution.dispatch_replicated(visual_mask).unsqueeze(0)


def _install_magi_layout(model: nn.Module) -> None:
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import model as qwen_model

    if not hasattr(qwen_model, "_relax_prefix_original_preprocess"):
        qwen_model._relax_prefix_original_preprocess = qwen_model.preprocess_packed_seqs
        qwen_model._relax_prefix_original_reorganize = qwen_model.reorganize_inputs
        qwen_model.preprocess_packed_seqs = _preprocess_packed_seqs
        qwen_model.reorganize_inputs = _reorganize_inputs

    original_forward = model.forward

    def prefix_forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        packed_seq_params = kwargs["packed_seq_params"]
        metadata = getattr(packed_seq_params, "prefix_tree_metadata", None)
        if metadata is None or self.pg_collection.cp.size() == 1:
            return original_forward(*args, **kwargs)

        tp_size = self.pg_collection.tp.size()
        execution = MagiPrefixExecution.create(
            plan=metadata.plan,
            cp_group=self.pg_collection.cp,
            num_heads_q=self.config.num_attention_heads // tp_size,
            num_heads_kv=max(1, self.config.num_query_groups // tp_size),
            head_dim=self.config.kv_channels,
        )
        execution.bind_packed_seq_params(packed_seq_params)
        context = _QwenMagiContext(
            execution=execution,
            packed_seq_params=packed_seq_params,
        )
        token = _magi_context.set(context)
        try:
            return original_forward(*args, **kwargs)
        finally:
            _magi_context.reset(token)

    model.forward = MethodType(prefix_forward, model)
    model.config.vision_dp_when_cp = False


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
        if args.train_prefix_share_attention_backend == "magi" and model.pg_collection.cp.size() > 1:
            _install_magi_layout(model)
