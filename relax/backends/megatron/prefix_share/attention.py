# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Attention backends and distributed execution for a physical prefix
forest."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from .types import FlexAttentionMetadata, MagiAttentionMetadata, PrefixTreeMetadata, PrefixTreePlan


if TYPE_CHECKING:
    from magi_attention.dist_attn_runtime_mgr import DistAttnRuntimeKey
    from megatron.core.packed_seq_params import PackedSeqParams


class PrefixAttentionBackend(Protocol):
    def build_metadata(
        self,
        plan: PrefixTreePlan,
        *,
        padded_token_count: int,
        device: torch.device,
    ) -> FlexAttentionMetadata | MagiAttentionMetadata: ...

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        metadata: Any,
        softmax_scale: float | None,
    ) -> torch.Tensor: ...


def _tree_tensors(
    plan: PrefixTreePlan, padded_token_count: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    component_ids = [0] * padded_token_count
    for component_id, component in enumerate(plan.components):
        start, stop = component.span
        component_ids[start:stop] = [component_id] * (stop - start)
    component_ids[plan.physical_token_count :] = [len(plan.components)] * (
        padded_token_count - plan.physical_token_count
    )
    subtree_ends = [*plan.subtree_ends, *([padded_token_count] * (padded_token_count - plan.physical_token_count))]
    return (
        torch.tensor(component_ids, dtype=torch.int32, device=device),
        torch.tensor(subtree_ends, dtype=torch.int32, device=device),
    )


def _flex_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: Any,
    scale: float | None,
) -> torch.Tensor:
    return flex_attention(query, key, value, block_mask=block_mask, scale=scale, enable_gqa=True)


_compiled_flex_forward: Callable[..., torch.Tensor] = torch.compile(_flex_forward, dynamic=True)


class FlexPrefixBackend:
    def build_metadata(
        self,
        plan: PrefixTreePlan,
        *,
        padded_token_count: int,
        device: torch.device,
    ) -> FlexAttentionMetadata:
        component_ids, subtree_ends = _tree_tensors(plan, padded_token_count, device)

        def tree_mask(_batch, _head, query_index, key_index):
            return (
                (component_ids[query_index] == component_ids[key_index])
                & (key_index <= query_index)
                & (query_index < subtree_ends[key_index])
            )

        return FlexAttentionMetadata(
            block_mask=create_block_mask(
                tree_mask,
                B=1,
                H=None,
                Q_LEN=padded_token_count,
                KV_LEN=padded_token_count,
                device=device,
                BLOCK_SIZE=128,
                _compile=True,
            )
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        metadata: FlexAttentionMetadata,
        softmax_scale: float | None,
    ) -> torch.Tensor:
        output = _compiled_flex_forward(
            query.permute(1, 0, 2).unsqueeze(0),
            key.permute(1, 0, 2).unsqueeze(0),
            value.permute(1, 0, 2).unsqueeze(0),
            metadata.block_mask,
            softmax_scale,
        )
        return output.squeeze(0).permute(1, 0, 2).contiguous()


def _tree_segments(plan: PrefixTreePlan) -> list[tuple[tuple[int, int], tuple[int, ...]]]:
    """Split preorder nodes into maximal chains and their ancestor chains."""
    child_counts = [0] * plan.physical_token_count
    for parent in plan.parents:
        if parent >= 0:
            child_counts[parent] += 1

    segments: list[tuple[tuple[int, int], tuple[int, ...]]] = []
    node_segments = [-1] * plan.physical_token_count
    for start, parent in enumerate(plan.parents):
        if parent >= 0 and child_counts[parent] == 1:
            continue

        stop = start + 1
        while stop < plan.physical_token_count and plan.parents[stop] == stop - 1 and child_counts[stop - 1] == 1:
            stop += 1

        parent_segment = node_segments[parent] if parent >= 0 else -1
        ancestors = () if parent_segment < 0 else (*segments[parent_segment][1], parent_segment)
        segment = len(segments)
        segments.append(((start, stop), ancestors))
        node_segments[start:stop] = [segment] * (stop - start)
    return segments


def _magi_ranges(plan: PrefixTreePlan) -> list[tuple[tuple[int, int], tuple[int, int], int]]:
    segments = _tree_segments(plan)
    ranges = []
    for query_range, ancestors in segments:
        ranges.extend((query_range, segments[ancestor][0], 0) for ancestor in ancestors)
        ranges.append((query_range, query_range, 1))
    return ranges


class MagiPrefixBackend:
    def build_metadata(
        self,
        plan: PrefixTreePlan,
        *,
        padded_token_count: int,
        device: torch.device,
    ) -> MagiAttentionMetadata:
        ranges = _magi_ranges(plan)
        if padded_token_count > plan.physical_token_count:
            padding = (plan.physical_token_count, padded_token_count)
            ranges.append((padding, padding, 1))

        q_ranges, k_ranges, attention_types = zip(*ranges, strict=True)
        return MagiAttentionMetadata(
            q_ranges=torch.tensor(q_ranges, dtype=torch.int32, device=device),
            k_ranges=torch.tensor(k_ranges, dtype=torch.int32, device=device),
            attention_types=torch.tensor(attention_types, dtype=torch.int32, device=device),
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        metadata: MagiAttentionMetadata,
        softmax_scale: float | None,
    ) -> torch.Tensor:
        from magi_attention.functional import flex_flash_attn_func

        output, _ = flex_flash_attn_func(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            q_ranges=metadata.q_ranges,
            k_ranges=metadata.k_ranges,
            attn_type_map=metadata.attention_types,
            softmax_scale=softmax_scale,
            pack_gqa=False,
            cat_gqa=False,
        )
        return output


class _ScaleGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return tensor

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad * ctx.scale, None


@dataclass(slots=True)
class MagiPrefixExecution:
    """Per-forward distributed layout for one physical prefix forest."""

    plan: PrefixTreePlan
    key: DistAttnRuntimeKey
    local_physical_ids: torch.Tensor

    @classmethod
    def create(
        cls,
        plan: PrefixTreePlan,
        *,
        cp_group: dist.ProcessGroup,
        num_heads_q: int,
        num_heads_kv: int,
        head_dim: int,
    ) -> MagiPrefixExecution:
        from magi_attention.api import AttnRanges, dispatch, magi_attn_flex_key
        from magi_attention.config import DispatchConfig, DistAttnConfig

        ranges = _magi_ranges(plan)
        key = magi_attn_flex_key(
            q_ranges=AttnRanges.from_ranges([query_range for query_range, _, _ in ranges]),
            k_ranges=AttnRanges.from_ranges([key_range for _, key_range, _ in ranges]),
            attn_mask_type=["full" if attention_type == 0 else "causal" for _, _, attention_type in ranges],
            total_seqlen_q=plan.physical_token_count,
            total_seqlen_k=plan.physical_token_count,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            pad_size=0,
            cp_group_or_mesh=cp_group,
            dist_attn_config=DistAttnConfig(dispatch_config=DispatchConfig(chunk_size=128)),
        )
        local_physical_ids = dispatch(
            torch.arange(
                plan.physical_token_count,
                dtype=torch.long,
                device=plan.tokens.device,
            ),
            key,
            pad_value=plan.physical_token_count,
        )
        return cls(plan=plan, key=key, local_physical_ids=local_physical_ids)

    def bind_packed_seq_params(self, packed_seq_params: PackedSeqParams) -> None:
        total_seqlen = self.key.total_seqlen_q
        cu_seqlens = torch.tensor(
            [0, total_seqlen],
            dtype=torch.int32,
            device=self.plan.tokens.device,
        )
        packed_seq_params.cu_seqlens_q = cu_seqlens
        packed_seq_params.cu_seqlens_kv = cu_seqlens
        packed_seq_params.cu_seqlens_q_padded = cu_seqlens
        packed_seq_params.cu_seqlens_kv_padded = cu_seqlens
        packed_seq_params.max_seqlen_q = total_seqlen
        packed_seq_params.max_seqlen_kv = total_seqlen
        packed_seq_params.prefix_tree_execution = self

    def dispatch_replicated(self, tensor: torch.Tensor, pad_value: float = 0.0) -> torch.Tensor:
        from magi_attention.api import dispatch

        local = dispatch(tensor, self.key, pad_value=pad_value)
        if local.requires_grad:
            local = _ScaleGradient.apply(local, 1.0 / dist.get_world_size(self.key.cp_group))
        return local

    def attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        softmax_scale: float | None,
    ) -> torch.Tensor:
        from magi_attention.api import calc_attn

        output, _ = calc_attn(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            self.key,
            softmax_scale=softmax_scale,
        )
        return output


def get_prefix_attention_backend(name: str) -> PrefixAttentionBackend:
    return {"flex": FlexPrefixBackend, "magi": MagiPrefixBackend}[name]()


def build_prefix_metadata(
    plan: PrefixTreePlan,
    *,
    backend_name: str,
    padded_token_count: int,
    device: torch.device,
) -> PrefixTreeMetadata:
    attention = get_prefix_attention_backend(backend_name).build_metadata(
        plan,
        padded_token_count=padded_token_count,
        device=device,
    )
    return PrefixTreeMetadata(plan=plan, attention=attention)


class PrefixTreeCoreAttention(nn.Module):
    """Core-attention replacement; TP/SP projections remain Megatron-owned."""

    def __init__(
        self,
        backend: PrefixAttentionBackend,
        softmax_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.softmax_scale = softmax_scale

    def get_extra_state(self) -> torch.Tensor:
        return torch.empty(0, dtype=torch.uint8)

    def set_extra_state(self, state: Any) -> None:
        del state

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple[tuple[int, int, int], ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del prefix, sharded_offsets, metadata
        return {}

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        packed_seq_params: Any = None,
        **_: Any,
    ) -> torch.Tensor:
        del attention_mask
        metadata: PrefixTreeMetadata = packed_seq_params.prefix_tree_metadata
        execution = getattr(packed_seq_params, "prefix_tree_execution", None)
        if execution is not None:
            return execution.attention(query, key, value, self.softmax_scale)
        return self.backend.forward(query, key, value, metadata.attention, self.softmax_scale)
