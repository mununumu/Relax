# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Attention backends for a physical prefix forest."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from .types import FlexAttentionMetadata, MagiAttentionMetadata, PrefixTreeMetadata, PrefixTreePlan


class PrefixAttentionBackend(Protocol):
    def build_metadata(
        self,
        plan: PrefixTreePlan,
        *,
        padded_token_count: int,
        device: torch.device,
        process_group: dist.ProcessGroup | None,
    ) -> FlexAttentionMetadata | MagiAttentionMetadata: ...

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        metadata: FlexAttentionMetadata | MagiAttentionMetadata,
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


class FlexPrefixAttention:
    def build_metadata(
        self,
        plan: PrefixTreePlan,
        *,
        padded_token_count: int,
        device: torch.device,
        process_group: dist.ProcessGroup | None,
    ) -> FlexAttentionMetadata:
        del process_group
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


class MagiPrefixAttention:
    def build_metadata(
        self,
        plan: PrefixTreePlan,
        *,
        padded_token_count: int,
        device: torch.device,
        process_group: dist.ProcessGroup | None,
    ) -> MagiAttentionMetadata:
        del process_group
        q_ranges = []
        k_ranges = []
        attention_types = []
        segments = _tree_segments(plan)
        for query_range, ancestors in segments:
            for ancestor in ancestors:
                q_ranges.append(query_range)
                k_ranges.append(segments[ancestor][0])
                attention_types.append(0)
            q_ranges.append(query_range)
            k_ranges.append(query_range)
            attention_types.append(1)

        if padded_token_count > plan.physical_token_count:
            padding = (plan.physical_token_count, padded_token_count)
            q_ranges.append(padding)
            k_ranges.append(padding)
            attention_types.append(1)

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


def get_prefix_attention_backend(name: str) -> PrefixAttentionBackend:
    return {"flex": FlexPrefixAttention, "magi": MagiPrefixAttention}[name]()


def build_prefix_metadata(
    plan: PrefixTreePlan,
    *,
    backend_name: str,
    padded_token_count: int,
    device: torch.device,
    process_group: dist.ProcessGroup | None,
) -> PrefixTreeMetadata:
    attention = get_prefix_attention_backend(backend_name).build_metadata(
        plan,
        padded_token_count=padded_token_count,
        device=device,
        process_group=process_group,
    )
    return PrefixTreeMetadata(plan=plan, attention=attention)


class PrefixTreeCoreAttention(nn.Module):
    """Core-attention replacement; TP/SP projections remain Megatron-owned."""

    def __init__(self, backend: PrefixAttentionBackend, softmax_scale: float | None = None) -> None:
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
        return self.backend.forward(query, key, value, metadata.attention, self.softmax_scale)
