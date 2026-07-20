# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""FlexAttention and MagiAttention lowering for a prefix forest."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from .types import (
    FlexAttentionMetadata,
    MagiAttentionMetadata,
    PrefixShareBatchMetadata,
    PrefixShareLayout,
)


class PrefixAttentionBackend(Protocol):
    name: str

    def build_metadata(
        self,
        layout: PrefixShareLayout,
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
        *,
        softmax_scale: float | None,
    ) -> torch.Tensor: ...


def _validate_local_process_group(process_group: dist.ProcessGroup | None) -> None:
    if not dist.is_initialized():
        if process_group is not None:
            raise RuntimeError("a process group was provided before torch.distributed initialization")
        return
    if process_group is None:
        raise RuntimeError("Prefix Share attention requires an explicit context-parallel process group")
    if dist.get_world_size(process_group) != 1:
        raise RuntimeError("the initial Prefix Share implementation supports context parallel size one only")


def _build_component_tensors(
    layout: PrefixShareLayout, padded_token_count: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if padded_token_count < layout.real_token_count:
        raise ValueError("padded token count cannot be smaller than the compact physical stream")
    component_ids = [-1] * padded_token_count
    branch_ids = [-2] * padded_token_count
    for component_id, ranges in enumerate(layout.group_ranges):
        prefix_start, prefix_stop = ranges.prefix
        component_ids[prefix_start:prefix_stop] = [component_id] * (prefix_stop - prefix_start)
        branch_ids[prefix_start:prefix_stop] = [-1] * (prefix_stop - prefix_start)
        for branch_id, (suffix_start, suffix_stop) in enumerate(ranges.suffixes):
            component_ids[suffix_start:suffix_stop] = [component_id] * (suffix_stop - suffix_start)
            branch_ids[suffix_start:suffix_stop] = [branch_id] * (suffix_stop - suffix_start)

    if padded_token_count > layout.real_token_count:
        padding_component = len(layout.groups)
        component_ids[layout.real_token_count :] = [padding_component] * (padded_token_count - layout.real_token_count)
        branch_ids[layout.real_token_count :] = [-1] * (padded_token_count - layout.real_token_count)

    if -1 in component_ids or -2 in branch_ids:
        raise RuntimeError("Prefix Share ranges do not cover the complete physical token stream")
    return (
        torch.tensor(component_ids, dtype=torch.int32, device=device),
        torch.tensor(branch_ids, dtype=torch.int32, device=device),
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


class FlexPrefixAttentionBackend:
    name = "flex"

    def build_metadata(
        self,
        layout: PrefixShareLayout,
        *,
        padded_token_count: int,
        device: torch.device,
        process_group: dist.ProcessGroup | None,
    ) -> FlexAttentionMetadata:
        _validate_local_process_group(process_group)
        component_ids, branch_ids = _build_component_tensors(layout, padded_token_count, device)

        def forest_mask(_batch, _head, query_index, key_index):
            same_component = component_ids[query_index] == component_ids[key_index]
            query_branch = branch_ids[query_index]
            key_branch = branch_ids[key_index]
            prefix_query = query_branch == -1
            prefix_key = key_branch == -1
            prefix_edge = prefix_query & prefix_key & (key_index <= query_index)
            suffix_edge = (~prefix_query) & (prefix_key | ((query_branch == key_branch) & (key_index <= query_index)))
            return same_component & (prefix_edge | suffix_edge)

        block_mask = create_block_mask(
            forest_mask,
            B=1,
            H=None,
            Q_LEN=padded_token_count,
            KV_LEN=padded_token_count,
            device=device,
            BLOCK_SIZE=128,
            _compile=True,
        )
        return FlexAttentionMetadata(block_mask=block_mask)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        metadata: FlexAttentionMetadata | MagiAttentionMetadata,
        *,
        softmax_scale: float | None,
    ) -> torch.Tensor:
        if not isinstance(metadata, FlexAttentionMetadata):
            raise TypeError("Flex backend received non-Flex attention metadata")
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("Prefix Share Flex backend expects packed THD Q/K/V with shape [T, H, D]")
        q = query.permute(1, 0, 2).unsqueeze(0)
        k = key.permute(1, 0, 2).unsqueeze(0)
        v = value.permute(1, 0, 2).unsqueeze(0)
        output = _compiled_flex_forward(q, k, v, metadata.block_mask, softmax_scale)
        return output.squeeze(0).permute(1, 0, 2).contiguous()


class MagiPrefixAttentionBackend:
    name = "magi"

    def build_metadata(
        self,
        layout: PrefixShareLayout,
        *,
        padded_token_count: int,
        device: torch.device,
        process_group: dist.ProcessGroup | None,
    ) -> MagiAttentionMetadata:
        _validate_local_process_group(process_group)
        if padded_token_count < layout.real_token_count:
            raise ValueError("padded token count cannot be smaller than the compact physical stream")
        q_ranges: list[tuple[int, int]] = []
        k_ranges: list[tuple[int, int]] = []
        attention_types: list[int] = []

        for ranges in layout.group_ranges:
            q_ranges.append(ranges.prefix)
            k_ranges.append(ranges.prefix)
            attention_types.append(1)
            for suffix in ranges.suffixes:
                q_ranges.extend((suffix, suffix))
                k_ranges.extend((ranges.prefix, suffix))
                attention_types.extend((0, 1))

        if padded_token_count > layout.real_token_count:
            padding = (layout.real_token_count, padded_token_count)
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
        metadata: FlexAttentionMetadata | MagiAttentionMetadata,
        *,
        softmax_scale: float | None,
    ) -> torch.Tensor:
        if not isinstance(metadata, MagiAttentionMetadata):
            raise TypeError("Magi backend received non-Magi attention metadata")
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("Prefix Share Magi backend expects packed THD Q/K/V with shape [T, H, D]")

        from magi_attention.functional import flex_flash_attn_func

        output, _ = flex_flash_attn_func(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            q_ranges=metadata.q_ranges,
            k_ranges=metadata.k_ranges,
            attn_type_map=metadata.attention_types,
            softmax_scale=softmax_scale,
            auto_range_merge=False,
            pack_gqa=False,
            cat_gqa=False,
        )
        return output


def get_prefix_attention_backend(name: str) -> PrefixAttentionBackend:
    if name == "flex":
        return FlexPrefixAttentionBackend()
    if name == "magi":
        return MagiPrefixAttentionBackend()
    raise ValueError(f"unsupported Prefix Share attention backend: {name}")


class PrefixShareCoreAttention(nn.Module):
    """Megatron core-attention replacement that preserves TP/SP projections."""

    def __init__(
        self,
        backend: PrefixAttentionBackend,
        *,
        softmax_scale: float | None = None,
        expected_local_heads: tuple[int, int] | None = None,
        expected_head_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.softmax_scale = softmax_scale
        self.expected_local_heads = expected_local_heads
        self.expected_head_dim = expected_head_dim

    def get_extra_state(self) -> torch.Tensor:
        """Preserve the empty Transformer Engine core-attention checkpoint
        key."""
        return torch.empty(0, dtype=torch.uint8)

    def set_extra_state(self, state: Any) -> None:
        """Accept only the empty BF16 TE attention state used by the target
        model."""
        if state is None:
            return
        if not isinstance(state, torch.Tensor) or state.numel() != 0:
            raise RuntimeError("Prefix Share cannot load non-empty core-attention extra state")

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple[tuple[int, int, int], ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Match vanilla TE attention, which omits empty state from distributed
        checkpoints."""
        del prefix, sharded_offsets, metadata
        return {}

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        attn_mask_type: Any = None,
        attention_bias: torch.Tensor | None = None,
        packed_seq_params: Any = None,
        **_: Any,
    ) -> torch.Tensor:
        del attn_mask_type
        if attention_bias is not None:
            raise ValueError("Prefix Share attention does not support attention bias")
        if attention_mask is not None:
            raise ValueError("Prefix Share forest masking is carried by backend metadata, not attention_mask")
        metadata = getattr(packed_seq_params, "prefix_share_metadata", None)
        if not isinstance(metadata, PrefixShareBatchMetadata):
            raise RuntimeError("Prefix Share core attention requires per-microbatch metadata")
        if metadata.backend != self.backend.name:
            raise RuntimeError(
                f"Prefix Share metadata backend {metadata.backend!r} does not match {self.backend.name!r}"
            )
        if query.size(0) != metadata.padded_token_count:
            raise RuntimeError(
                f"core attention received {query.size(0)} tokens, expected {metadata.padded_token_count}"
            )
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise RuntimeError("Qwen3-VL Prefix Share core attention requires packed THD Q/K/V shaped [T, H, D]")
        if key.shape != value.shape or query.size(0) != key.size(0) or query.size(2) != key.size(2):
            raise RuntimeError(
                f"incompatible Prefix Share Q/K/V shapes: Q={tuple(query.shape)}, "
                f"K={tuple(key.shape)}, V={tuple(value.shape)}"
            )
        if query.size(1) % key.size(1) != 0:
            raise RuntimeError("Prefix Share requires an integral GQA query-to-KV head ratio")
        if self.expected_local_heads is not None:
            expected_query_heads, expected_kv_heads = self.expected_local_heads
            if query.size(1) != expected_query_heads or key.size(1) != expected_kv_heads:
                raise RuntimeError(
                    f"unexpected TP-local Prefix Share heads: Q={query.size(1)}, K/V={key.size(1)}, "
                    f"expected Q={expected_query_heads}, K/V={expected_kv_heads}"
                )
        if self.expected_head_dim is not None and query.size(2) != self.expected_head_dim:
            raise RuntimeError(
                f"unexpected Prefix Share head dimension {query.size(2)}, expected {self.expected_head_dim}"
            )
        return self.backend.forward(
            query,
            key,
            value,
            metadata.attention,
            softmax_scale=self.softmax_scale,
        )
