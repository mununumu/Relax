# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class PrefixGroup:
    """Responses with one identical prefix in a finalized model microbatch."""

    prefix_hash: bytes
    prefix_length: int
    response_positions: tuple[int, ...]
    suffix_lengths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PrefixGroupRanges:
    """Physical half-open token ranges for one prefix tree component."""

    prefix: tuple[int, int]
    suffixes: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class PrefixShareLayout:
    """Compact token layout and logical predictor mapping for one
    microbatch."""

    groups: tuple[PrefixGroup, ...]
    group_ranges: tuple[PrefixGroupRanges, ...]
    physical_tokens: torch.Tensor
    predictor_indices: tuple[torch.Tensor, ...]
    canonical_response_positions: tuple[int, ...]

    @property
    def real_token_count(self) -> int:
        return self.physical_tokens.numel()


@dataclass(frozen=True, slots=True)
class FlexAttentionMetadata:
    block_mask: Any


@dataclass(frozen=True, slots=True)
class MagiAttentionMetadata:
    q_ranges: torch.Tensor
    k_ranges: torch.Tensor
    attention_types: torch.Tensor


@dataclass(frozen=True, slots=True)
class PrefixShareBatchMetadata:
    """Immutable per-microbatch carrier captured by forward and recompute."""

    layout: PrefixShareLayout
    backend: str
    padded_token_count: int
    attention: FlexAttentionMetadata | MagiAttentionMetadata
