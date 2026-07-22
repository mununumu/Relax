# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class PrefixTreeComponent:
    """One independent tree in the packed physical forest."""

    span: tuple[int, int]
    shared_prefix_length: int
    canonical_sample: int


@dataclass(frozen=True, slots=True)
class PrefixTreePlan:
    """Model-independent physical representation of logical trajectories."""

    tokens: torch.Tensor
    parents: tuple[int, ...]
    subtree_ends: tuple[int, ...]
    depths: tuple[int, ...]
    multiplicities: tuple[int, ...]
    response_logit_indices: tuple[torch.Tensor, ...]
    components: tuple[PrefixTreeComponent, ...]

    @property
    def physical_token_count(self) -> int:
        return self.tokens.numel()


@dataclass(frozen=True, slots=True)
class FlexAttentionMetadata:
    block_mask: Any


@dataclass(frozen=True, slots=True)
class MagiAttentionMetadata:
    q_ranges: torch.Tensor
    k_ranges: torch.Tensor
    attention_types: torch.Tensor


@dataclass(frozen=True, slots=True)
class PrefixTreeMetadata:
    """Per-microbatch execution metadata shared by forward and recompute."""

    plan: PrefixTreePlan
    attention: FlexAttentionMetadata | MagiAttentionMetadata
