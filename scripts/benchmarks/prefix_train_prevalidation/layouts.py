# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor


Layout = Literal["dense", "shared"]


@dataclass(frozen=True)
class PrefixTreePlan:
    """Immutable physical-layout and attention plan for one response group."""

    prompt_length: int
    response_lengths: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.prompt_length <= 0:
            raise ValueError(f"prompt_length must be positive, got {self.prompt_length}")
        if not self.response_lengths:
            raise ValueError("response_lengths must contain at least one branch")
        if any(length <= 0 for length in self.response_lengths):
            raise ValueError(f"response lengths must be positive, got {self.response_lengths}")

    @classmethod
    def uniform(cls, prompt_length: int, response_length: int, group_size: int) -> "PrefixTreePlan":
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        return cls(prompt_length=prompt_length, response_lengths=(response_length,) * group_size)

    @property
    def group_size(self) -> int:
        return len(self.response_lengths)

    @property
    def response_tokens(self) -> int:
        return sum(self.response_lengths)

    @property
    def dense_tokens(self) -> int:
        return self.group_size * self.prompt_length + self.response_tokens

    @property
    def shared_tokens(self) -> int:
        return self.prompt_length + self.response_tokens

    @property
    def dense_valid_edges(self) -> int:
        return sum(self._causal_edges(self.prompt_length + length) for length in self.response_lengths)

    @property
    def shared_valid_edges(self) -> int:
        prefix_edges = self._causal_edges(self.prompt_length)
        suffix_edges = sum(
            self.prompt_length * length + self._causal_edges(length) for length in self.response_lengths
        )
        return prefix_edges + suffix_edges

    @property
    def dense_cu_seqlens(self) -> tuple[int, ...]:
        offsets = [0]
        for length in self.response_lengths:
            offsets.append(offsets[-1] + self.prompt_length + length)
        return tuple(offsets)

    @property
    def shared_suffix_ranges(self) -> tuple[tuple[int, int], ...]:
        ranges = []
        start = self.prompt_length
        for length in self.response_lengths:
            ranges.append((start, start + length))
            start += length
        return tuple(ranges)

    @property
    def suffix_cu_seqlens(self) -> tuple[int, ...]:
        offsets = [0]
        for length in self.response_lengths:
            offsets.append(offsets[-1] + length)
        return tuple(offsets)

    @property
    def suffix_kv_cu_seqlens(self) -> tuple[int, ...]:
        offsets = [0]
        for length in self.response_lengths:
            offsets.append(offsets[-1] + self.prompt_length + length)
        return tuple(offsets)

    def token_count(self, layout: Layout) -> int:
        return self.dense_tokens if layout == "dense" else self.shared_tokens

    def logical_position_ids(self, layout: Layout, *, device: torch.device | str | None = None) -> Tensor:
        """Return Qwen3-VL text MRoPE positions in [3, 1, T] form."""

        positions: list[Tensor] = []
        if layout == "dense":
            for response_length in self.response_lengths:
                positions.append(torch.arange(self.prompt_length + response_length, device=device, dtype=torch.long))
        else:
            positions.append(torch.arange(self.prompt_length, device=device, dtype=torch.long))
            for response_length in self.response_lengths:
                positions.append(
                    torch.arange(
                        self.prompt_length,
                        self.prompt_length + response_length,
                        device=device,
                        dtype=torch.long,
                    )
                )
        flat = torch.cat(positions)
        return flat.view(1, 1, -1).expand(3, -1, -1).contiguous()

    def predictor_indices(self, layout: Layout, *, device: torch.device | str | None = None) -> Tensor:
        """Return the n*R hidden states that predict response tokens."""

        indices: list[Tensor] = []
        if layout == "dense":
            branch_start = 0
            for response_length in self.response_lengths:
                first = branch_start + self.prompt_length - 1
                indices.append(torch.arange(first, first + response_length, device=device, dtype=torch.long))
                branch_start += self.prompt_length + response_length
        else:
            last_prefix = self.prompt_length - 1
            for (suffix_start, _), response_length in zip(
                self.shared_suffix_ranges, self.response_lengths, strict=True
            ):
                branch_indices = [torch.tensor([last_prefix], device=device, dtype=torch.long)]
                if response_length > 1:
                    branch_indices.append(
                        torch.arange(suffix_start, suffix_start + response_length - 1, device=device, dtype=torch.long)
                    )
                indices.append(torch.cat(branch_indices))
        return torch.cat(indices)

    def branch_token_indices(self, layout: Layout, branch: int, *, device: torch.device | str | None = None) -> Tensor:
        """Map one logical [prefix, suffix_i] branch to physical hidden
        states."""

        if not 0 <= branch < self.group_size:
            raise IndexError(f"branch {branch} is outside [0, {self.group_size})")
        if layout == "dense":
            start = self.dense_cu_seqlens[branch]
            end = self.dense_cu_seqlens[branch + 1]
            return torch.arange(start, end, device=device, dtype=torch.long)
        suffix_start, suffix_end = self.shared_suffix_ranges[branch]
        return torch.cat(
            (
                torch.arange(self.prompt_length, device=device, dtype=torch.long),
                torch.arange(suffix_start, suffix_end, device=device, dtype=torch.long),
            )
        )

    def suffix_kv_indices(self, *, device: torch.device | str | None = None) -> Tensor:
        """K/V gather for the rectangular suffix TE call."""

        prefix = torch.arange(self.prompt_length, device=device, dtype=torch.long)
        pieces: list[Tensor] = []
        for start, end in self.shared_suffix_ranges:
            pieces.extend((prefix, torch.arange(start, end, device=device, dtype=torch.long)))
        return torch.cat(pieces)

    def shared_branch_ids(self, *, device: torch.device | str | None = None) -> Tensor:
        """Return -1 for prefix tokens and the branch id for suffix tokens."""

        result = torch.full((self.shared_tokens,), -1, device=device, dtype=torch.int32)
        for branch, (start, end) in enumerate(self.shared_suffix_ranges):
            result[start:end] = branch
        return result

    def tree_boundaries_are_aligned(self, block_size: int) -> bool:
        """Whether every prefix/suffix partition boundary is block aligned."""

        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        boundaries = [0, self.prompt_length]
        for start, end in self.shared_suffix_ranges:
            boundaries.extend((start, end))
        return all(boundary % block_size == 0 for boundary in boundaries)

    def tree_attention_mask(self, *, device: torch.device | str | None = None) -> Tensor:
        """Return TE arbitrary mask [1, 1, T, T], where True means masked."""

        mask = torch.ones((self.shared_tokens, self.shared_tokens), device=device, dtype=torch.bool)
        prefix_causal = torch.ones((self.prompt_length, self.prompt_length), device=device, dtype=torch.bool).triu_(
            diagonal=1
        )
        mask[: self.prompt_length, : self.prompt_length] = prefix_causal
        for start, end in self.shared_suffix_ranges:
            mask[start:end, : self.prompt_length] = False
            suffix_length = end - start
            mask[start:end, start:end] = torch.ones(
                (suffix_length, suffix_length), device=device, dtype=torch.bool
            ).triu_(diagonal=1)
        return mask.view(1, 1, self.shared_tokens, self.shared_tokens)

    def magi_ranges(self, *, device: torch.device | str | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Return q ranges, k ranges, and attention types for local Magi
        FFA."""

        q_ranges = [[0, self.prompt_length]]
        k_ranges = [[0, self.prompt_length]]
        attention_types = [1]
        for start, end in self.shared_suffix_ranges:
            q_ranges.extend(([start, end], [start, end]))
            k_ranges.extend(([0, self.prompt_length], [start, end]))
            attention_types.extend((0, 1))
        return (
            torch.tensor(q_ranges, device=device, dtype=torch.int32),
            torch.tensor(k_ranges, device=device, dtype=torch.int32),
            torch.tensor(attention_types, device=device, dtype=torch.int32),
        )

    def dense_magi_ranges(self, *, device: torch.device | str | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Return independent causal ranges for the duplicated dense layout."""

        ranges = [
            [self.dense_cu_seqlens[branch], self.dense_cu_seqlens[branch + 1]] for branch in range(self.group_size)
        ]
        range_tensor = torch.tensor(ranges, device=device, dtype=torch.int32)
        return (
            range_tensor,
            range_tensor.clone(),
            torch.ones(self.group_size, device=device, dtype=torch.int32),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "prompt_length": self.prompt_length,
            "response_lengths": list(self.response_lengths),
            "group_size": self.group_size,
            "response_tokens": self.response_tokens,
            "dense_tokens": self.dense_tokens,
            "shared_tokens": self.shared_tokens,
            "shared_dense_token_ratio": self.shared_tokens / self.dense_tokens,
            "dense_valid_edges": self.dense_valid_edges,
            "shared_valid_edges": self.shared_valid_edges,
            "shared_dense_edge_ratio": self.shared_valid_edges / self.dense_valid_edges,
        }

    @staticmethod
    def _causal_edges(length: int) -> int:
        return length * (length + 1) // 2
