# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Microbatch-local grouping and physical token compaction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from relax.utils.training.prefix_hash import PREFIX_HASH_BYTES

from .types import PrefixGroup, PrefixGroupRanges, PrefixShareLayout


def _as_hash(value: bytes | torch.Tensor) -> bytes:
    if isinstance(value, bytes):
        result = value
    elif isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError("prefix_hash metadata must remain on CPU until microbatch grouping")
        if value.dtype != torch.uint8 or value.ndim != 1:
            raise ValueError("prefix_hash tensor must have shape [32] and dtype torch.uint8")
        result = value.numpy().tobytes()
    else:
        raise TypeError(f"unsupported prefix_hash value: {type(value).__name__}")
    if len(result) != PREFIX_HASH_BYTES:
        raise ValueError(f"prefix_hash must contain {PREFIX_HASH_BYTES} bytes")
    return result


def build_prefix_groups(
    prefix_hashes: Sequence[bytes | torch.Tensor],
    total_lengths: Sequence[int],
    response_lengths: Sequence[int],
) -> tuple[PrefixGroup, ...]:
    """Group finalized microbatch responses by hash in stable first-seen
    order."""
    if not (len(prefix_hashes) == len(total_lengths) == len(response_lengths)):
        raise ValueError("prefix hashes and logical lengths must have the same number of responses")
    if len(prefix_hashes) == 0:
        raise ValueError("Prefix Share does not accept an empty microbatch")

    mutable_groups: dict[bytes, tuple[int, list[int], list[int]]] = {}
    for response_position, (raw_hash, total_length, suffix_length) in enumerate(
        zip(prefix_hashes, total_lengths, response_lengths, strict=True)
    ):
        prefix_hash = _as_hash(raw_hash)
        prefix_length = int(total_length) - int(suffix_length)
        if prefix_length <= 0 or suffix_length <= 0:
            raise ValueError(
                f"invalid logical lengths at response position {response_position}: "
                f"total={total_length}, response={suffix_length}"
            )
        existing = mutable_groups.get(prefix_hash)
        if existing is None:
            mutable_groups[prefix_hash] = (prefix_length, [response_position], [int(suffix_length)])
        else:
            expected_prefix_length, positions, suffix_lengths = existing
            if prefix_length != expected_prefix_length:
                raise ValueError("identical prefix_hash values produced different prefix boundaries")
            positions.append(response_position)
            suffix_lengths.append(int(suffix_length))

    return tuple(
        PrefixGroup(
            prefix_hash=prefix_hash,
            prefix_length=prefix_length,
            response_positions=tuple(response_positions),
            suffix_lengths=tuple(suffix_lengths),
        )
        for prefix_hash, (prefix_length, response_positions, suffix_lengths) in mutable_groups.items()
    )


def compact_prefix_shared_tokens(tokens: Sequence[torch.Tensor], groups: tuple[PrefixGroup, ...]) -> PrefixShareLayout:
    """Create one physical forest and predictor map without copying logical
    loss data."""
    if not tokens or not groups:
        raise ValueError("tokens and groups must be non-empty")

    expected_positions = list(range(len(tokens)))
    actual_positions = sorted(position for group in groups for position in group.response_positions)
    if actual_positions != expected_positions:
        raise ValueError("PrefixGroup response positions must cover the logical microbatch exactly once")

    physical_parts: list[torch.Tensor] = []
    group_ranges: list[PrefixGroupRanges] = []
    predictor_indices: list[torch.Tensor | None] = [None] * len(tokens)
    canonical_positions: list[int] = []
    physical_offset = 0

    for group in groups:
        canonical_position = group.response_positions[0]
        canonical_positions.append(canonical_position)
        canonical_tokens = tokens[canonical_position]
        prefix_start = physical_offset
        prefix_stop = prefix_start + group.prefix_length
        physical_parts.append(canonical_tokens[: group.prefix_length])
        physical_offset = prefix_stop

        suffix_ranges: list[tuple[int, int]] = []
        for response_position, suffix_length in zip(group.response_positions, group.suffix_lengths, strict=True):
            logical_tokens = tokens[response_position]
            if logical_tokens.ndim != 1 or logical_tokens.numel() != group.prefix_length + suffix_length:
                raise ValueError(f"token length mismatch at response position {response_position}")
            suffix_start = physical_offset
            suffix_stop = suffix_start + suffix_length
            physical_parts.append(logical_tokens[-suffix_length:])
            physical_offset = suffix_stop
            suffix_ranges.append((suffix_start, suffix_stop))

            predictors = torch.cat(
                [
                    torch.tensor([prefix_stop - 1], dtype=torch.long, device=logical_tokens.device),
                    torch.arange(suffix_start, suffix_stop - 1, dtype=torch.long, device=logical_tokens.device),
                ]
            )
            predictor_indices[response_position] = predictors

        group_ranges.append(PrefixGroupRanges(prefix=(prefix_start, prefix_stop), suffixes=tuple(suffix_ranges)))

    if any(indices is None for indices in predictor_indices):
        raise RuntimeError("internal error: incomplete Prefix Share predictor mapping")

    return PrefixShareLayout(
        groups=groups,
        group_ranges=tuple(group_ranges),
        physical_tokens=torch.cat(physical_parts),
        predictor_indices=tuple(indices for indices in predictor_indices if indices is not None),
        canonical_response_positions=tuple(canonical_positions),
    )


def select_prefix_shared_multimodal_inputs(
    multimodal_inputs: Sequence[dict[str, Any] | None] | None,
    layout: PrefixShareLayout,
) -> list[dict[str, Any] | None] | None:
    """Select the canonical image payload that accompanies each physical
    prefix."""
    if multimodal_inputs is None:
        return None
    if len(multimodal_inputs) != len(layout.predictor_indices):
        raise ValueError("multimodal inputs must be response-aligned")

    selected: list[dict[str, Any] | None] = []
    for position in layout.canonical_response_positions:
        item = multimodal_inputs[position]
        # A logical-row image mask has the old [prefix, suffix] shape. Let the
        # Bridge derive the physical mask from compact input_ids instead.
        selected.append(
            None if item is None else {key: value for key, value in item.items() if key != "image_input_mask"}
        )
    unsupported_keys = {"pixel_values_videos", "video_grid_thw", "video_input_mask", "audio_values"}
    for item in selected:
        if item is not None and unsupported_keys.intersection(item):
            raise ValueError("the initial Prefix Share Qwen3-VL path supports images only")
    return selected
