# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Deterministic identity for model-consumed training prefixes."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from relax.utils.types import Sample


PREFIX_HASH_BYTES = 32
_HASH_DOMAIN = b"relax.train-prefix-share.v1\0"
_QWEN3_VL_MEDIA_TOKEN_IDS = frozenset((151655, 151656))


def _write_size(hasher: Any, value: int) -> None:
    hasher.update(struct.pack("<Q", value))


def _update_hash(hasher: Any, value: Any) -> None:
    """Write ``value`` to ``hasher`` with an unambiguous canonical encoding."""
    if value is None:
        hasher.update(b"n")
    elif isinstance(value, bool):
        hasher.update(b"b\1" if value else b"b\0")
    elif isinstance(value, int):
        encoded = str(value).encode("ascii")
        hasher.update(b"i")
        _write_size(hasher, len(encoded))
        hasher.update(encoded)
    elif isinstance(value, float):
        hasher.update(b"f")
        hasher.update(struct.pack("<d", value))
    elif isinstance(value, str):
        encoded = value.encode("utf-8")
        hasher.update(b"s")
        _write_size(hasher, len(encoded))
        hasher.update(encoded)
    elif isinstance(value, bytes):
        hasher.update(b"y")
        _write_size(hasher, len(value))
        hasher.update(value)
    elif isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError("prefix_hash inputs must be CPU tensors")
        if value.layout != torch.strided:
            raise TypeError(f"prefix_hash does not support tensor layout {value.layout}")
        tensor = value.detach().contiguous()
        hasher.update(b"t")
        _update_hash(hasher, str(tensor.dtype))
        _update_hash(hasher, tuple(tensor.shape))
        byte_source = tensor.reshape(1) if tensor.ndim == 0 else tensor
        raw = byte_source.view(torch.uint8).numpy().tobytes()
        _write_size(hasher, len(raw))
        hasher.update(raw)
    elif isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("prefix_hash does not support object numpy arrays")
        array = np.ascontiguousarray(value)
        hasher.update(b"a")
        _update_hash(hasher, array.dtype.str)
        _update_hash(hasher, tuple(array.shape))
        raw = array.tobytes()
        _write_size(hasher, len(raw))
        hasher.update(raw)
    elif isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("prefix_hash mapping keys must be strings")
        hasher.update(b"m")
        _write_size(hasher, len(value))
        for key in sorted(value):
            _update_hash(hasher, key)
            _update_hash(hasher, value[key])
    elif isinstance(value, Sequence):
        hasher.update(b"q")
        _write_size(hasher, len(value))
        for item in value:
            _update_hash(hasher, item)
    else:
        raise TypeError(f"prefix_hash does not support values of type {type(value).__name__}")


def compute_prefix_hash(
    tokens: Sequence[int],
    prefix_length: int,
    multimodal_train_inputs: Mapping[str, Any] | None,
) -> bytes:
    """Hash the exact Qwen3-VL input state that can affect prefix hidden
    states."""
    if prefix_length <= 0 or prefix_length > len(tokens):
        raise ValueError(f"invalid prefix_length={prefix_length} for {len(tokens)} tokens")

    hasher = hashlib.sha256()
    hasher.update(_HASH_DOMAIN)
    _update_hash(hasher, prefix_length)
    _update_hash(hasher, tuple(tokens[:prefix_length]))
    _update_hash(hasher, multimodal_train_inputs)
    return hasher.digest()


def _same_prefix_value(lhs: Any, rhs: Any) -> bool:
    if type(lhs) is not type(rhs):
        return False
    if isinstance(lhs, torch.Tensor):
        return lhs.device.type == rhs.device.type == "cpu" and torch.equal(lhs, rhs)
    if isinstance(lhs, np.ndarray):
        return lhs.dtype == rhs.dtype and lhs.shape == rhs.shape and np.array_equal(lhs, rhs)
    if isinstance(lhs, Mapping):
        return lhs.keys() == rhs.keys() and all(_same_prefix_value(lhs[key], rhs[key]) for key in lhs)
    if isinstance(lhs, Sequence) and not isinstance(lhs, (str, bytes)):
        return len(lhs) == len(rhs) and all(_same_prefix_value(x, y) for x, y in zip(lhs, rhs, strict=True))
    if isinstance(lhs, float):
        return struct.pack("<d", lhs) == struct.pack("<d", rhs)
    return lhs == rhs


def _validate_supplied_hash(sample: Sample, computed: bytes) -> None:
    if sample.prefix_hash is None:
        return
    if not isinstance(sample.prefix_hash, bytes) or len(sample.prefix_hash) != PREFIX_HASH_BYTES:
        raise ValueError("Sample.prefix_hash must contain exactly 32 bytes")
    if sample.prefix_hash != computed:
        raise ValueError("Sample.prefix_hash does not match the final model-consumed prefix")


def _validate_media_boundary(sample: Sample, prefix_length: int) -> None:
    if any(token in _QWEN3_VL_MEDIA_TOKEN_IDS for token in sample.tokens[prefix_length:]):
        raise ValueError("Qwen3-VL media placeholders must be fully contained in the shared prefix")


def prepare_prefix_hashes(samples: Sequence[Sample]) -> list[bytes]:
    """Compute and validate one response-aligned hash for every rollout
    sample."""
    hashes: list[bytes | None] = [None] * len(samples)
    positions_by_native_group: dict[int, list[int]] = {}

    for position, sample in enumerate(samples):
        if sample.group_index is not None:
            positions_by_native_group.setdefault(sample.group_index, []).append(position)
        else:
            prefix_length = len(sample.tokens) - sample.response_length
            _validate_media_boundary(sample, prefix_length)
            computed = compute_prefix_hash(sample.tokens, prefix_length, sample.multimodal_train_inputs)
            _validate_supplied_hash(sample, computed)
            sample.prefix_hash = computed
            hashes[position] = computed

    for group_index, positions in positions_by_native_group.items():
        canonical = samples[positions[0]]
        prefix_length = len(canonical.tokens) - canonical.response_length
        expected = compute_prefix_hash(canonical.tokens, prefix_length, canonical.multimodal_train_inputs)
        _validate_supplied_hash(canonical, expected)
        for position in positions:
            sample = samples[position]
            sample_prefix_length = len(sample.tokens) - sample.response_length
            _validate_media_boundary(sample, sample_prefix_length)
            if (
                sample_prefix_length != prefix_length
                or sample.tokens[:sample_prefix_length] != canonical.tokens[:prefix_length]
                or not _same_prefix_value(sample.multimodal_train_inputs, canonical.multimodal_train_inputs)
            ):
                raise ValueError(f"native rollout group {group_index} has inconsistent model-consumed prefixes")
            _validate_supplied_hash(sample, expected)
            sample.prefix_hash = expected
            hashes[position] = expected

    if any(value is None for value in hashes):
        raise RuntimeError("internal error: incomplete prefix_hash preparation")
    return [value for value in hashes if value is not None]
