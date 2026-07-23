# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Recover logical response values from a distributed physical prefix tree."""

from __future__ import annotations

import math
from argparse import Namespace
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import torch
from torch.distributed.nn.functional import all_reduce

from relax.backends.megatron.cp_utils import slice_log_prob_with_cp
from relax.utils.training.ppo_utils import calculate_log_probs_and_entropy
from relax.utils.types import RolloutBatch


if TYPE_CHECKING:
    from .attention import MagiPrefixExecution


def iter_local_response_indices(
    execution: MagiPrefixExecution,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield locally owned physical rows and logical response offsets."""
    local_physical_ids = execution.local_physical_ids
    local_rows = torch.arange(local_physical_ids.numel(), dtype=torch.long, device=local_physical_ids.device)
    valid = local_physical_ids < execution.plan.physical_token_count
    physical_to_local = torch.full(
        (execution.plan.physical_token_count,),
        -1,
        dtype=torch.long,
        device=local_physical_ids.device,
    )
    physical_to_local[local_physical_ids[valid]] = local_rows[valid]

    for response_map in execution.plan.response_logit_indices:
        response_rows = physical_to_local.index_select(0, response_map)
        response_offsets = torch.nonzero(response_rows >= 0, as_tuple=False).squeeze(1)
        yield response_rows.index_select(0, response_offsets), response_offsets


def recover_distributed_values(
    execution: MagiPrefixExecution,
    local_values: Sequence[torch.Tensor],
    response_offsets: Sequence[torch.Tensor],
    response_lengths: Sequence[int],
) -> list[torch.Tensor]:
    """Restore logical responses with one ordered differentiable collective."""
    logical_shapes = [
        (length, *values.shape[1:]) for values, length in zip(local_values, response_lengths, strict=True)
    ]
    logical_sizes = [math.prod(shape) for shape in logical_shapes]
    flat_values = torch.cat([values.reshape(-1) for values in local_values])
    flat_offsets = []
    base = 0
    for values, offsets, logical_size in zip(local_values, response_offsets, logical_sizes, strict=True):
        feature_size = math.prod(values.shape[1:])
        feature_offsets = torch.arange(feature_size, dtype=torch.long, device=values.device)
        flat_offsets.append((offsets.unsqueeze(1) * feature_size + feature_offsets + base).reshape(-1))
        base += logical_size

    recovered = flat_values.new_zeros(sum(logical_sizes))
    recovered = recovered.index_copy(0, torch.cat(flat_offsets), flat_values)
    recovered = all_reduce(recovered, group=execution.key.cp_group)
    return [values.view(shape) for values, shape in zip(recovered.split(logical_sizes), logical_shapes, strict=True)]


def _slice_response(
    values: torch.Tensor,
    sample_idx: int,
    *,
    args: Namespace,
    batch: RolloutBatch,
) -> torch.Tensor:
    max_seq_lens = batch.get("max_seq_lens")
    padded_total_lengths = batch.get("padded_total_lengths")
    return slice_log_prob_with_cp(
        values,
        batch["total_lengths"][sample_idx],
        batch["response_lengths"][sample_idx],
        args.qkv_format,
        max_seq_lens[sample_idx] if max_seq_lens is not None else None,
        padded_total_lengths[sample_idx] if padded_total_lengths is not None else None,
        dynamic_cp_size=batch.get("dynamic_cp_size"),
        dynamic_cp_rank=batch.get("dynamic_cp_rank"),
    )


def get_distributed_log_probs_and_entropy(
    logits: torch.Tensor,
    *,
    args: Namespace,
    batch: RolloutBatch,
    execution: MagiPrefixExecution,
    with_entropy: bool,
) -> dict[str, list[torch.Tensor]]:
    from megatron.core import mpu

    logits = logits.squeeze(0)
    local_log_probs = []
    local_entropies = []
    response_offsets_list = []

    for response_map, sample_tokens, (local_rows, response_offsets) in zip(
        execution.plan.response_logit_indices,
        batch["unconcat_tokens"],
        iter_local_response_indices(execution),
        strict=True,
    ):
        logits_chunk = logits.index_select(0, local_rows)
        tokens_chunk = sample_tokens[-response_map.numel() :].index_select(0, response_offsets)
        if args.rollout_temperature != 1.0:
            logits_chunk = logits_chunk / args.rollout_temperature
        if logits_chunk.size(0) == 0:
            log_prob = logits_chunk.sum(dim=-1)
            entropy = log_prob if with_entropy else None
        else:
            log_prob, entropy = calculate_log_probs_and_entropy(
                logits_chunk,
                tokens_chunk,
                mpu.get_tensor_model_parallel_group(),
                with_entropy=with_entropy,
                chunk_size=args.log_probs_chunk_size,
            )
            log_prob = log_prob.squeeze(-1)
        local_log_probs.append(log_prob)
        response_offsets_list.append(response_offsets)
        if with_entropy:
            local_entropies.append(entropy)

    num_samples = len(local_log_probs)
    field_count = 2 if with_entropy else 1
    recovered_values = recover_distributed_values(
        execution,
        local_log_probs + local_entropies,
        response_offsets_list * field_count,
        batch["response_lengths"] * field_count,
    )
    log_probs = recovered_values[:num_samples]
    entropies = recovered_values[num_samples:]

    def slice_responses(values: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        return [_slice_response(value, sample_idx, args=args, batch=batch) for sample_idx, value in enumerate(values)]

    result = {"log_probs": slice_responses(log_probs)}
    if with_entropy:
        result["entropy"] = slice_responses(entropies)
    return result


def get_distributed_values(
    logits: torch.Tensor,
    *,
    args: Namespace,
    batch: RolloutBatch,
    execution: MagiPrefixExecution,
) -> list[torch.Tensor]:
    local_values = []
    response_offsets_list = []
    logits = logits.squeeze(0)
    for local_rows, response_offsets in iter_local_response_indices(execution):
        local_values.append(logits.index_select(0, local_rows).squeeze(-1))
        response_offsets_list.append(response_offsets)

    values = recover_distributed_values(execution, local_values, response_offsets_list, batch["response_lengths"])
    return [_slice_response(value, sample_idx, args=args, batch=batch) for sample_idx, value in enumerate(values)]
