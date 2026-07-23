# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Prefix Share training statistics."""

from __future__ import annotations

import json
import os
from argparse import Namespace
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import cast

import torch.distributed as dist
from megatron.core import mpu

from .types import PrefixTreePlan


PREFIX_SHARE_STATS_PATH_ENV = "RELAX_PREFIX_SHARE_STATS_PATH"
PREFIX_SHARE_RUN_ID_ENV = "RELAX_PREFIX_SHARE_RUN_ID"
_STATS_WRITER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefix-share-stats")
_pending_write: Future[None] | None = None


@dataclass(frozen=True, slots=True)
class PrefixShareMicrobatchStats:
    """Raw counters for one microbatch on one data-parallel shard."""

    total_response_count: int
    shared_response_count: int
    logical_token_count: int
    physical_token_count: int
    shared_logical_token_count: int
    shared_physical_token_count: int
    real_dp_shards: int
    dummy_dp_shards: int

    @property
    def reduced_token_count(self) -> int:
        return self.logical_token_count - self.physical_token_count

    @property
    def token_reduction_ratio(self) -> float:
        return self.reduced_token_count / self.logical_token_count if self.logical_token_count else 0.0


def build_prefix_share_microbatch_stats(
    plan: PrefixTreePlan,
    *,
    is_dummy: bool = False,
) -> PrefixShareMicrobatchStats:
    """Measure the logical work removed by one physical prefix forest."""
    if is_dummy:
        return PrefixShareMicrobatchStats(
            total_response_count=0,
            shared_response_count=0,
            logical_token_count=0,
            physical_token_count=0,
            shared_logical_token_count=0,
            shared_physical_token_count=0,
            real_dp_shards=0,
            dummy_dp_shards=1,
        )

    multiplicities = plan.multiplicities
    shared_response_count = sum(
        multiplicities[component.span[0]] for component in plan.components if multiplicities[component.span[0]] > 1
    )
    return PrefixShareMicrobatchStats(
        total_response_count=len(plan.response_logit_indices),
        shared_response_count=shared_response_count,
        logical_token_count=sum(multiplicities),
        physical_token_count=len(multiplicities),
        shared_logical_token_count=sum(multiplicity for multiplicity in multiplicities if multiplicity > 1),
        shared_physical_token_count=sum(1 for multiplicity in multiplicities if multiplicity > 1),
        real_dp_shards=1,
        dummy_dp_shards=0,
    )


def merge_prefix_share_microbatch_stats(
    stats: Sequence[PrefixShareMicrobatchStats],
) -> PrefixShareMicrobatchStats:
    """Sum counters for matching microbatch ordinals across DP shards."""
    return PrefixShareMicrobatchStats(
        total_response_count=sum(item.total_response_count for item in stats),
        shared_response_count=sum(item.shared_response_count for item in stats),
        logical_token_count=sum(item.logical_token_count for item in stats),
        physical_token_count=sum(item.physical_token_count for item in stats),
        shared_logical_token_count=sum(item.shared_logical_token_count for item in stats),
        shared_physical_token_count=sum(item.shared_physical_token_count for item in stats),
        real_dp_shards=sum(item.real_dp_shards for item in stats),
        dummy_dp_shards=sum(item.dummy_dp_shards for item in stats),
    )


def _response_record(stats: PrefixShareMicrobatchStats) -> dict[str, int]:
    return {
        "total": stats.total_response_count,
        "shared": stats.shared_response_count,
    }


def _token_record(stats: PrefixShareMicrobatchStats) -> dict[str, int | float]:
    return {
        "logical": stats.logical_token_count,
        "physical": stats.physical_token_count,
        "shared_logical": stats.shared_logical_token_count,
        "shared_physical": stats.shared_physical_token_count,
        "reduced": stats.reduced_token_count,
        "reduction_ratio": stats.token_reduction_ratio,
    }


def build_prefix_share_step_record(
    *,
    step: int,
    rollout_id: int,
    step_in_rollout: int,
    dp_microbatches: Sequence[Sequence[PrefixShareMicrobatchStats]],
) -> dict[str, object]:
    """Merge DP-local counters into one global record for an optimizer step."""
    microbatches = [
        merge_prefix_share_microbatch_stats([dp_stats[index] for dp_stats in dp_microbatches])
        for index in range(len(dp_microbatches[0]))
    ]
    step_stats = merge_prefix_share_microbatch_stats(microbatches)
    reduction_ratios = [microbatch.token_reduction_ratio for microbatch in microbatches]

    return {
        "step": step,
        "rollout_id": rollout_id,
        "step_in_rollout": step_in_rollout,
        "microbatch_count": len(microbatches),
        "responses": _response_record(step_stats),
        "tokens": _token_record(step_stats),
        "microbatch_reduction_ratio": {
            "min": min(reduction_ratios),
            "mean": fmean(reduction_ratios),
            "max": max(reduction_ratios),
        },
        "microbatches": [
            {
                "index": index,
                "dp_shards": {
                    "real": microbatch.real_dp_shards,
                    "dummy": microbatch.dummy_dp_shards,
                },
                "responses": _response_record(microbatch),
                "tokens": _token_record(microbatch),
            }
            for index, microbatch in enumerate(microbatches)
        ],
    }


def update_prefix_share_stats_file(
    path: Path,
    run: dict[str, object],
    step_record: dict[str, object],
) -> None:
    """Atomically insert or replace one step in a run-level JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        document = json.loads(path.read_text(encoding="utf-8"))
    else:
        document = {"schema_version": 1, "run": run, "steps": []}

    document["steps"] = sorted(
        [item for item in document["steps"] if item["step"] != step_record["step"]] + [step_record],
        key=lambda item: item["step"],
    )
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        json.dump(document, output, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary_path, path)


def _schedule_prefix_share_stats_write(
    path: Path,
    run: dict[str, object],
    step_record: dict[str, object],
) -> None:
    global _pending_write

    previous_write = _pending_write

    def write_after_previous() -> None:
        if previous_write is not None:
            previous_write.result()
        update_prefix_share_stats_file(path, run, step_record)

    _pending_write = _STATS_WRITER.submit(write_after_previous)


def flush_prefix_share_stats() -> None:
    """Wait until every scheduled stats update is durable."""
    if _pending_write is not None:
        _pending_write.result()


def is_prefix_share_stats_rank(args: Namespace, role: str) -> bool:
    """Select one model-parallel coordinate per data-parallel shard."""
    return bool(
        getattr(args, "train_prefix_share", False)
        and role == "actor"
        and os.environ.get(PREFIX_SHARE_STATS_PATH_ENV)
        and mpu.get_tensor_model_parallel_rank() == 0
        and mpu.get_pipeline_model_parallel_rank() == 0
        and mpu.get_context_parallel_rank() == 0
        and mpu.get_expert_model_parallel_rank() == 0
    )


def record_prefix_share_step(
    args: Namespace,
    local_microbatches: Sequence[PrefixShareMicrobatchStats],
    *,
    step: int,
    rollout_id: int,
    step_in_rollout: int,
    flush: bool = False,
) -> None:
    """Gather one canonical rank per DP shard and update the run JSON."""
    dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
    dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
    local_microbatches = list(local_microbatches)

    if dp_size == 1:
        dp_microbatches = [local_microbatches]
    else:
        gathered: list[list[PrefixShareMicrobatchStats] | None] | None = [None] * dp_size if dp_rank == 0 else None
        dist.gather_object(
            local_microbatches,
            gathered,
            dst=mpu.get_data_parallel_src_rank(with_context_parallel=False),
            group=mpu.get_data_parallel_group_gloo(with_context_parallel=False),
        )
        if dp_rank != 0:
            return
        dp_microbatches = cast(list[list[PrefixShareMicrobatchStats]], gathered)

    stats_path = Path(os.environ[PREFIX_SHARE_STATS_PATH_ENV])
    run = {
        "id": os.environ.get(PREFIX_SHARE_RUN_ID_ENV, stats_path.parent.name),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "attention_backend": args.train_prefix_share_attention_backend,
        "batching": {
            "mode": "dynamic" if args.use_dynamic_batch_size else "fixed",
            "global_batch_size": args.global_batch_size,
            "micro_batch_size": args.micro_batch_size,
            "max_tokens_per_gpu": args.max_tokens_per_gpu,
        },
        "parallelism": {
            "tensor": args.tensor_model_parallel_size,
            "pipeline": args.pipeline_model_parallel_size,
            "context": args.context_parallel_size,
            "expert": args.expert_model_parallel_size,
        },
    }
    step_record = build_prefix_share_step_record(
        step=step,
        rollout_id=rollout_id,
        step_in_rollout=step_in_rollout,
        dp_microbatches=dp_microbatches,
    )
    _schedule_prefix_share_stats_write(stats_path, run, step_record)
    if flush:
        flush_prefix_share_stats()
