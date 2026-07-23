# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.prefix_share import build_prefix_tree
from relax.backends.megatron.prefix_share.stats import (
    _schedule_prefix_share_stats_write,
    build_prefix_share_microbatch_stats,
    build_prefix_share_step_record,
    flush_prefix_share_stats,
    update_prefix_share_stats_file,
)
from relax.utils.training.prefix_tree import build_prefix_paths
from scripts.tools.plot_prefix_share_stats import plot_prefix_share_stats


def _shared_plan():
    samples = [
        SimpleNamespace(group_index=0, tokens=[1, 2, 3, 4]),
        SimpleNamespace(group_index=0, tokens=[1, 2, 5, 6]),
        SimpleNamespace(group_index=0, tokens=[1, 2, 5, 7]),
    ]
    return build_prefix_tree(
        [torch.tensor(sample.tokens) for sample in samples],
        [torch.tensor(path) for path in build_prefix_paths(samples)],
        total_lengths=[4, 4, 4],
        response_lengths=[2, 2, 2],
    )


def _unshared_plan():
    samples = [SimpleNamespace(group_index=0, tokens=[1, 2, 3, 4])]
    return build_prefix_tree(
        [torch.tensor(samples[0].tokens)],
        [torch.tensor(build_prefix_paths(samples)[0])],
        total_lengths=[4],
        response_lengths=[2],
    )


def test_prefix_share_microbatch_stats_count_nested_reuse() -> None:
    stats = build_prefix_share_microbatch_stats(_shared_plan())

    assert stats.total_response_count == 3
    assert stats.shared_response_count == 3
    assert stats.logical_token_count == 12
    assert stats.physical_token_count == 7
    assert stats.shared_logical_token_count == 8
    assert stats.shared_physical_token_count == 3
    assert stats.reduced_token_count == 5
    assert math.isclose(stats.token_reduction_ratio, 5 / 12)


def test_prefix_share_step_stats_merge_dp_shards_and_dummy_microbatches() -> None:
    shared = build_prefix_share_microbatch_stats(_shared_plan())
    unshared = build_prefix_share_microbatch_stats(_unshared_plan())
    dummy = build_prefix_share_microbatch_stats(_shared_plan(), is_dummy=True)

    record = build_prefix_share_step_record(
        step=4,
        rollout_id=2,
        step_in_rollout=0,
        dp_microbatches=[[shared, unshared], [shared, dummy]],
    )

    assert record["microbatch_count"] == 2
    assert record["responses"] == {"total": 7, "shared": 6}
    assert record["tokens"]["logical"] == 28
    assert record["tokens"]["physical"] == 18
    assert record["tokens"]["reduced"] == 10
    assert math.isclose(record["tokens"]["reduction_ratio"], 10 / 28)
    assert record["microbatches"][1]["dp_shards"] == {"real": 1, "dummy": 1}
    assert math.isclose(record["microbatch_reduction_ratio"]["min"], 0.0)
    assert math.isclose(record["microbatch_reduction_ratio"]["mean"], 5 / 24)
    assert math.isclose(record["microbatch_reduction_ratio"]["max"], 5 / 12)


def test_prefix_share_stats_file_replaces_steps_and_plotter_generates_outputs(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    shared = build_prefix_share_microbatch_stats(_shared_plan())
    unshared = build_prefix_share_microbatch_stats(_unshared_plan())
    path = tmp_path / "prefix_share_stats.json"
    run = {"id": "test"}
    step_one = build_prefix_share_step_record(
        step=1,
        rollout_id=0,
        step_in_rollout=1,
        dp_microbatches=[[unshared]],
    )
    step_zero = build_prefix_share_step_record(
        step=0,
        rollout_id=0,
        step_in_rollout=0,
        dp_microbatches=[[shared]],
    )

    update_prefix_share_stats_file(path, run, step_one)
    update_prefix_share_stats_file(path, run, step_zero)
    update_prefix_share_stats_file(path, run, step_one)

    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["schema_version"] == 1
    assert [record["step"] for record in document["steps"]] == [0, 1]

    outputs = plot_prefix_share_stats(path, tmp_path / "plots")

    assert {output.name for output in outputs} == {
        "microbatch_count.png",
        "microbatch_reduction_min_mean_max.png",
        "token_reduction_ratio.png",
    }
    assert all(output.stat().st_size > 0 for output in outputs)


def test_prefix_share_stats_async_writer_preserves_step_order(tmp_path: Path) -> None:
    stats = build_prefix_share_microbatch_stats(_shared_plan())
    path = tmp_path / "prefix_share_stats.json"
    run = {"id": "async-test"}
    step_zero = build_prefix_share_step_record(
        step=0,
        rollout_id=0,
        step_in_rollout=0,
        dp_microbatches=[[stats]],
    )
    step_one = build_prefix_share_step_record(
        step=1,
        rollout_id=1,
        step_in_rollout=0,
        dp_microbatches=[[stats]],
    )

    _schedule_prefix_share_stats_write(path, run, step_zero)
    _schedule_prefix_share_stats_write(path, run, step_one)
    flush_prefix_share_stats()

    document = json.loads(path.read_text(encoding="utf-8"))
    assert [record["step"] for record in document["steps"]] == [0, 1]
