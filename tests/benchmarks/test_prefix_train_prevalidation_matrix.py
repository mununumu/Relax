# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import json
import os
from pathlib import Path

from scripts.benchmarks.prefix_train_prevalidation.run_matrix import (
    aggregate,
    backend_order,
    paired_bootstrap_speedup,
    phase_artifact_path,
    reusable_result,
)
from scripts.benchmarks.prefix_train_prevalidation.run_megatron_step import (
    configure_megatron_config_lock,
    paired_correctness_passed,
)


def test_backend_order_alternates_for_abba_blocks() -> None:
    backends = ["d0", "s-te-u", "s-te-2", "s-flex", "s-ffa"]

    assert backend_order(backends, 0) == backends
    assert backend_order(backends, 1) == list(reversed(backends))
    assert backend_order(backends, 2) == backends


def test_phase_artifacts_do_not_overwrite_other_phases(tmp_path) -> None:
    attention_summary = phase_artifact_path(tmp_path, "attention", "summary.json")
    assert attention_summary == tmp_path / "attention" / "summary.json"
    assert phase_artifact_path(tmp_path, "full", "summary.json") == tmp_path / "full" / "summary.json"


def test_paired_bootstrap_speedup_preserves_exact_ratio() -> None:
    result = paired_bootstrap_speedup(
        [10.0, 20.0, 30.0, 40.0],
        [5.0, 10.0, 15.0, 20.0],
        samples=200,
        seed=1234,
    )

    assert result["speedup"] == 2.0
    assert result["ci95_low"] == 2.0
    assert result["ci95_high"] == 2.0
    assert result["paired_samples"] == 4


def test_reusable_result_keeps_success_and_controlled_oom(tmp_path) -> None:
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps({"benchmark": {"status": "passed"}}), encoding="utf-8")
    assert reusable_result(result_path)

    result_path.write_text(json.dumps({"failure": {"type": "cuda_oom"}}), encoding="utf-8")
    assert reusable_result(result_path)

    result_path.write_text(json.dumps({"failure": {"type": "RuntimeError"}}), encoding="utf-8")
    assert not reusable_result(result_path)


def test_paired_correctness_accepts_d0_as_the_reference() -> None:
    assert paired_correctness_passed("d0", "reference_only")
    assert paired_correctness_passed("s-ffa", "passed")
    assert not paired_correctness_passed("d0", "passed")
    assert not paired_correctness_passed("s-ffa", "reference_only")


def test_direct_runner_uses_a_result_local_megatron_config_lock(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MEGATRON_CONFIG_LOCK_DIR", raising=False)

    configure_megatron_config_lock(tmp_path / "correctness" / "result.json")

    lock_dir = tmp_path / "correctness" / ".locks"
    assert lock_dir.is_dir()
    assert os.environ["MEGATRON_CONFIG_LOCK_DIR"] == str(lock_dir.resolve())


def test_unshared_backend_config_changes_only_the_attention_backend() -> None:
    config_path = (
        Path(__file__).parents[2]
        / "scripts"
        / "benchmarks"
        / "prefix_train_prevalidation"
        / "configs"
        / "unshared_backend.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["backends"] == ["d0", "d-ffa"]
    assert config["experiment"] == "unshared_te_vs_magi"
    assert [shape["id"] for shape in config["shapes"]] == ["E1", "E2", "E3", "E4"]
    assert config["phases"]["full"] == {"warmup": 3, "iterations": 10, "blocks": 3}


def test_aggregate_preserves_the_experiment_scope() -> None:
    args = type("Args", (), {"phase": "attention", "bootstrap_samples": 10, "seed": 1234})()

    summary = aggregate([], args, experiment="unshared_te_vs_magi")

    assert summary["experiment"] == "unshared_te_vs_magi"
