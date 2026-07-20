# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import torch

from scripts.benchmarks.prefix_train_prevalidation.run_attention import error_stats
from scripts.benchmarks.prefix_train_prevalidation.run_megatron_step import tensor_error_metrics


def test_error_stats_samples_quantile_for_large_tensor() -> None:
    expected = torch.zeros(1_000_007)
    actual = torch.ones_like(expected)

    result = error_stats(actual, expected)

    assert result["max_abs"] == 1.0
    assert result["mean_abs"] == 1.0
    assert result["p99_abs"] == 1.0
    assert result["p99_sample_count"] <= 1_000_000
    assert result["p99_sample_stride"] == 2.0


def test_model_error_metrics_samples_quantile_for_large_tensor() -> None:
    expected = torch.zeros(1_000_007)
    actual = torch.ones_like(expected)

    result = tensor_error_metrics(actual, expected)

    assert result["max_abs"] == 1.0
    assert result["mean_abs"] == 1.0
    assert result["p99_abs"] == 1.0
    assert result["p99_sample_count"] <= 1_000_000
    assert result["p99_sample_stride"] == 2.0
