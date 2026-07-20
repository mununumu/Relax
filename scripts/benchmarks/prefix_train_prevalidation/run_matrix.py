#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_CONFIG = SCRIPT_DIR / "configs" / "matrix.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run and aggregate the TP1 shared-prefix prevalidation matrix")
    parser.add_argument("--phase", choices=("attention", "layer", "full"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--gpu", type=int, default=0, help="physical GPU exposed as logical CUDA device zero")
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--shape", action="append", dest="shapes")
    parser.add_argument("--backend", action="append", dest="backends")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "backends", "shapes", "phases"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"matrix config is missing keys: {sorted(missing)}")
    return config


def selected_matrix(config: dict[str, Any], args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    shapes = config["shapes"]
    backends = config["backends"]
    if args.shapes:
        requested = set(args.shapes)
        shapes = [shape for shape in shapes if shape["id"] in requested]
        missing = requested - {shape["id"] for shape in shapes}
        if missing:
            raise ValueError(f"unknown shape ids: {sorted(missing)}")
    if args.backends:
        requested = set(args.backends)
        backends = [backend for backend in backends if backend in requested]
        missing = requested - set(backends)
        if missing:
            raise ValueError(f"unknown backends: {sorted(missing)}")
    return shapes, backends


def backend_order(backends: list[str], block: int) -> list[str]:
    return list(backends if block % 2 == 0 else reversed(backends))


def result_path(output_dir: Path, phase: str, shape_id: str, backend: str, block: int) -> Path:
    return output_dir / phase / shape_id / f"block_{block:02d}_{backend}.json"


def phase_artifact_path(output_dir: Path, phase: str, filename: str) -> Path:
    """Keep independent phase aggregates beside that phase's per-run
    results."""

    return output_dir / phase / filename


def reusable_result(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    if result.get("benchmark", {}).get("status") == "passed":
        return True
    return result.get("failure", {}).get("type") == "cuda_oom"


def command_for(
    args: argparse.Namespace,
    shape: dict[str, Any],
    backend: str,
    settings: dict[str, int],
    output: Path,
) -> list[str]:
    common = [
        "--backend",
        backend,
        "--prompt",
        str(shape["prompt"]),
        "--response",
        str(shape["response"]),
        "--group",
        str(shape["group"]),
        "--warmup",
        str(settings["warmup"]),
        "--iterations",
        str(settings["iterations"]),
        "--seed",
        str(args.seed),
        "--device",
        "0",
        "--output",
        str(output),
    ]
    if args.phase == "attention":
        return [sys.executable, str(SCRIPT_DIR / "run_attention.py"), *common]
    if args.model_path is None:
        raise ValueError(f"--model-path is required for phase {args.phase}")
    executable = "run_megatron_layer.py" if args.phase == "layer" else "run_megatron_step.py"
    model_args = ["--model-path", str(args.model_path)]
    if args.phase == "full":
        model_args.extend(("--layers", "36", "--load-checkpoint", "--full-recompute", "--instrument-attention"))
    return [sys.executable, str(SCRIPT_DIR / executable), *common, *model_args]


def run_matrix(config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    shapes, backends = selected_matrix(config, args)
    settings = dict(config["phases"][args.phase])
    blocks = args.blocks if args.blocks is not None else settings["blocks"]
    if blocks <= 0:
        raise ValueError("blocks must be positive")
    if args.model_path is not None and not (args.model_path / "config.json").is_file():
        raise FileNotFoundError(f"model path does not contain config.json: {args.model_path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = args.output_dir / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    environment["MEGATRON_CONFIG_LOCK_DIR"] = str(lock_dir.resolve())
    manifest: list[dict[str, Any]] = []
    for block in range(blocks):
        for shape in shapes:
            for backend in backend_order(backends, block):
                output = result_path(args.output_dir, args.phase, shape["id"], backend, block)
                output.parent.mkdir(parents=True, exist_ok=True)
                command = command_for(args, shape, backend, settings, output)
                entry: dict[str, Any] = {
                    "phase": args.phase,
                    "shape": shape["id"],
                    "backend": backend,
                    "block": block,
                    "command": command,
                    "output": str(output),
                }
                if args.resume and reusable_result(output):
                    entry["status"] = "resumed"
                    manifest.append(entry)
                    continue
                logger.info("running %s/%s block=%d", shape["id"], backend, block)
                if args.dry_run:
                    entry["status"] = "dry_run"
                    manifest.append(entry)
                    continue
                started = time.monotonic()
                completed = subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    env=environment,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                entry["wall_seconds"] = time.monotonic() - started
                entry["returncode"] = completed.returncode
                entry["status"] = "completed" if completed.returncode == 0 else "failed_process"
                output.with_suffix(".log").write_text(
                    completed.stdout + completed.stderr,
                    encoding="utf-8",
                )
                manifest.append(entry)
                phase_artifact_path(args.output_dir, args.phase, "manifest.json").write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
    phase_artifact_path(args.output_dir, args.phase, "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    index = min(round(fraction * (len(ordered) - 1)), len(ordered) - 1)
    return ordered[index]


def summarize(samples: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(samples),
        "mean": statistics.fmean(samples),
        "p10": percentile(samples, 0.1),
        "p90": percentile(samples, 0.9),
    }


def paired_bootstrap_speedup(
    baseline: list[float], candidate: list[float], *, samples: int, seed: int
) -> dict[str, float]:
    paired_count = min(len(baseline), len(candidate))
    if paired_count == 0:
        raise ValueError("paired bootstrap requires nonempty samples")
    baseline = baseline[:paired_count]
    candidate = candidate[:paired_count]
    rng = random.Random(seed)
    bootstrapped = []
    for _ in range(samples):
        indices = [rng.randrange(paired_count) for _ in range(paired_count)]
        baseline_median = statistics.median(baseline[index] for index in indices)
        candidate_median = statistics.median(candidate[index] for index in indices)
        bootstrapped.append(baseline_median / candidate_median)
    return {
        "speedup": statistics.median(baseline) / statistics.median(candidate),
        "ci95_low": percentile(bootstrapped, 0.025),
        "ci95_high": percentile(bootstrapped, 0.975),
        "paired_samples": paired_count,
    }


def read_results(manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for entry in manifest:
        path = Path(entry["output"])
        if not path.is_file():
            rows.append({**entry, "result_status": "missing"})
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        status = "failed" if "failure" in result else result.get("benchmark", {}).get("status", "unknown")
        rows.append({**entry, "result_status": status, "result": result})
    return rows


def aggregate(
    rows: list[dict[str, Any]], args: argparse.Namespace, *, experiment: str | None = None
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["shape"], row["backend"])].append(row)
    summaries: dict[str, dict[str, Any]] = defaultdict(dict)
    raw_combined: dict[tuple[str, str], list[float]] = {}
    raw_combined_by_block: dict[tuple[str, str], dict[int, list[float]]] = {}
    for (shape, backend), group in grouped.items():
        successful = [row for row in group if row["result_status"] == "passed"]
        combined = [
            sample["combined_ms"] for row in successful for sample in row["result"]["benchmark"].get("raw_samples", [])
        ]
        raw_combined[(shape, backend)] = combined
        raw_combined_by_block[(shape, backend)] = {
            row["block"]: [sample["combined_ms"] for sample in row["result"]["benchmark"].get("raw_samples", [])]
            for row in successful
        }
        summary: dict[str, Any] = {
            "runs": len(group),
            "successful_runs": len(successful),
            "failures": [
                row["result"].get("failure") for row in group if row.get("result") and "failure" in row["result"]
            ],
        }
        if combined:
            summary["combined_ms"] = summarize(combined)
            for metric in ("forward_ms", "backward_ms", "transformer_forward_ms", "transformer_backward_ms"):
                values = [
                    sample[metric]
                    for row in successful
                    for sample in row["result"]["benchmark"].get("raw_samples", [])
                    if metric in sample
                ]
                if values:
                    summary[metric] = summarize(values)
            for metric in (
                "base_allocated_bytes",
                "base_reserved_bytes",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
                "incremental_peak_allocated_bytes",
                "incremental_peak_reserved_bytes",
            ):
                values = [
                    row["result"]["benchmark"][metric] for row in successful if metric in row["result"]["benchmark"]
                ]
                if values:
                    summary[metric] = summarize(values)
            instrumented = [row["result"].get("integrated_attention") for row in successful]
            instrumented = [value for value in instrumented if value and value.get("status") == "passed"]
            if instrumented:
                timing_labels = sorted({label for value in instrumented for label in value.get("timings_ms", {})})
                summary["integrated_attention"] = {
                    "runs": len(instrumented),
                    "attached_layers": summarize([value["attached_layers"] for value in instrumented]),
                    "outer_forward_ms": summarize([value["outer_forward_ms"] for value in instrumented]),
                    "outer_backward_ms": summarize([value["outer_backward_ms"] for value in instrumented]),
                    "timings_ms": {
                        label: summarize(
                            [value["timings_ms"][label] for value in instrumented if label in value["timings_ms"]]
                        )
                        for label in timing_labels
                    },
                }
        summaries[shape][backend] = summary

    comparisons: dict[str, dict[str, Any]] = defaultdict(dict)
    for shape, backend_summaries in summaries.items():
        dense = raw_combined.get((shape, "d0"), [])
        dense_by_block = raw_combined_by_block.get((shape, "d0"), {})
        dense_peak = backend_summaries.get("d0", {}).get("peak_allocated_bytes", {}).get("median")
        for backend, summary in backend_summaries.items():
            candidate = raw_combined.get((shape, backend), [])
            if backend == "d0" or not dense or not candidate:
                continue
            candidate_by_block = raw_combined_by_block.get((shape, backend), {})
            paired_dense = []
            paired_candidate = []
            for block in sorted(set(dense_by_block) & set(candidate_by_block)):
                paired_count = min(len(dense_by_block[block]), len(candidate_by_block[block]))
                paired_dense.extend(dense_by_block[block][:paired_count])
                paired_candidate.extend(candidate_by_block[block][:paired_count])
            if not paired_dense:
                continue
            comparison = paired_bootstrap_speedup(
                paired_dense,
                paired_candidate,
                samples=args.bootstrap_samples,
                seed=args.seed,
            )
            candidate_peak = summary.get("peak_allocated_bytes", {}).get("median")
            if dense_peak is not None and candidate_peak is not None:
                comparison["peak_memory_saving"] = 1.0 - candidate_peak / dense_peak
            comparisons[shape][backend] = comparison

    recommendation = {"status": "not_applicable", "reason": "recommendation is defined for the full E2 phase"}
    if args.phase == "full" and "E2" in comparisons:
        qualified = []
        for backend, comparison in comparisons["E2"].items():
            if (
                comparison["speedup"] >= 1.1
                and comparison["ci95_low"] > 1.0
                and comparison.get("peak_memory_saving", 0.0) > 0.0
            ):
                qualified.append((comparison["speedup"], backend))
        recommendation = (
            {"status": "go", "backend": max(qualified)[1], "anchor": "E2"}
            if qualified
            else {"status": "no_go", "anchor": "E2"}
        )
    return {
        "schema_version": 1,
        "experiment": experiment,
        "phase": args.phase,
        "summaries": summaries,
        "d0_comparisons": comparisons,
        "recommendation": recommendation,
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "phase",
        "shape",
        "backend",
        "block",
        "result_status",
        "combined_median_ms",
        "forward_median_ms",
        "backward_median_ms",
        "transformer_forward_median_ms",
        "transformer_backward_median_ms",
        "attention_original_forward_ms",
        "attention_recompute_forward_ms",
        "attention_backward_ms",
        "base_allocated_bytes",
        "base_reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "incremental_peak_allocated_bytes",
        "incremental_peak_reserved_bytes",
        "failure_type",
        "output",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            result = row.get("result", {})
            benchmark = result.get("benchmark", {})
            raw_samples = benchmark.get("raw_samples", [])
            transformer_forward = [
                sample["transformer_forward_ms"] for sample in raw_samples if "transformer_forward_ms" in sample
            ]
            transformer_backward = [
                sample["transformer_backward_ms"] for sample in raw_samples if "transformer_backward_ms" in sample
            ]
            attention = result.get("integrated_attention", {}).get("timings_ms", {})
            writer.writerow(
                {
                    "phase": row["phase"],
                    "shape": row["shape"],
                    "backend": row["backend"],
                    "block": row["block"],
                    "result_status": row["result_status"],
                    "combined_median_ms": benchmark.get("combined", {}).get("median_ms"),
                    "forward_median_ms": benchmark.get("forward", {}).get("median_ms"),
                    "backward_median_ms": benchmark.get("backward", {}).get("median_ms"),
                    "transformer_forward_median_ms": statistics.median(transformer_forward)
                    if transformer_forward
                    else None,
                    "transformer_backward_median_ms": statistics.median(transformer_backward)
                    if transformer_backward
                    else None,
                    "attention_original_forward_ms": attention.get("original_forward"),
                    "attention_recompute_forward_ms": attention.get("recompute_forward"),
                    "attention_backward_ms": attention.get("attention_backward"),
                    "base_allocated_bytes": benchmark.get("base_allocated_bytes"),
                    "base_reserved_bytes": benchmark.get("base_reserved_bytes"),
                    "peak_allocated_bytes": benchmark.get("peak_allocated_bytes"),
                    "peak_reserved_bytes": benchmark.get("peak_reserved_bytes"),
                    "incremental_peak_allocated_bytes": benchmark.get("incremental_peak_allocated_bytes"),
                    "incremental_peak_reserved_bytes": benchmark.get("incremental_peak_reserved_bytes"),
                    "failure_type": result.get("failure", {}).get("type"),
                    "output": row["output"],
                }
            )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    manifest = run_matrix(config, args)
    if args.dry_run:
        logger.info("%s", json.dumps(manifest, indent=2))
        return
    rows = read_results(manifest)
    summary = aggregate(rows, args, experiment=config.get("experiment"))
    phase_artifact_path(args.output_dir, args.phase, "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_csv(rows, phase_artifact_path(args.output_dir, args.phase, "rows.csv"))
    logger.info("matrix complete: %s", args.output_dir)


if __name__ == "__main__":
    main()
