#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from torch import Tensor

from relax.utils.logging_utils import get_logger
from scripts.benchmarks.prefix_train_prevalidation.backends import (
    BACKEND_NAMES,
    AttentionRecorder,
    BackendName,
    backend_layout,
)
from scripts.benchmarks.prefix_train_prevalidation.layouts import PrefixTreePlan
from scripts.benchmarks.prefix_train_prevalidation.model import (
    Qwen3VLTrainUnit,
    attach_attention_recorder,
    build_qwen3_vl_model,
    gradient_evidence,
)
from scripts.benchmarks.prefix_train_prevalidation.runtime import (
    loaded_magi_libraries,
    source_commit,
    tp1_runtime,
    visible_gpu_identifier,
)


logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Complete Qwen3-VL Megatron train-unit prevalidation")
    parser.add_argument("--backend", choices=BACKEND_NAMES, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--response", type=int, required=True)
    parser.add_argument("--group", type=int, required=True)
    parser.add_argument("--layers", type=int, default=36)
    parser.add_argument("--load-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--full-recompute", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compare-d0", action="store_true")
    parser.add_argument("--optimizer-diagnostic", action="store_true")
    parser.add_argument("--instrument-attention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--profile-output", type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--loss-atol", type=float, default=0.02)
    parser.add_argument("--logit-atol", type=float, default=0.125)
    parser.add_argument("--logit-rtol", type=float, default=0.01)
    parser.add_argument("--logprob-atol", type=float, default=0.125)
    parser.add_argument("--logprob-rtol", type=float, default=0.01)
    parser.add_argument("--gradient-atol", type=float, default=0.125)
    parser.add_argument("--gradient-rtol", type=float, default=0.01)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def configure_megatron_config_lock(output: Path | None) -> None:
    """Keep direct benchmark runs away from stale process-global Bridge
    locks."""

    if output is None or "MEGATRON_CONFIG_LOCK_DIR" in os.environ:
        return
    lock_dir = output.parent / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MEGATRON_CONFIG_LOCK_DIR"] = str(lock_dir.resolve())


def percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    index = min(round(fraction * (len(ordered) - 1)), len(ordered) - 1)
    return ordered[index]


def summarize_samples(samples: list[float]) -> dict[str, float]:
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.fmean(samples),
        "p10_ms": percentile(samples, 0.1),
        "p90_ms": percentile(samples, 0.9),
    }


def summarize_values(samples: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(samples),
        "mean": statistics.fmean(samples),
        "p10": percentile(samples, 0.1),
        "p90": percentile(samples, 0.9),
    }


def te_environment(backend: BackendName) -> None:
    if backend == "s-te-u":
        expected = {"NVTE_FLASH_ATTN": "1", "NVTE_FUSED_ATTN": "1", "NVTE_UNFUSED_ATTN": "1"}
    else:
        expected = {"NVTE_FLASH_ATTN": "1", "NVTE_FUSED_ATTN": "0", "NVTE_UNFUSED_ATTN": "0"}
    for name, value in expected.items():
        current = os.environ.get(name)
        if current is not None and current != value:
            raise ValueError(f"{name}={current} conflicts with required {value} for backend {backend}")
        os.environ[name] = value


def runtime_environment() -> dict[str, Any]:
    import megatron.core
    import transformer_engine

    gpu_query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
            f"--id={visible_gpu_identifier()}",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "gpu": torch.cuda.get_device_name(),
        "gpu_snapshot": gpu_query.stdout.strip(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "transformer_engine": transformer_engine.__version__,
        "megatron_core": getattr(megatron.core, "__version__", "unknown"),
        "megatron_core_file": megatron.core.__file__,
        "megatron_core_commit": source_commit(Path(megatron.core.__file__).parents[2]),
        "magi_attention": importlib.metadata.version("magi_attention"),
        "magi_attention_file": str(Path(__import__("magi_attention").__file__).resolve()),
        "command": [sys.executable, *sys.argv],
        "te_backend_environment": {
            name: os.environ.get(name) for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN")
        },
    }


def selected_te_backend(backend: BackendName) -> dict[str, Any]:
    if backend in ("d-ffa", "s-flex", "s-ffa"):
        return {"applicable": False, "reason": "custom core attention does not dispatch through TE DPA"}
    from transformer_engine.pytorch.attention.dot_product_attention import _attention_backends

    return {
        "applicable": True,
        "use_flash_attention": _attention_backends["use_flash_attention"],
        "flash_attention_backend": str(_attention_backends["flash_attention_backend"]),
        "use_fused_attention": _attention_backends["use_fused_attention"],
        "fused_attention_backend": str(_attention_backends["fused_attention_backend"]),
        "use_unfused_attention": _attention_backends["use_unfused_attention"],
    }


def copy_model_state(source: torch.nn.Module, destination: torch.nn.Module) -> dict[str, Any]:
    """Copy all trainable state strictly while allowing backend-private
    nonpersistent state."""

    source_parameters = dict(source.named_parameters())
    destination_parameters = dict(destination.named_parameters())
    source_parameter_names = set(source_parameters)
    destination_parameter_names = set(destination_parameters)
    if source_parameter_names != destination_parameter_names:
        raise RuntimeError(
            "backend changed parameter names: "
            f"dense_only={sorted(source_parameter_names - destination_parameter_names)}, "
            f"candidate_only={sorted(destination_parameter_names - source_parameter_names)}"
        )
    with torch.no_grad():
        for name, source_parameter in source_parameters.items():
            destination_parameter = destination_parameters[name]
            if source_parameter.shape != destination_parameter.shape:
                raise RuntimeError(
                    f"parameter {name} shape differs: {source_parameter.shape} != {destination_parameter.shape}"
                )
            destination_parameter.copy_(source_parameter)

        source_buffers = dict(source.named_buffers())
        destination_buffers = dict(destination.named_buffers())
        copied_buffers = []
        for name in sorted(set(source_buffers) & set(destination_buffers)):
            if source_buffers[name].shape != destination_buffers[name].shape:
                raise RuntimeError(
                    f"buffer {name} shape differs: {source_buffers[name].shape} != {destination_buffers[name].shape}"
                )
            destination_buffers[name].copy_(source_buffers[name])
            copied_buffers.append(name)
    return {
        "parameter_keys_equal": True,
        "copied_parameters": len(source_parameters),
        "copied_common_buffers": copied_buffers,
        "dense_only_buffers": sorted(set(source_buffers) - set(destination_buffers)),
        "candidate_only_buffers": sorted(set(destination_buffers) - set(source_buffers)),
    }


def tensor_error_metrics(actual: Tensor, expected: Tensor) -> dict[str, float]:
    if actual.shape != expected.shape:
        raise ValueError(f"tensor shapes differ: {actual.shape} != {expected.shape}")
    actual_flat = actual.detach().flatten()
    expected_flat = expected.detach().flatten()
    sample_limit = 1_000_000
    sample_stride = max((actual_flat.numel() + sample_limit - 1) // sample_limit, 1)
    sample = (
        actual_flat[::sample_stride][:sample_limit].float() - expected_flat[::sample_stride][:sample_limit].float()
    ).abs()
    maximum = torch.zeros((), device=actual.device, dtype=torch.float32)
    absolute_sum = torch.zeros_like(maximum)
    squared_error = torch.zeros_like(maximum)
    squared_expected = torch.zeros_like(maximum)
    chunk_elements = 16_000_000
    with torch.no_grad():
        for start in range(0, actual_flat.numel(), chunk_elements):
            end = min(start + chunk_elements, actual_flat.numel())
            actual_chunk = actual_flat[start:end].float()
            expected_chunk = expected_flat[start:end].float()
            difference = (actual_chunk - expected_chunk).abs()
            maximum = torch.maximum(maximum, difference.max())
            absolute_sum.add_(difference.sum())
            squared_error.add_(difference.square().sum())
            squared_expected.add_(expected_chunk.square().sum())
    relative_l2 = squared_error.sqrt() / squared_expected.sqrt().clamp_min(1e-12)
    return {
        "max_abs": maximum.item(),
        "mean_abs": (absolute_sum / actual_flat.numel()).item(),
        "p99_abs": torch.quantile(sample, 0.99).item(),
        "p99_sample_count": float(sample.numel()),
        "p99_sample_stride": float(sample_stride),
        "relative_l2": relative_l2.item(),
    }


def paired_model_correctness(
    candidate: Qwen3VLTrainUnit,
    backend: BackendName,
    model_path: Path,
    plan: PrefixTreePlan,
    args: argparse.Namespace,
    pg_collection,
) -> dict[str, Any]:
    if backend == "d0":
        return {"status": "reference_only"}
    force_te_auto = backend == "s-te-u"
    model_parallel_cuda_manual_seed(args.seed, force_reset_rng=True)
    torch.manual_seed(args.seed)
    dense_model, _ = build_qwen3_vl_model(
        model_path=model_path,
        backend="d0",
        plan=plan,
        layers=args.layers,
        load_checkpoint=args.load_checkpoint,
        full_recompute=args.full_recompute,
        pg_collection=pg_collection,
        force_te_auto=force_te_auto,
    )
    copied_state = copy_model_state(dense_model, candidate.model)
    dense = Qwen3VLTrainUnit(dense_model, plan, "dense", args.seed)
    if backend == "s-te-u":
        os.environ["NVTE_FUSED_ATTN"] = "0"
    candidate.zero_grad(set_to_none=True)
    dense.zero_grad(set_to_none=True)
    dense_loss, dense_logits, dense_log_probs = dense.response_outputs()
    candidate_loss, candidate_logits, candidate_log_probs = candidate.response_outputs()
    logit_errors = tensor_error_metrics(candidate_logits, dense_logits)
    log_prob_errors = tensor_error_metrics(candidate_log_probs, dense_log_probs)
    dense_loss.backward()
    candidate_loss.backward()

    maximum_gradient_error = torch.zeros((), device="cuda", dtype=torch.float32)
    maximum_gradient_name = ""
    squared_gradient_error = torch.zeros((), device="cuda", dtype=torch.float32)
    squared_dense_gradient = torch.zeros((), device="cuda", dtype=torch.float32)
    mean_gradient_errors = []
    parameter_gradient_errors: dict[str, dict[str, float]] = {}
    candidate_parameters = dict(candidate.model.named_parameters())
    compared = 0
    for name, dense_parameter in dense.model.named_parameters():
        candidate_parameter = candidate_parameters[name]
        if dense_parameter.grad is None or candidate_parameter.grad is None:
            continue
        difference = (dense_parameter.grad.float() - candidate_parameter.grad.float()).abs()
        parameter_maximum = difference.max()
        if parameter_maximum > maximum_gradient_error:
            maximum_gradient_error = parameter_maximum
            maximum_gradient_name = name
        squared_gradient_error.add_(difference.square().sum())
        squared_dense_gradient.add_(dense_parameter.grad.float().square().sum())
        mean_gradient_errors.append(difference.mean())
        dense_maximum = dense_parameter.grad.float().abs().max()
        parameter_gradient_errors[name] = {
            "max_abs_error": parameter_maximum.item(),
            "mean_abs_error": difference.mean().item(),
            "dense_max_abs": dense_maximum.item(),
            "max_error_over_dense_max": (parameter_maximum / dense_maximum.clamp_min(1e-12)).item(),
        }
        compared += 1
    mean_gradient_error = torch.stack(mean_gradient_errors).mean() if mean_gradient_errors else maximum_gradient_error
    loss_error = abs(dense_loss.item() - candidate_loss.item())
    gradient_error = maximum_gradient_error.item()
    relative_gradient_l2 = (squared_gradient_error.sqrt() / squared_dense_gradient.sqrt().clamp_min(1e-12)).item()
    passed = (
        loss_error <= args.loss_atol
        and logit_errors["max_abs"] <= args.logit_atol
        and logit_errors["relative_l2"] <= args.logit_rtol
        and log_prob_errors["max_abs"] <= args.logprob_atol
        and log_prob_errors["relative_l2"] <= args.logprob_rtol
        and gradient_error <= args.gradient_atol
        and relative_gradient_l2 <= args.gradient_rtol
    )
    result = {
        "status": "passed" if passed else "failed",
        "tolerances": {
            "loss_atol": args.loss_atol,
            "logit_atol": args.logit_atol,
            "logit_relative_l2": args.logit_rtol,
            "logprob_atol": args.logprob_atol,
            "logprob_relative_l2": args.logprob_rtol,
            "gradient_atol": args.gradient_atol,
            "gradient_relative_l2": args.gradient_rtol,
        },
        "copied_state": copied_state,
        "dense_loss": dense_loss.item(),
        "candidate_loss": candidate_loss.item(),
        "loss_abs_error": loss_error,
        "response_logits": logit_errors,
        "target_log_probabilities": log_prob_errors,
        "gradient_max_abs": gradient_error,
        "gradient_max_abs_parameter": maximum_gradient_name,
        "gradient_relative_l2": relative_gradient_l2,
        "gradient_mean_of_parameter_means": mean_gradient_error.item(),
        "parameter_gradient_errors": parameter_gradient_errors,
        "compared_parameter_gradients": compared,
    }
    candidate.zero_grad(set_to_none=True)
    del (
        dense,
        dense_model,
        dense_loss,
        candidate_loss,
        dense_logits,
        candidate_logits,
        dense_log_probs,
        candidate_log_probs,
    )
    torch.cuda.empty_cache()
    return result


def paired_correctness_passed(backend: BackendName, status: str) -> bool:
    """D0 is the reference; every candidate backend must pass its paired
    comparison."""

    expected = "reference_only" if backend == "d0" else "passed"
    return status == expected


def run_iteration(unit: Qwen3VLTrainUnit, *, nested_timing: bool) -> dict[str, float]:
    unit.zero_grad(set_to_none=True)
    forward_start = torch.cuda.Event(enable_timing=True)
    forward_end = torch.cuda.Event(enable_timing=True)
    backward_end = torch.cuda.Event(enable_timing=True)
    forward_start.record()
    loss = unit(record_nested_timing=nested_timing)
    forward_end.record()
    loss.backward()
    backward_end.record()
    backward_end.synchronize()
    result = {
        "loss": loss.item(),
        "forward_ms": forward_start.elapsed_time(forward_end),
        "backward_ms": forward_end.elapsed_time(backward_end),
    }
    result["combined_ms"] = result["forward_ms"] + result["backward_ms"]
    if nested_timing:
        result["transformer_forward_ms"] = unit.transformer_forward_ms()
        result["transformer_backward_ms"] = unit.transformer_backward_ms(backward_end)
    return result


def gradient_norm(parameters) -> Tensor:
    squared = torch.zeros((), device="cuda", dtype=torch.float32)
    for parameter in parameters:
        if parameter.grad is not None:
            squared.add_(parameter.grad.detach().float().square().sum())
    return squared.sqrt()


def optimizer_diagnostic(
    candidate: Qwen3VLTrainUnit,
    backend: BackendName,
    model_path: Path,
    plan: PrefixTreePlan,
    args: argparse.Namespace,
    pg_collection,
) -> dict[str, Any]:
    if backend == "d0":
        return {"status": "reference_only"}
    if args.layers > 2:
        raise ValueError("--optimizer-diagnostic is limited to one/two-layer validation")
    force_te_auto = backend == "s-te-u"
    dense_model, _ = build_qwen3_vl_model(
        model_path=model_path,
        backend="d0",
        plan=plan,
        layers=args.layers,
        load_checkpoint=args.load_checkpoint,
        full_recompute=args.full_recompute,
        pg_collection=pg_collection,
        force_te_auto=force_te_auto,
    )
    copied_state = copy_model_state(candidate.model, dense_model)
    dense = Qwen3VLTrainUnit(dense_model, plan, "dense", args.seed)
    if backend == "s-te-u":
        os.environ["NVTE_FUSED_ATTN"] = "0"
    candidate.zero_grad(set_to_none=True)
    dense.zero_grad(set_to_none=True)
    candidate_loss = candidate()
    dense_loss = dense()
    candidate_loss.backward()
    dense_loss.backward()
    candidate_pre_clip = torch.nn.utils.clip_grad_norm_(candidate.parameters(), max_norm=1.0)
    dense_pre_clip = torch.nn.utils.clip_grad_norm_(dense.parameters(), max_norm=1.0)
    candidate_post_clip = gradient_norm(candidate.parameters())
    dense_post_clip = gradient_norm(dense.parameters())
    optimizer_options = {
        "lr": 1e-6,
        "betas": (0.9, 0.98),
        "weight_decay": 0.1,
    }
    candidate_optimizer = torch.optim.AdamW(candidate.parameters(), **optimizer_options)
    dense_optimizer = torch.optim.AdamW(dense.parameters(), **optimizer_options)
    candidate_optimizer.step()
    dense_optimizer.step()

    dense_parameters = dict(dense.model.named_parameters())
    maximum_parameter_error = torch.zeros((), device="cuda", dtype=torch.float32)
    maximum_state_error = torch.zeros((), device="cuda", dtype=torch.float32)
    all_finite = True
    state_tensor_count = 0
    for name, candidate_parameter in candidate.model.named_parameters():
        dense_parameter = dense_parameters[name]
        maximum_parameter_error = torch.maximum(
            maximum_parameter_error,
            (candidate_parameter.float() - dense_parameter.float()).abs().max(),
        )
        candidate_state = candidate_optimizer.state[candidate_parameter]
        dense_state = dense_optimizer.state[dense_parameter]
        if set(candidate_state) != set(dense_state):
            raise RuntimeError(f"optimizer state keys differ for {name}")
        for state_name, candidate_value in candidate_state.items():
            dense_value = dense_state[state_name]
            if not isinstance(candidate_value, Tensor):
                continue
            state_tensor_count += 1
            all_finite = all_finite and bool(torch.isfinite(candidate_value).all())
            state_error = (candidate_value.float() - dense_value.float()).abs().max().to("cuda")
            maximum_state_error = torch.maximum(
                maximum_state_error,
                state_error,
            )
    result = {
        "status": "passed" if all_finite else "failed",
        "implementation": "torch.optim.AdamW with BF16 parameters",
        "settings": {"lr": 1e-6, "betas": [0.9, 0.98], "weight_decay": 0.1, "grad_clip": 1.0},
        "copied_state": copied_state,
        "dense_loss": dense_loss.item(),
        "candidate_loss": candidate_loss.item(),
        "dense_pre_clip_grad_norm": dense_pre_clip.item(),
        "candidate_pre_clip_grad_norm": candidate_pre_clip.item(),
        "dense_post_clip_grad_norm": dense_post_clip.item(),
        "candidate_post_clip_grad_norm": candidate_post_clip.item(),
        "maximum_parameter_abs_error_after_step": maximum_parameter_error.item(),
        "maximum_optimizer_state_abs_error": maximum_state_error.item(),
        "optimizer_state_tensor_count": state_tensor_count,
        "all_candidate_state_finite": all_finite,
    }
    del candidate_optimizer, dense_optimizer, dense, dense_model, dense_loss, candidate_loss
    candidate.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return result


def benchmark_train_unit(unit: Qwen3VLTrainUnit, args: argparse.Namespace) -> dict[str, Any]:
    cold_start = time.monotonic()
    run_iteration(unit, nested_timing=False)
    cold_start_seconds = time.monotonic() - cold_start
    for _ in range(max(args.warmup - 1, 0)):
        run_iteration(unit, nested_timing=False)
    unit.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    base_allocated = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()

    samples = [run_iteration(unit, nested_timing=True) for _ in range(args.iterations)]
    forward = [sample["forward_ms"] for sample in samples]
    backward = [sample["backward_ms"] for sample in samples]
    combined = [sample["combined_ms"] for sample in samples]
    transformer_forward = [sample["transformer_forward_ms"] for sample in samples]
    transformer_backward = [sample["transformer_backward_ms"] for sample in samples]
    last_loss = samples[-1]["loss"]
    if not torch.isfinite(torch.tensor(last_loss)):
        raise FloatingPointError(f"non-finite loss: {last_loss}")
    return {
        "status": "passed",
        "cold_start_seconds": cold_start_seconds,
        "forward": summarize_samples(forward),
        "backward": summarize_samples(backward),
        "combined": summarize_samples(combined),
        "transformer_forward": summarize_samples(transformer_forward),
        "transformer_backward": summarize_samples(transformer_backward),
        "loss": summarize_values([sample["loss"] for sample in samples]),
        "base_allocated_bytes": base_allocated,
        "base_reserved_bytes": base_reserved,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "incremental_peak_allocated_bytes": torch.cuda.max_memory_allocated() - base_allocated,
        "incremental_peak_reserved_bytes": torch.cuda.max_memory_reserved() - base_reserved,
        "gradient_evidence": gradient_evidence(unit.model),
        "raw_samples": samples,
    }


def instrument_attention(unit: Qwen3VLTrainUnit, layers: int) -> dict[str, Any]:
    recorder = AttentionRecorder()
    attached = attach_attention_recorder(unit.model, recorder)
    if attached != layers:
        raise RuntimeError(f"expected {layers} core-attention modules, attached recorder to {attached}")
    unit.zero_grad(set_to_none=True)
    forward_start = torch.cuda.Event(enable_timing=True)
    forward_end = torch.cuda.Event(enable_timing=True)
    backward_end = torch.cuda.Event(enable_timing=True)
    recorder.set_phase("model_forward")
    forward_start.record()
    loss = unit(record_nested_timing=False)
    forward_end.record()
    recorder.set_phase("model_backward")
    loss.backward()
    backward_end.record()
    timings = recorder.summarize()
    forward_ms = forward_start.elapsed_time(forward_end)
    backward_ms = forward_end.elapsed_time(backward_end)
    original_forward = timings.get("original_forward", 0.0)
    backward_attention = timings.get("recompute_forward", 0.0) + timings.get("attention_backward", 0.0)
    attach_attention_recorder(unit.model, None)
    return {
        "status": "passed",
        "attached_layers": attached,
        "outer_forward_ms": forward_ms,
        "outer_backward_ms": backward_ms,
        "timings_ms": timings,
        "original_forward_percent": 100.0 * original_forward / forward_ms,
        "backward_recompute_plus_attention_percent": 100.0 * backward_attention / backward_ms,
    }


def profile_train_unit(unit: Qwen3VLTrainUnit, output: Path) -> dict[str, Any]:
    """Capture one post-warmup training iteration outside the primary timing
    window."""

    from torch.profiler import ProfilerActivity, profile

    unit.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as profiler:
        loss = unit(record_nested_timing=False)
        loss.backward()
    torch.cuda.synchronize()
    output.parent.mkdir(parents=True, exist_ok=True)
    profiler.export_chrome_trace(str(output))
    events = profiler.events()
    cuda_events = [event for event in events if event.device_type == torch.autograd.DeviceType.CUDA]
    return {
        "status": "passed",
        "trace": str(output),
        "events": len(events),
        "cuda_events": len(cuda_events),
        "profiled_iterations": 1,
        "included_in_primary_timing": False,
    }


def main() -> None:
    args = parse_args()
    configure_megatron_config_lock(args.output)
    if not args.model_path.is_dir() or not (args.model_path / "config.json").is_file():
        raise FileNotFoundError(f"model path is not a local HF checkpoint: {args.model_path}")
    if args.iterations <= 0 or args.warmup <= 0:
        raise ValueError("warmup and iterations must be positive")
    te_environment(args.backend)
    plan = PrefixTreePlan.uniform(args.prompt, args.response, args.group)
    layout = backend_layout(args.backend)
    stage = "initialization"
    result: dict[str, Any] = {
        "schema_version": 1,
        "kind": "megatron_train_unit",
        "backend": args.backend,
        "layout": layout,
        "plan": plan.as_dict(),
        "settings": {
            "layers": args.layers,
            "load_checkpoint": args.load_checkpoint,
            "full_recompute": args.full_recompute,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "seed": args.seed,
            "model_path": str(args.model_path),
        },
    }
    try:
        with tp1_runtime(args.device, args.seed) as pg_collection:
            result["environment"] = runtime_environment()
            stage = "model_build"
            model_parallel_cuda_manual_seed(args.seed, force_reset_rng=True)
            torch.manual_seed(args.seed)
            model, metadata = build_qwen3_vl_model(
                model_path=args.model_path,
                backend=args.backend,
                plan=plan,
                layers=args.layers,
                load_checkpoint=args.load_checkpoint,
                full_recompute=args.full_recompute,
                pg_collection=pg_collection,
            )
            result["model"] = metadata.__dict__
            unit = Qwen3VLTrainUnit(model, plan, layout, args.seed)
            if args.compare_d0:
                stage = "paired_correctness"
                result["paired_correctness"] = paired_model_correctness(
                    unit,
                    args.backend,
                    args.model_path,
                    plan,
                    args,
                    pg_collection,
                )
                if not paired_correctness_passed(args.backend, result["paired_correctness"]["status"]):
                    raise RuntimeError("paired D0 correctness thresholds failed")
            if args.backend == "s-te-u":
                os.environ["NVTE_FUSED_ATTN"] = "0"
            result["environment"]["te_forward_environment"] = {
                name: os.environ.get(name) for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN")
            }
            stage = "primary_benchmark"
            result["benchmark"] = benchmark_train_unit(unit, args)
            result["te_backend_selection"] = selected_te_backend(args.backend)
            if args.instrument_attention:
                stage = "attention_instrumentation"
                result["integrated_attention"] = instrument_attention(unit, args.layers)
            if args.profile_output is not None:
                stage = "profiler"
                result["profiler"] = profile_train_unit(unit, args.profile_output)
            if args.optimizer_diagnostic:
                stage = "optimizer_diagnostic"
                result["optimizer_diagnostic"] = optimizer_diagnostic(
                    unit,
                    args.backend,
                    args.model_path,
                    plan,
                    args,
                    pg_collection,
                )
                if result["optimizer_diagnostic"]["status"] == "failed":
                    raise RuntimeError("optimizer diagnostic produced non-finite state")
    except torch.cuda.OutOfMemoryError as error:
        result["failure"] = {
            "type": "cuda_oom",
            "stage": stage,
            "message": str(error),
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
        }
    except Exception as error:
        result["failure"] = {"type": type(error).__name__, "stage": stage, "message": str(error)}
        raise
    finally:
        if args.backend in ("d-ffa", "s-ffa") and "environment" in result:
            result["environment"]["magi_loaded_libraries"] = loaded_magi_libraries()
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized + "\n", encoding="utf-8")
        logger.info("%s", serialized)


if __name__ == "__main__":
    main()
