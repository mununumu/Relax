#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from torch import Tensor, nn

from relax.utils.logging_utils import get_logger
from scripts.benchmarks.prefix_train_prevalidation.backends import (
    BACKEND_NAMES,
    AttentionRecorder,
    BackendName,
    backend_layout,
    build_core_attention,
)
from scripts.benchmarks.prefix_train_prevalidation.layouts import Layout, PrefixTreePlan
from scripts.benchmarks.prefix_train_prevalidation.runtime import (
    loaded_magi_libraries,
    source_commit,
    tp1_runtime,
    visible_gpu_identifier,
)


logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dense/shared attention correctness and performance benchmark")
    parser.add_argument("--backend", choices=BACKEND_NAMES, required=True)
    parser.add_argument("--prompt", type=int, required=True)
    response_group = parser.add_mutually_exclusive_group(required=True)
    response_group.add_argument("--response", type=int)
    response_group.add_argument("--responses", help="comma-separated unequal response lengths")
    parser.add_argument("--group", type=int, help="required with --response")
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--output-atol", type=float, default=0.02)
    parser.add_argument("--gradient-atol", type=float, default=0.125)
    parser.add_argument("--gradient-rtol", type=float, default=0.01)
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def make_plan(args: argparse.Namespace) -> PrefixTreePlan:
    if args.response is not None:
        if args.group is None:
            raise ValueError("--group is required with --response")
        return PrefixTreePlan.uniform(args.prompt, args.response, args.group)
    if args.group is not None:
        raise ValueError("--group cannot be used with --responses")
    lengths = tuple(int(value) for value in args.responses.split(","))
    return PrefixTreePlan(prompt_length=args.prompt, response_lengths=lengths)


def make_config(args: argparse.Namespace) -> TransformerConfig:
    return TransformerConfig(
        num_layers=1,
        hidden_size=args.heads * args.head_dim,
        num_attention_heads=args.heads,
        num_query_groups=args.kv_heads,
        kv_channels=args.head_dim,
        ffn_hidden_size=4 * args.heads * args.head_dim,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        sequence_parallel=False,
        attention_softmax_in_fp32=True,
        deterministic_mode=args.deterministic,
    )


def make_packed_seq_params(plan: PrefixTreePlan, layout: Layout, device: torch.device) -> PackedSeqParams:
    if layout == "dense":
        cumulative = plan.dense_cu_seqlens
        maximum = plan.prompt_length + max(plan.response_lengths)
    else:
        cumulative = (0, plan.shared_tokens)
        maximum = plan.shared_tokens
    cu_seqlens = torch.tensor(cumulative, device=device, dtype=torch.int32)
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=maximum,
        max_seqlen_kv=maximum,
    )


def make_core(
    backend: BackendName, plan: PrefixTreePlan, config: TransformerConfig, pg_collection, deterministic: bool
):
    builder = build_core_attention(backend, plan, deterministic=deterministic)
    core = builder(
        config=config,
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        cp_comm_type=None,
        softmax_scale=None,
        pg_collection=pg_collection,
    )
    return core.cuda()


def make_shared_inputs(plan: PrefixTreePlan, args: argparse.Namespace) -> tuple[Tensor, Tensor, Tensor]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(args.seed)
    shape_q = (plan.shared_tokens, args.heads, args.head_dim)
    shape_kv = (plan.shared_tokens, args.kv_heads, args.head_dim)
    query = torch.randn(shape_q, generator=generator, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(shape_kv, generator=generator, device="cuda", dtype=torch.bfloat16)
    value = torch.randn(shape_kv, generator=generator, device="cuda", dtype=torch.bfloat16)
    return query, key, value


def physical_inputs(plan: PrefixTreePlan, inputs: tuple[Tensor, Tensor, Tensor], layout: Layout) -> tuple[Tensor, ...]:
    if layout == "shared":
        physical = tuple(tensor.detach().clone() for tensor in inputs)
    else:
        dense_index = torch.cat(
            [plan.branch_token_indices("shared", branch, device="cuda") for branch in range(plan.group_size)]
        )
        physical = tuple(tensor.index_select(0, dense_index).detach() for tensor in inputs)
    query, key, value = physical
    interleaved_qkv = torch.empty(
        (value.size(0), value.size(1) * 6, value.size(2)),
        device=value.device,
        dtype=value.dtype,
    )
    strided_value = interleaved_qkv[:, ::6, :]
    strided_value.copy_(value)
    if strided_value.is_contiguous() or strided_value.stride(-1) != 1:
        raise RuntimeError(f"failed to construct Qwen-style V stride: {strided_value.stride()}")
    return (
        query.requires_grad_(True),
        key.requires_grad_(True),
        strided_value.detach().requires_grad_(True),
    )


def core_forward(
    core: nn.Module,
    inputs: tuple[Tensor, Tensor, Tensor],
    packed_seq_params: PackedSeqParams,
) -> Tensor:
    return core(
        *inputs,
        None,
        attn_mask_type=AttnMaskType.causal,
        attention_bias=None,
        packed_seq_params=packed_seq_params,
    )


def logical_output(plan: PrefixTreePlan, output: Tensor, layout: Layout) -> Tensor:
    if layout == "dense":
        return output
    return torch.cat(
        [
            output.index_select(0, plan.branch_token_indices("shared", branch, device=output.device))
            for branch in range(plan.group_size)
        ]
    )


def shared_cotangent(plan: PrefixTreePlan, logical_cotangent: Tensor) -> Tensor:
    result = torch.zeros(
        (plan.shared_tokens, *logical_cotangent.shape[1:]),
        device=logical_cotangent.device,
        dtype=logical_cotangent.dtype,
    )
    logical_start = 0
    for branch, response_length in enumerate(plan.response_lengths):
        branch_length = plan.prompt_length + response_length
        logical_slice = logical_cotangent[logical_start : logical_start + branch_length]
        physical_index = plan.branch_token_indices("shared", branch, device=logical_cotangent.device)
        result.index_add_(0, physical_index, logical_slice)
        logical_start += branch_length
    return result


def error_stats(actual: Tensor, expected: Tensor) -> dict[str, float]:
    difference = (actual.float() - expected.float()).abs()
    denominator = expected.float().abs().clamp_min(1e-6)
    relative_l2 = difference.square().sum().sqrt() / expected.float().square().sum().sqrt().clamp_min(1e-12)
    flat_difference = difference.flatten()
    sample_limit = 1_000_000
    sample_stride = max((flat_difference.numel() + sample_limit - 1) // sample_limit, 1)
    quantile_sample = flat_difference[::sample_stride][:sample_limit]
    return {
        "max_abs": difference.max().item(),
        "mean_abs": difference.mean().item(),
        "p99_abs": torch.quantile(quantile_sample, 0.99).item(),
        "p99_sample_count": float(quantile_sample.numel()),
        "p99_sample_stride": float(sample_stride),
        "max_rel": (difference / denominator).max().item(),
        "relative_l2": relative_l2.item(),
    }


def mapped_gradient_stats(
    plan: PrefixTreePlan,
    dense_gradient: Tensor,
    shared_gradient: Tensor,
) -> dict[str, dict[str, float]]:
    dense_prefix = []
    dense_suffix = []
    for branch, response_length in enumerate(plan.response_lengths):
        start = plan.dense_cu_seqlens[branch]
        dense_prefix.append(dense_gradient[start : start + plan.prompt_length])
        dense_suffix.append(dense_gradient[start + plan.prompt_length : start + plan.prompt_length + response_length])
    shared_suffix = [shared_gradient[start:end] for start, end in plan.shared_suffix_ranges]
    return {
        "prefix_sum": error_stats(shared_gradient[: plan.prompt_length], torch.stack(dense_prefix).sum(dim=0)),
        "suffix": error_stats(torch.cat(shared_suffix), torch.cat(dense_suffix)),
    }


def sibling_isolation(
    plan: PrefixTreePlan,
    core: nn.Module,
    packed_seq_params: PackedSeqParams,
    physical_data: tuple[Tensor, Tensor, Tensor],
    layout: Layout,
    seed: int,
) -> dict[str, float]:
    if plan.group_size < 2:
        return {"forward_max_abs": 0.0, "dq_max_abs": 0.0, "dk_max_abs": 0.0, "dv_max_abs": 0.0}
    observed_branch = 0
    perturbed_branch = 1
    observed_index = plan.branch_token_indices(layout, observed_branch, device="cuda")
    if layout == "shared":
        sibling_start, sibling_end = plan.shared_suffix_ranges[perturbed_branch]
    else:
        sibling_start = plan.dense_cu_seqlens[perturbed_branch]
        sibling_end = plan.dense_cu_seqlens[perturbed_branch + 1]

    with torch.no_grad():
        baseline = core_forward(core, tuple(tensor.clone() for tensor in physical_data), packed_seq_params)
        perturbed_inputs = [tensor.clone() for tensor in physical_data]
        for tensor in perturbed_inputs:
            tensor[sibling_start:sibling_end].add_(1.0)
        perturbed = core_forward(core, tuple(perturbed_inputs), packed_seq_params)
        forward_error = (baseline.index_select(0, observed_index) - perturbed.index_select(0, observed_index)).abs()

    inputs = tuple(tensor.detach().clone().requires_grad_(True) for tensor in physical_data)
    output = core_forward(core, inputs, packed_seq_params)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed + 19)
    cotangent = torch.zeros_like(output)
    cotangent.index_copy_(
        0,
        observed_index,
        torch.randn(
            (observed_index.numel(), *output.shape[1:]),
            generator=generator,
            device=output.device,
            dtype=output.dtype,
        ),
    )
    output.backward(cotangent)
    reverse_errors = [tensor.grad[sibling_start:sibling_end].abs().max().item() for tensor in inputs]
    return {
        "forward_max_abs": forward_error.max().item(),
        "dq_max_abs": reverse_errors[0],
        "dk_max_abs": reverse_errors[1],
        "dv_max_abs": reverse_errors[2],
    }


def run_correctness(
    backend: BackendName,
    plan: PrefixTreePlan,
    args: argparse.Namespace,
    config: TransformerConfig,
    pg_collection,
) -> dict[str, Any]:
    if backend == "d0":
        return {"status": "reference_only"}
    candidate_layout = backend_layout(backend)
    shared_data = make_shared_inputs(plan, args)
    dense_inputs = physical_inputs(plan, shared_data, "dense")
    candidate_inputs = physical_inputs(plan, shared_data, candidate_layout)
    dense_core = make_core("d0", plan, config, pg_collection, args.deterministic)
    candidate_core = make_core(backend, plan, config, pg_collection, args.deterministic)
    if backend == "s-te-u":
        os.environ["NVTE_FUSED_ATTN"] = "0"
    dense_packed = make_packed_seq_params(plan, "dense", torch.device("cuda"))
    candidate_packed = make_packed_seq_params(plan, candidate_layout, torch.device("cuda"))

    dense_output = core_forward(dense_core, dense_inputs, dense_packed)
    first_forward_start = time.monotonic()
    candidate_output = core_forward(candidate_core, candidate_inputs, candidate_packed)
    torch.cuda.synchronize()
    first_forward_seconds = time.monotonic() - first_forward_start
    output_errors = error_stats(logical_output(plan, candidate_output, candidate_layout), dense_output)

    generator = torch.Generator(device="cuda")
    generator.manual_seed(args.seed + 1)
    logical_cotangent = torch.randn(
        dense_output.shape,
        generator=generator,
        device=dense_output.device,
        dtype=dense_output.dtype,
    )
    dense_output.backward(logical_cotangent)
    candidate_cotangent = (
        shared_cotangent(plan, logical_cotangent) if candidate_layout == "shared" else logical_cotangent
    )
    candidate_output.backward(candidate_cotangent)
    if candidate_layout == "shared":
        gradient_errors = {
            name: mapped_gradient_stats(plan, dense_tensor.grad, candidate_tensor.grad)
            for name, dense_tensor, candidate_tensor in zip(
                ("query", "key", "value"), dense_inputs, candidate_inputs, strict=True
            )
        }
    else:
        gradient_errors = {
            name: {"all_tokens": error_stats(candidate_tensor.grad, dense_tensor.grad)}
            for name, dense_tensor, candidate_tensor in zip(
                ("query", "key", "value"), dense_inputs, candidate_inputs, strict=True
            )
        }
    isolation_data = tuple(tensor.detach() for tensor in physical_inputs(plan, shared_data, candidate_layout))
    isolation = sibling_isolation(
        plan,
        candidate_core,
        candidate_packed,
        isolation_data,
        candidate_layout,
        args.seed,
    )
    maximum_gradient_error = max(
        metric["max_abs"] for tensor_metrics in gradient_errors.values() for metric in tensor_metrics.values()
    )
    maximum_gradient_relative_l2 = max(
        metric["relative_l2"] for tensor_metrics in gradient_errors.values() for metric in tensor_metrics.values()
    )
    prefix_gradient_atol = (
        args.gradient_atol * math.sqrt(plan.group_size) if candidate_layout == "shared" else args.gradient_atol
    )
    gradients_within_absolute_envelope = all(
        metric["max_abs"] <= (prefix_gradient_atol if region == "prefix_sum" else args.gradient_atol)
        for tensor_metrics in gradient_errors.values()
        for region, metric in tensor_metrics.items()
    )
    passed = (
        output_errors["max_abs"] <= args.output_atol
        and gradients_within_absolute_envelope
        and maximum_gradient_relative_l2 <= args.gradient_rtol
        and all(value == 0.0 for value in isolation.values())
    )
    return {
        "status": "passed" if passed else "failed",
        "tolerances": {
            "output_atol": args.output_atol,
            "suffix_gradient_atol": args.gradient_atol,
            "prefix_sum_gradient_atol": prefix_gradient_atol if candidate_layout == "shared" else None,
            "gradient_relative_l2": args.gradient_rtol,
        },
        "first_candidate_forward_seconds": first_forward_seconds,
        "output": output_errors,
        "gradients": gradient_errors,
        "maximum_gradient_abs_error": maximum_gradient_error,
        "maximum_gradient_relative_l2": maximum_gradient_relative_l2,
        "sibling_isolation": isolation,
    }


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


def run_benchmark(
    backend: BackendName,
    plan: PrefixTreePlan,
    args: argparse.Namespace,
    config: TransformerConfig,
    pg_collection,
) -> dict[str, Any]:
    layout = backend_layout(backend)
    shared_data = make_shared_inputs(plan, args)
    core = make_core(backend, plan, config, pg_collection, args.deterministic)
    if backend == "s-te-u":
        os.environ["NVTE_FUSED_ATTN"] = "0"
    packed = make_packed_seq_params(plan, layout, torch.device("cuda"))
    physical_data = physical_inputs(plan, shared_data, layout)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(args.seed + 2)
    cotangent = torch.randn(
        (plan.token_count(layout), args.heads * args.head_dim),
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )

    def iteration(measure: bool) -> tuple[float, float]:
        for tensor in physical_data:
            tensor.grad = None
        forward_start = torch.cuda.Event(enable_timing=measure)
        forward_end = torch.cuda.Event(enable_timing=measure)
        backward_end = torch.cuda.Event(enable_timing=measure)
        forward_start.record()
        output = core_forward(core, physical_data, packed)
        forward_end.record()
        output.backward(cotangent)
        backward_end.record()
        if not measure:
            return 0.0, 0.0
        backward_end.synchronize()
        return forward_start.elapsed_time(forward_end), forward_end.elapsed_time(backward_end)

    cold_start = time.monotonic()
    iteration(measure=False)
    torch.cuda.synchronize()
    cold_start_seconds = time.monotonic() - cold_start
    warmup_start = time.monotonic()
    for _ in range(max(args.warmup - 1, 0)):
        iteration(measure=False)
    torch.cuda.synchronize()
    warmup_seconds = time.monotonic() - warmup_start
    base_allocated = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    forward_samples = []
    backward_samples = []
    for _ in range(args.iterations):
        forward_ms, backward_ms = iteration(measure=True)
        forward_samples.append(forward_ms)
        backward_samples.append(backward_ms)
    combined_samples = [
        forward + backward for forward, backward in zip(forward_samples, backward_samples, strict=True)
    ]
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    median_combined_seconds = statistics.median(combined_samples) / 1000.0
    return {
        "status": "passed",
        "cold_start_seconds": cold_start_seconds,
        "warmup_seconds": warmup_seconds,
        "forward": summarize_samples(forward_samples),
        "backward": summarize_samples(backward_samples),
        "combined": summarize_samples(combined_samples),
        "base_allocated_bytes": base_allocated,
        "base_reserved_bytes": base_reserved,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "incremental_peak_allocated_bytes": peak_allocated - base_allocated,
        "incremental_peak_reserved_bytes": peak_reserved - base_reserved,
        "logical_tokens_per_second": plan.dense_tokens / median_combined_seconds,
        "logical_response_tokens_per_second": plan.response_tokens / median_combined_seconds,
        "physical_tokens_per_second": plan.token_count(layout) / median_combined_seconds,
        "valid_edges_per_second": (
            (plan.dense_valid_edges if layout == "dense" else plan.shared_valid_edges) / median_combined_seconds
        ),
        "raw_samples": [
            {"forward_ms": forward, "backward_ms": backward, "combined_ms": forward + backward}
            for forward, backward in zip(forward_samples, backward_samples, strict=True)
        ],
    }


def instrument_attention(
    backend: BackendName,
    plan: PrefixTreePlan,
    args: argparse.Namespace,
    config: TransformerConfig,
    pg_collection,
) -> dict[str, Any]:
    layout = backend_layout(backend)
    core = make_core(backend, plan, config, pg_collection, args.deterministic)
    if backend == "s-te-u":
        os.environ["NVTE_FUSED_ATTN"] = "0"
    recorder = AttentionRecorder()
    core.recorder = recorder
    inputs = physical_inputs(plan, make_shared_inputs(plan, args), layout)
    packed = make_packed_seq_params(plan, layout, torch.device("cuda"))
    cotangent = torch.ones(
        (plan.token_count(layout), args.heads * args.head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    recorder.set_phase("model_forward")
    output = core_forward(core, inputs, packed)
    recorder.set_phase("model_backward")
    output.backward(cotangent)
    return {"status": "passed", "timings_ms": recorder.summarize()}


def backend_analytics(backend: BackendName, plan: PrefixTreePlan, args: argparse.Namespace) -> dict[str, Any]:
    analytics: dict[str, Any] = {
        "qwen_value_stride": [args.kv_heads * args.head_dim * 6, args.head_dim * 6, 1],
    }
    if backend == "s-te-u":
        score_elements = plan.shared_tokens * plan.shared_tokens * args.heads
        analytics.update(
            {
                "computed_qk_token_pairs": plan.shared_tokens * plan.shared_tokens,
                "computed_qk_score_elements": score_elements,
                "computed_to_valid_tree_edge_ratio": (
                    plan.shared_tokens * plan.shared_tokens / plan.shared_valid_edges
                ),
                "bf16_score_tensor_bytes": score_elements * 2,
                "fp32_score_tensor_bytes": score_elements * 4,
                "note": "score/probability sizes are lower-bound allocation estimates for dense unfused attention",
            }
        )
    if backend == "s-te-2":
        gathered_tokens = plan.suffix_kv_cu_seqlens[-1]
        analytics.update(
            {
                "suffix_kv_gather_tokens": gathered_tokens,
                "suffix_kv_gather_bytes": gathered_tokens * args.kv_heads * args.head_dim * 2 * 2,
            }
        )
    if backend in ("d-ffa", "s-ffa"):
        layout = backend_layout(backend)
        analytics.update(
            {
                "contiguous_value_copy_bytes_per_forward": (
                    plan.token_count(layout) * args.kv_heads * args.head_dim * 2
                ),
                "magi_forward_atomic_reduction_enabled": layout == "shared",
                "magi_backward_dkv_atomic_reduction_enabled": True,
                "magi_range_count": plan.group_size if layout == "dense" else 1 + 2 * plan.group_size,
            }
        )
    return analytics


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


def configure_te_environment(backend: BackendName) -> None:
    expected = (
        {"NVTE_FLASH_ATTN": "1", "NVTE_FUSED_ATTN": "1", "NVTE_UNFUSED_ATTN": "1"}
        if backend == "s-te-u"
        else {"NVTE_FLASH_ATTN": "1", "NVTE_FUSED_ATTN": "0", "NVTE_UNFUSED_ATTN": "0"}
    )
    for name, value in expected.items():
        current = os.environ.get(name)
        if current is not None and current != value:
            raise ValueError(f"{name}={current} conflicts with required {value} for backend {backend}")
        os.environ[name] = value


def environment() -> dict[str, Any]:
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


def main() -> None:
    args = parse_args()
    configure_te_environment(args.backend)
    if args.deterministic:
        os.environ["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = "0"
    plan = make_plan(args)
    result: dict[str, Any] = {
        "schema_version": 1,
        "kind": "attention",
        "backend": args.backend,
        "layout": backend_layout(args.backend),
        "plan": plan.as_dict(),
        "backend_analytics": backend_analytics(args.backend, plan, args),
        "settings": {
            "heads": args.heads,
            "kv_heads": args.kv_heads,
            "head_dim": args.head_dim,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "seed": args.seed,
            "deterministic": args.deterministic,
            "output_atol": args.output_atol,
            "gradient_atol": args.gradient_atol,
            "gradient_rtol": args.gradient_rtol,
        },
    }
    stage = "initialization"
    try:
        with tp1_runtime(args.device, args.seed) as pg_collection:
            config = make_config(args)
            result["environment"] = environment()
            if not args.skip_correctness:
                stage = "correctness"
                result["correctness"] = run_correctness(args.backend, plan, args, config, pg_collection)
                if result["correctness"]["status"] == "failed":
                    raise RuntimeError("D0-referenced attention correctness thresholds failed")
            if not args.skip_benchmark:
                stage = "benchmark"
                result["benchmark"] = run_benchmark(args.backend, plan, args, config, pg_collection)
                result["te_backend_selection"] = selected_te_backend(args.backend)
                stage = "attention_instrumentation"
                result["instrumented_attention"] = instrument_attention(
                    args.backend, plan, args, config, pg_collection
                )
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
