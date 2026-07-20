# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import os
import socket
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


def source_commit(path: Path) -> str:
    completed = subprocess.run(
        ["git", "-c", f"safe.directory={path}", "-C", str(path), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() or "unknown"


def visible_gpu_identifier() -> str:
    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", maxsplit=1)[0]


def loaded_magi_libraries() -> list[str]:
    """Return Magi shared objects actually mapped by this process after FFA
    use."""

    maps_path = Path("/proc/self/maps")
    if not maps_path.is_file():
        return []
    libraries = set()
    for line in maps_path.read_text(encoding="utf-8").splitlines():
        path = line.rsplit(maxsplit=1)[-1]
        if "/magi_attention/" in path and path.endswith(".so"):
            libraries.add(path)
    return sorted(libraries)


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


@contextmanager
def tp1_runtime(device_index: int, seed: int) -> Iterator[ProcessGroupCollection]:
    """Initialize the world-size-one NCCL and MCore state required by TE
    modules."""

    if dist.is_initialized() or parallel_state.is_initialized():
        raise RuntimeError("tp1_runtime requires a fresh standalone process")
    torch.cuda.set_device(device_index)
    port = _free_local_port()
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=0,
        world_size=1,
    )
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            create_gloo_process_groups=False,
            local_world_size=1,
        )
        model_parallel_cuda_manual_seed(seed, force_reset_rng=True)
        yield ProcessGroupCollection.use_mpu_process_groups()
    finally:
        if parallel_state.is_initialized():
            parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()
