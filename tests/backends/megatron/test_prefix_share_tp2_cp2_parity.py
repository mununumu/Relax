# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Opt-in flattened-vs-tree parity test on TP2 x CP2."""

from __future__ import annotations

import math
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.nn.functional import all_reduce

from relax.backends.megatron.prefix_share.attention import MagiPrefixExecution


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _TinyTPAttention(nn.Module):
    def __init__(self, *, hidden_size: int, num_heads: int, num_query_groups: int, head_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_query_groups = num_query_groups
        self.head_dim = head_dim
        self.embedding = nn.Embedding(512, hidden_size)
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_query_groups * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_query_groups * head_dim, bias=False)
        self.output = nn.Linear(num_heads * head_dim, 16, bias=False)

        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.5)
        for projection in (self.q_proj, self.k_proj, self.v_proj, self.output):
            nn.init.xavier_uniform_(projection.weight)

    def qkv(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.q_proj(hidden).view(-1, self.num_heads, self.head_dim),
            self.k_proj(hidden).view(-1, self.num_query_groups, self.head_dim),
            self.v_proj(hidden).view(-1, self.num_query_groups, self.head_dim),
        )

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.output(hidden.flatten(1))


def _causal_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    repeats = query.size(1) // key.size(1)
    key = key.repeat_interleave(repeats, dim=1)
    value = value.repeat_interleave(repeats, dim=1)
    scores = torch.einsum("thd,shd->hts", query, key) / math.sqrt(query.size(-1))
    causal = torch.ones(query.size(0), key.size(0), dtype=torch.bool, device=query.device).tril()
    probabilities = torch.softmax(scores.float().masked_fill(~causal, float("-inf")), dim=-1).to(value.dtype)
    return torch.einsum("hts,shd->thd", probabilities, value)


def _logical_batch(device: torch.device) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    shared = torch.arange(257, device=device) % 509
    first_response = (torch.arange(65, device=device) + 101) % 509
    second_response = (torch.arange(65, device=device) + 307) % 509
    tokens = [
        torch.cat((shared, first_response)),
        torch.cat((shared, second_response)),
    ]
    paths = [
        torch.arange(322, device=device),
        torch.cat((torch.arange(257, device=device), torch.arange(322, 387, device=device))),
    ]
    return tokens, paths


def _flattened_forward(
    model: _TinyTPAttention,
    logical_tokens: list[torch.Tensor],
    tp_group: dist.ProcessGroup,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    response_logits = []
    response_scores = []
    for tokens in logical_tokens:
        query, key, value = model.qkv(model.embedding(tokens))
        logits = model.logits(_causal_attention(query, key, value))
        score = all_reduce(logits.float().square().mean(-1), group=tp_group)
        response_logits.append(logits[256:-1])
        response_scores.append(score[256:-1])
    return response_logits, response_scores


def _tree_forward(
    model: _TinyTPAttention,
    execution: MagiPrefixExecution,
    tp_group: dist.ProcessGroup,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    from relax.backends.megatron.prefix_share.recovery import (
        iter_local_response_indices,
        recover_distributed_values,
    )

    local_hidden = execution.dispatch_replicated(model.embedding(execution.plan.tokens))
    query, key, value = model.qkv(local_hidden)
    local_logits = model.logits(execution.attention(query, key, value, softmax_scale=None))
    local_score = all_reduce(local_logits.float().square().mean(-1), group=tp_group)

    response_indices = list(iter_local_response_indices(execution))
    output_rows = [(local_logits.detach().index_select(0, rows), offsets) for rows, offsets in response_indices]
    loss_rows = [(local_score.index_select(0, rows), offsets) for rows, offsets in response_indices]
    recovered = recover_distributed_values(
        execution,
        [logits for logits, _ in output_rows] + [score for score, _ in loss_rows],
        [offsets for _, offsets in output_rows] + [offsets for _, offsets in loss_rows],
        [65, 65, 65, 65],
    )
    return recovered[:2], recovered[2:]


def _assert_relative_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> None:
    expected_norm = torch.linalg.vector_norm(expected.float())
    error_norm = torch.linalg.vector_norm(actual.float() - expected.float())
    assert expected_norm > absolute_tolerance
    assert error_norm <= relative_tolerance * expected_norm + absolute_tolerance, (
        f"relative error={(error_norm / expected_norm).item():.6f}, "
        f"error norm={error_norm.item():.6e}, reference norm={expected_norm.item():.6e}"
    )


def _run_tp2_cp2_parity(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    from megatron.core import parallel_state

    from relax.backends.megatron.cp_utils import slice_log_prob_with_cp
    from relax.backends.megatron.prefix_share.materialize import build_prefix_tree

    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=1,
            context_parallel_size=2,
            expert_model_parallel_size=1,
            create_gloo_process_groups=False,
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        cp_rank = parallel_state.get_context_parallel_rank()
        device = torch.device("cuda", rank)

        torch.manual_seed(2026 + tp_rank)
        model = _TinyTPAttention(
            hidden_size=32,
            num_heads=2,
            num_query_groups=1,
            head_dim=64,
        ).to(device=device, dtype=torch.bfloat16)
        logical_tokens, paths = _logical_batch(device)
        plan = build_prefix_tree(
            logical_tokens,
            paths,
            total_lengths=[322, 322],
            response_lengths=[65, 65],
        )
        assert plan.physical_token_count == 387
        execution = MagiPrefixExecution.create(
            plan,
            cp_group=cp_group,
            num_heads_q=2,
            num_heads_kv=1,
            head_dim=64,
        )
        assert execution.key.pad_size > 0

        flat_logits, flat_scores = _flattened_forward(model, logical_tokens, tp_group)
        flat_loss = torch.cat(flat_scores).float().mean()
        assert torch.linalg.vector_norm(torch.cat(flat_logits).float()) > 1.0
        assert flat_loss > 1e-4
        flat_loss.backward()
        flat_gradients = {
            name: parameter.grad.detach().float().clone() for name, parameter in model.named_parameters()
        }
        model.zero_grad(set_to_none=True)

        tree_logits, tree_scores = _tree_forward(model, execution, tp_group)
        for actual, expected in zip(tree_logits, flat_logits, strict=True):
            _assert_relative_close(
                actual,
                expected.detach(),
                relative_tolerance=3e-2,
                absolute_tolerance=1e-4,
            )

        local_scores = [
            slice_log_prob_with_cp(
                score,
                total_length=322,
                response_length=65,
                qkv_format="thd",
                padded_total_length=328,
                dynamic_cp_size=2,
                dynamic_cp_rank=cp_rank,
            )
            for score in tree_scores
        ]
        tree_loss = sum(score.float().sum() for score in local_scores) / 130
        reduced_tree_loss = tree_loss.detach().clone()
        dist.all_reduce(reduced_tree_loss, group=cp_group)
        torch.testing.assert_close(reduced_tree_loss, flat_loss.detach(), atol=1e-5, rtol=1e-2)

        tree_loss.backward()
        for name, parameter in model.named_parameters():
            tree_gradient = parameter.grad.detach().float().clone()
            dist.all_reduce(tree_gradient, group=cp_group)
            _assert_relative_close(
                tree_gradient,
                flat_gradients[name],
                relative_tolerance=5e-2,
                absolute_tolerance=1e-5,
            )
    finally:
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def test_prefix_share_tp2_cp2_flattened_parity() -> None:
    if os.environ.get("RUN_PREFIX_SHARE_DISTRIBUTED_TEST") != "1":
        pytest.skip("set RUN_PREFIX_SHARE_DISTRIBUTED_TEST=1 to run the TP2 x CP2 parity test")
    if torch.cuda.device_count() < 4:
        pytest.skip("the Prefix Share TP2 x CP2 parity test requires four CUDA devices")
    pytest.importorskip("magi_attention")

    mp.spawn(_run_tp2_cp2_parity, args=(4, _free_port()), nprocs=4, join=True)
