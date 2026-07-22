# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from unittest.mock import patch

import torch

from relax.backends.megatron.loss import get_responses, get_values


def test_prefix_share_predictor_gather_preserves_order_and_sums_gradient() -> None:
    logits = torch.arange(8 * 3, dtype=torch.float32).view(1, 8, 3).requires_grad_()
    logical_tokens = [torch.tensor([10, 11, 20, 21]), torch.tensor([10, 11, 30, 31])]
    predictor_indices = (torch.tensor([1, 2]), torch.tensor([1, 4]))
    args = Namespace(
        qkv_format="thd",
        loss_type="ppo",
        sft_chunked_logits=False,
        rollout_temperature=1.0,
        allgather_cp=False,
    )

    with patch("relax.backends.megatron.loss.mpu.get_context_parallel_world_size", return_value=1):
        chunks = list(
            get_responses(
                logits,
                args=args,
                unconcat_tokens=logical_tokens,
                total_lengths=[4, 4],
                response_lengths=[2, 2],
                response_logit_indices=predictor_indices,
            )
        )

    assert chunks[0][0].tolist() == logits.detach()[0, [1, 2]].tolist()
    assert chunks[1][0].tolist() == logits.detach()[0, [1, 4]].tolist()
    assert chunks[0][1].tolist() == [20, 21]
    assert chunks[1][1].tolist() == [30, 31]

    sum(chunk.sum() for chunk, _ in chunks).backward()
    torch.testing.assert_close(logits.grad[0, 1], torch.full((3,), 2.0))


def test_prefix_share_value_gather_uses_physical_predictors() -> None:
    logits = torch.arange(8, dtype=torch.float32).view(1, 8, 1)
    logical_tokens = [torch.tensor([10, 11, 20, 21]), torch.tensor([10, 11, 30, 31])]
    predictor_indices = (torch.tensor([1, 2]), torch.tensor([1, 4]))
    args = Namespace(
        qkv_format="thd",
        loss_type="value_loss",
        sft_chunked_logits=False,
        rollout_temperature=1.0,
        allgather_cp=False,
    )

    with patch("relax.backends.megatron.loss.mpu.get_context_parallel_world_size", return_value=1):
        _, result = get_values(
            logits,
            args=args,
            unconcat_tokens=logical_tokens,
            total_lengths=[4, 4],
            response_lengths=[2, 2],
            response_logit_indices=predictor_indices,
        )

    assert [values.tolist() for values in result["values"]] == [[1.0, 2.0], [1.0, 4.0]]
