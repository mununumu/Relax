# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from unittest.mock import patch

import pytest
import torch

from relax.backends.megatron.data import DataIterator, get_batch
from relax.backends.megatron.prefix_share.types import PrefixShareBatchMetadata


def test_get_batch_compacts_finalized_microbatch() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Prefix Share get_batch integration requires CUDA")
    tokens = [
        torch.tensor([1, 2, 3, 4, 5], device="cuda"),
        torch.tensor([1, 2, 3, 6, 7], device="cuda"),
        torch.tensor([8, 9, 10, 11], device="cuda"),
    ]
    rollout_data = {
        "tokens": tokens,
        "total_lengths": [5, 5, 4],
        "response_lengths": [2, 2, 2],
        "loss_masks": [torch.ones(2, dtype=torch.int, device="cuda") for _ in range(3)],
        "multimodal_train_inputs": None,
        "prefix_hash": [torch.tensor(list(value), dtype=torch.uint8) for value in (b"a" * 32, b"a" * 32, b"b" * 32)],
    }
    args = Namespace(
        train_prefix_share=True,
        train_prefix_share_attention_backend="magi",
        partial_rollout=False,
        use_dynamic_global_batch_size=False,
        dynamic_context_parallel=False,
        uses_unsplit_forward=False,
        enable_mtp_training=False,
    )
    iterator = DataIterator(rollout_data, micro_batch_size=3)

    with (
        patch("relax.backends.megatron.data.get_args", return_value=args),
        patch("relax.backends.megatron.data.mpu.get_context_parallel_world_size", return_value=1),
        patch("relax.backends.megatron.data.mpu.get_context_parallel_rank", return_value=0),
        patch("relax.backends.megatron.data.mpu.get_context_parallel_group", return_value=None),
        patch("relax.backends.megatron.data.mpu.get_tensor_model_parallel_world_size", return_value=2),
    ):
        batch = get_batch(
            iterator,
            ["tokens", "total_lengths", "response_lengths", "loss_masks", "multimodal_train_inputs"],
            pad_multiplier=8,
            qkv_format="thd",
            is_vl_model=True,
        )

    assert batch["tokens"].shape == (1, 16)
    assert batch["tokens"][0, :11].tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert batch["prefix_share_predictor_indices"][0].tolist() == [2, 3]
    assert batch["prefix_share_predictor_indices"][1].tolist() == [2, 5]
    assert batch["prefix_share_predictor_indices"][2].tolist() == [8, 9]
    assert batch["full_loss_masks"].shape == batch["tokens"].shape
    assert len(batch["unconcat_tokens"]) == 3
    metadata = batch["packed_seq_params"].prefix_share_metadata
    assert isinstance(metadata, PrefixShareBatchMetadata)
    assert metadata.padded_token_count == 16
    assert metadata.layout.real_token_count == 11
    assert batch["prefix_share_stats"] == {
        "logical_tokens": 14,
        "physical_tokens": 11,
        "shared_responses": 2,
        "logical_prefix_tokens": 8,
        "saved_prefix_tokens": 3,
    }


def test_get_batch_flag_off_keeps_existing_layout() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Megatron get_batch integration requires CUDA")
    rollout_data = {
        "tokens": [
            torch.tensor([1, 2, 3, 4, 5], device="cuda"),
            torch.tensor([1, 2, 3, 6, 7], device="cuda"),
        ],
        "total_lengths": [5, 5],
        "response_lengths": [2, 2],
        "loss_masks": [torch.ones(2, dtype=torch.int, device="cuda") for _ in range(2)],
        "multimodal_train_inputs": None,
    }
    args = Namespace(
        train_prefix_share=False,
        partial_rollout=False,
        use_dynamic_global_batch_size=False,
        dynamic_context_parallel=False,
        uses_unsplit_forward=False,
        enable_mtp_training=False,
    )
    iterator = DataIterator(rollout_data, micro_batch_size=2)

    with (
        patch("relax.backends.megatron.data.get_args", return_value=args),
        patch("relax.backends.megatron.data.mpu.get_context_parallel_world_size", return_value=1),
        patch("relax.backends.megatron.data.mpu.get_context_parallel_rank", return_value=0),
        patch("relax.backends.megatron.data.mpu.get_tensor_model_parallel_world_size", return_value=2),
    ):
        batch = get_batch(
            iterator,
            ["tokens", "total_lengths", "response_lengths", "loss_masks", "multimodal_train_inputs"],
            pad_multiplier=8,
            qkv_format="thd",
            is_vl_model=True,
        )

    assert batch["tokens"][0, :10].tolist() == [1, 2, 3, 4, 5, 1, 2, 3, 6, 7]
    assert "prefix_share_predictor_indices" not in batch
    assert not hasattr(batch["packed_seq_params"], "prefix_share_metadata")
