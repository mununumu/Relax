# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from dataclasses import fields
from unittest.mock import patch

import pytest
import torch

from relax.utils.training.prefix_hash import compute_prefix_hash, prepare_prefix_hashes
from relax.utils.types import Sample
from relax.utils.utils import convert_samples_to_train_data


def _sample(*, suffix: list[int], group_index: int = 0) -> Sample:
    return Sample(
        group_index=group_index,
        index=len(suffix),
        tokens=[1, 2, 3, *suffix],
        response_length=len(suffix),
        multimodal_train_inputs={
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "pixel_values": torch.arange(8, dtype=torch.float32).view(2, 4),
        },
        reward=1.0,
    )


def test_prefix_hash_excludes_response_and_is_mapping_order_independent() -> None:
    pixel_values = torch.arange(4)
    strided_storage = torch.full((2, 4), -1)
    strided_storage[:, ::2] = pixel_values.view(2, 2)
    strided_pixel_values = strided_storage[:, ::2]
    assert not strided_pixel_values.is_contiguous()
    mm_a = {
        "pixel_values": pixel_values.view(2, 2),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "scalar": torch.tensor(3, dtype=torch.bfloat16),
    }
    mm_b = {
        "scalar": torch.tensor(3, dtype=torch.bfloat16),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "pixel_values": strided_pixel_values,
    }

    assert compute_prefix_hash([1, 2, 3, 4], 3, mm_a) == compute_prefix_hash([1, 2, 3, 9, 10], 3, mm_b)
    assert compute_prefix_hash([1, 2, 3, 4], 3, mm_a) != compute_prefix_hash([1, 2, 4, 4], 3, mm_a)
    assert compute_prefix_hash([1, 2, 3, 4], 3, mm_a) != compute_prefix_hash(
        [1, 2, 3, 4], 3, {**mm_a, "pixel_values": mm_a["pixel_values"].float()}
    )


def test_prepare_prefix_hashes_validates_native_groups() -> None:
    samples = [_sample(suffix=[4]), _sample(suffix=[8, 9])]
    with patch(
        "relax.utils.training.prefix_hash.compute_prefix_hash",
        wraps=compute_prefix_hash,
    ) as compute:
        hashes = prepare_prefix_hashes(samples)
    assert hashes[0] == hashes[1] == samples[0].prefix_hash == samples[1].prefix_hash
    assert compute.call_count == 1

    samples[1].multimodal_train_inputs["pixel_values"][0, 0] = -1
    for sample in samples:
        sample.prefix_hash = None
    with pytest.raises(ValueError, match="inconsistent"):
        prepare_prefix_hashes(samples)


def test_convert_samples_writes_fixed_width_prefix_hash_tensor() -> None:
    args = Namespace(
        custom_reward_post_process_path=None,
        advantage_estimator="ppo",
        rewards_normalization=False,
        reward_key=None,
        multimodal_keys={"image": "image"},
        use_opd=False,
        debug_train_only=False,
        train_prefix_share=True,
    )
    samples = [_sample(suffix=[4]), _sample(suffix=[8, 9])]

    data = convert_samples_to_train_data(args, samples)

    assert data["prefix_hash"].shape == (2, 32)
    assert data["prefix_hash"].dtype == torch.uint8


def test_convert_samples_does_not_change_baseline_contract() -> None:
    args = Namespace(
        custom_reward_post_process_path=None,
        advantage_estimator="ppo",
        rewards_normalization=False,
        reward_key=None,
        multimodal_keys=None,
        use_opd=False,
        debug_train_only=True,
        train_prefix_share=False,
    )

    data = convert_samples_to_train_data(args, [_sample(suffix=[4])])

    assert "prefix_hash" not in data


def test_prefix_hash_field_is_appended_to_preserve_sample_positional_abi() -> None:
    assert fields(Sample)[-1].name == "prefix_hash"
    sample = Sample(None, None, "prompt", [1], [1], None, None, "response", 1)
    assert sample.response == "response"
    assert sample.response_length == 1
    assert sample.prefix_hash is None


def test_prepare_prefix_hashes_rejects_media_placeholder_in_response() -> None:
    sample = _sample(suffix=[151655])

    with pytest.raises(ValueError, match="media placeholders"):
        prepare_prefix_hashes([sample])
