# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch

from relax.backends.megatron.data import DataIterator
from relax.backends.megatron.prefix_share import (
    build_prefix_groups,
    compact_prefix_shared_tokens,
    select_prefix_shared_multimodal_inputs,
)
from relax.utils.utils import dict_to_tensordict


def test_build_prefix_groups_is_stable_and_keeps_singletons() -> None:
    hash_a = b"a" * 32
    hash_b = b"b" * 32
    groups = build_prefix_groups(
        [hash_a, hash_b, hash_a],
        total_lengths=[5, 6, 7],
        response_lengths=[2, 2, 4],
    )

    assert [group.prefix_hash for group in groups] == [hash_a, hash_b]
    assert groups[0].prefix_length == 3
    assert groups[0].response_positions == (0, 2)
    assert groups[0].suffix_lengths == (2, 4)
    assert groups[1].response_positions == (1,)


def test_build_prefix_groups_accepts_transfer_queue_hash_tensor() -> None:
    hashes = torch.stack(
        [
            torch.full((32,), ord("a"), dtype=torch.uint8),
            torch.full((32,), ord("a"), dtype=torch.uint8),
        ]
    )

    groups = build_prefix_groups(hashes, total_lengths=[5, 6], response_lengths=[2, 3])

    assert len(groups) == 1
    assert groups[0].prefix_hash == b"a" * 32
    assert groups[0].response_positions == (0, 1)


def test_prefix_hash_tensor_stays_response_aligned_after_dynamic_reindex() -> None:
    tensor_dict = dict_to_tensordict(
        {
            "sample_indices": [10, 11, 12],
            "prefix_hash": [b"a" * 32, b"b" * 32, b"a" * 32],
        },
        batch_size=3,
    )
    rollout_data = {key: list(value) for key, value in tensor_dict.items()}
    iterator = DataIterator(rollout_data, micro_batch_indices=[[2, 0], [1]])

    batch = iterator.get_next(["sample_indices", "prefix_hash"])

    assert [int(index) for index in batch["sample_indices"]] == [12, 10]
    groups = build_prefix_groups(batch["prefix_hash"], total_lengths=[5, 5], response_lengths=[2, 2])
    assert groups[0].response_positions == (0, 1)


def test_compact_prefix_shared_tokens_builds_forest_and_predictors() -> None:
    tokens = [
        torch.tensor([10, 11, 12, 20, 21]),
        torch.tensor([30, 31, 32, 33, 40, 41]),
        torch.tensor([10, 11, 12, 50, 51, 52, 53]),
    ]
    groups = build_prefix_groups(
        [b"a" * 32, b"b" * 32, b"a" * 32],
        total_lengths=[5, 6, 7],
        response_lengths=[2, 2, 4],
    )

    layout = compact_prefix_shared_tokens(tokens, groups)

    assert layout.physical_tokens.tolist() == [10, 11, 12, 20, 21, 50, 51, 52, 53, 30, 31, 32, 33, 40, 41]
    assert layout.group_ranges[0].prefix == (0, 3)
    assert layout.group_ranges[0].suffixes == ((3, 5), (5, 9))
    assert layout.group_ranges[1].prefix == (9, 13)
    assert layout.predictor_indices[0].tolist() == [2, 3]
    assert layout.predictor_indices[1].tolist() == [12, 13]
    assert layout.predictor_indices[2].tolist() == [2, 5, 6, 7]
    assert layout.canonical_response_positions == (0, 1)


def test_select_prefix_shared_multimodal_inputs_uses_one_payload_per_group() -> None:
    tokens = [torch.tensor([1, 2, 3]), torch.tensor([1, 2, 4]), torch.tensor([5, 6, 7])]
    groups = build_prefix_groups(
        [b"a" * 32, b"a" * 32, b"b" * 32],
        total_lengths=[3, 3, 3],
        response_lengths=[1, 1, 1],
    )
    layout = compact_prefix_shared_tokens(tokens, groups)
    payloads = [
        {"pixel_values": torch.tensor([[1.0]]), "image_input_mask": torch.tensor([[True, False, False]])},
        {"pixel_values": torch.tensor([[1.0]]), "image_input_mask": torch.tensor([[True, False, False]])},
        None,
    ]

    selected = select_prefix_shared_multimodal_inputs(payloads, layout)

    assert selected is not None
    assert selected[0] is not None
    assert selected[1] is None
    assert set(selected[0]) == {"pixel_values"}
    torch.testing.assert_close(selected[0]["pixel_values"], torch.tensor([[1.0]]))
