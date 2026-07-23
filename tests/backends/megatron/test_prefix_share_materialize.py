# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import torch

from relax.backends.megatron.prefix_share import build_prefix_tree, select_multimodal_inputs
from relax.utils.training.prefix_tree import build_prefix_paths


def _samples():
    return [
        SimpleNamespace(group_index=0, tokens=[1, 2, 3, 4]),
        SimpleNamespace(group_index=0, tokens=[1, 2, 5, 6]),
        SimpleNamespace(group_index=0, tokens=[1, 2, 5, 7]),
    ]


def test_build_prefix_tree_preserves_nested_branches() -> None:
    samples = _samples()
    paths = build_prefix_paths(samples)
    plan = build_prefix_tree(
        [torch.tensor(sample.tokens) for sample in samples],
        [torch.tensor(path) for path in paths],
        total_lengths=[4, 4, 4],
        response_lengths=[2, 2, 2],
    )

    assert plan.tokens.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert plan.parents == (-1, 0, 1, 2, 1, 4, 4)
    assert plan.subtree_ends == (7, 7, 4, 4, 7, 6, 7)
    assert plan.multiplicities == (3, 3, 1, 1, 2, 1, 1)
    assert [indices.tolist() for indices in plan.response_logit_indices] == [[1, 2], [1, 4], [1, 4]]
    assert plan.components[0].shared_prefix_length == 2


def test_select_multimodal_inputs_uses_one_payload_per_tree() -> None:
    samples = _samples()
    plan = build_prefix_tree(
        [torch.tensor(sample.tokens) for sample in samples],
        [torch.tensor(path) for path in build_prefix_paths(samples)],
        total_lengths=[4, 4, 4],
        response_lengths=[2, 2, 2],
    )
    inputs = [
        {
            "pixel_values": torch.tensor([1.0]),
            "image_input_mask": torch.ones(4),
            "video_input_mask": torch.ones(4),
        },
        {"pixel_values": torch.tensor([1.0])},
        {"pixel_values": torch.tensor([1.0])},
    ]

    selected = select_multimodal_inputs(inputs, plan)

    assert len(selected) == 1
    assert set(selected[0]) == {"pixel_values"}


def test_build_prefix_tree_handles_long_trajectories_iteratively() -> None:
    tokens = list(range(4096))
    samples = [SimpleNamespace(group_index=0, tokens=tokens)]

    plan = build_prefix_tree(
        [torch.tensor(tokens)],
        [torch.tensor(build_prefix_paths(samples)[0])],
        total_lengths=[len(tokens)],
        response_lengths=[1],
    )

    assert plan.physical_token_count == len(tokens)
    assert plan.subtree_ends[0] == len(tokens)
