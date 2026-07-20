# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch

from scripts.benchmarks.prefix_train_prevalidation.layouts import PrefixTreePlan


def test_prefix_tree_plan_rejects_invalid_lengths() -> None:
    with pytest.raises(ValueError, match="prompt_length"):
        PrefixTreePlan(prompt_length=0, response_lengths=(2,))
    with pytest.raises(ValueError, match="at least one"):
        PrefixTreePlan(prompt_length=3, response_lengths=())
    with pytest.raises(ValueError, match="positive"):
        PrefixTreePlan(prompt_length=3, response_lengths=(2, 0))


def test_prefix_tree_plan_counts_and_cumulative_lengths() -> None:
    plan = PrefixTreePlan(prompt_length=3, response_lengths=(2, 3))

    assert plan.dense_tokens == 11
    assert plan.shared_tokens == 8
    assert plan.response_tokens == 5
    assert plan.dense_cu_seqlens == (0, 5, 11)
    assert plan.suffix_cu_seqlens == (0, 2, 5)
    assert plan.suffix_kv_cu_seqlens == (0, 5, 11)
    assert plan.shared_suffix_ranges == ((3, 5), (5, 8))
    assert plan.dense_valid_edges == 36
    assert plan.shared_valid_edges == 30


def test_prefix_tree_plan_logical_positions_reuse_suffix_offsets() -> None:
    plan = PrefixTreePlan(prompt_length=3, response_lengths=(2, 2))

    dense = plan.logical_position_ids("dense")
    shared = plan.logical_position_ids("shared")

    assert dense.shape == (3, 1, 10)
    assert shared.shape == (3, 1, 7)
    assert dense[0, 0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    assert shared[0, 0].tolist() == [0, 1, 2, 3, 4, 3, 4]
    torch.testing.assert_close(dense[0], dense[1])
    torch.testing.assert_close(shared[0], shared[2])


def test_prefix_tree_plan_predictor_indices_match_response_loss() -> None:
    plan = PrefixTreePlan(prompt_length=3, response_lengths=(2, 3))

    assert plan.predictor_indices("dense").tolist() == [2, 3, 7, 8, 9]
    assert plan.predictor_indices("shared").tolist() == [2, 3, 2, 5, 6]


def test_prefix_tree_plan_branch_mapping_and_suffix_kv_gather() -> None:
    plan = PrefixTreePlan(prompt_length=3, response_lengths=(2, 3))

    assert plan.branch_token_indices("dense", 1).tolist() == [5, 6, 7, 8, 9, 10]
    assert plan.branch_token_indices("shared", 1).tolist() == [0, 1, 2, 5, 6, 7]
    assert plan.suffix_kv_indices().tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 5, 6, 7]


def test_prefix_tree_plan_mask_enforces_tree_causality() -> None:
    plan = PrefixTreePlan.uniform(prompt_length=3, response_length=2, group_size=2)

    allowed = ~plan.tree_attention_mask()[0, 0]
    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0, 1, 0],
            [1, 1, 1, 0, 0, 1, 1],
        ],
        dtype=torch.bool,
    )
    torch.testing.assert_close(allowed, expected)


def test_prefix_tree_plan_magi_ranges_encode_overlapping_slices() -> None:
    plan = PrefixTreePlan.uniform(prompt_length=3, response_length=2, group_size=2)

    q_ranges, k_ranges, attention_types = plan.magi_ranges()

    assert q_ranges.tolist() == [[0, 3], [3, 5], [3, 5], [5, 7], [5, 7]]
    assert k_ranges.tolist() == [[0, 3], [0, 3], [3, 5], [0, 3], [5, 7]]
    assert attention_types.tolist() == [1, 0, 1, 0, 1]


def test_prefix_tree_plan_dense_magi_ranges_encode_independent_causal_sequences() -> None:
    plan = PrefixTreePlan(prompt_length=3, response_lengths=(2, 3))

    q_ranges, k_ranges, attention_types = plan.dense_magi_ranges()

    assert q_ranges.tolist() == [[0, 5], [5, 11]]
    assert k_ranges.tolist() == [[0, 5], [5, 11]]
    assert attention_types.tolist() == [1, 1]


def test_prefix_tree_plan_detects_flex_block_aligned_boundaries() -> None:
    aligned = PrefixTreePlan.uniform(prompt_length=128, response_length=128, group_size=2)
    unaligned = PrefixTreePlan(prompt_length=128, response_lengths=(127, 128, 129))

    assert aligned.tree_boundaries_are_aligned(128)
    assert not unaligned.tree_boundaries_are_aligned(128)
    with pytest.raises(ValueError, match="block_size"):
        aligned.tree_boundaries_are_aligned(0)
