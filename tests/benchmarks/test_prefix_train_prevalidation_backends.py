# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import torch
from megatron.core.transformer.enums import AttnMaskType

from scripts.benchmarks.prefix_train_prevalidation.backends.core import MagiCore, backend_layout, build_core_attention
from scripts.benchmarks.prefix_train_prevalidation.layouts import PrefixTreePlan


def test_magi_core_normalizes_interleaved_qkv_views(monkeypatch) -> None:
    plan = PrefixTreePlan.uniform(prompt_length=3, response_length=2, group_size=2)
    core = MagiCore(
        config=None,
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        cp_comm_type=None,
        softmax_scale=None,
        pg_collection=None,
        plan=plan,
        layout="shared",
    )
    captured: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def fake_flex_flash_attn(query, key, value, *args, **kwargs):
        del args, kwargs
        captured.append((query, key, value))
        return query, None

    monkeypatch.setattr("magi_attention.functional.flex_flash_attn_func", fake_flex_flash_attn)
    tokens = plan.shared_tokens
    query = torch.randn(tokens, 4, 8)
    key = torch.randn(tokens, 2, 8)
    interleaved = torch.randn(tokens, 12, 8)
    value = interleaved[:, ::6, :]
    assert value.shape == key.shape
    assert not value.is_contiguous()
    assert value.stride(-1) == 1

    output = core(
        query,
        key,
        value,
        None,
        attn_mask_type=AttnMaskType.causal,
        attention_bias=None,
        packed_seq_params=None,
    )

    assert output.shape == (tokens, 4 * 8)
    assert len(captured) == 1
    assert all(tensor.is_contiguous() for tensor in captured[0])


def test_dense_magi_core_uses_disjoint_causal_ranges_and_gqa_safe_atomics(monkeypatch) -> None:
    plan = PrefixTreePlan.uniform(prompt_length=3, response_length=2, group_size=2)
    core = MagiCore(
        config=None,
        layer_number=1,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        cp_comm_type=None,
        softmax_scale=None,
        pg_collection=None,
        plan=plan,
        layout="dense",
    )
    captured: dict[str, object] = {}

    def fake_flex_flash_attn(query, key, value, q_ranges, k_ranges, attention_types, **kwargs):
        del key, value
        captured.update(
            {
                "q_ranges": q_ranges,
                "k_ranges": k_ranges,
                "attention_types": attention_types,
                **kwargs,
            }
        )
        return query, None

    monkeypatch.setattr("magi_attention.functional.flex_flash_attn_func", fake_flex_flash_attn)
    query = torch.randn(plan.dense_tokens, 4, 8)
    key = torch.randn(plan.dense_tokens, 2, 8)
    value = torch.randn(plan.dense_tokens, 2, 8)

    output = core(
        query,
        key,
        value,
        None,
        attn_mask_type=AttnMaskType.causal,
        attention_bias=None,
        packed_seq_params=None,
    )

    assert output.shape == (plan.dense_tokens, 4 * 8)
    assert captured["q_ranges"].tolist() == [[0, 5], [5, 10]]
    assert captured["k_ranges"].tolist() == [[0, 5], [5, 10]]
    assert captured["attention_types"].tolist() == [1, 1]
    assert captured["disable_fwd_atomic_reduction"] is True
    assert captured["disable_bwd_dkv_atomic_reduction"] is False


def test_backend_layout_keeps_d_ffa_on_the_dense_physical_stream() -> None:
    assert backend_layout("d0") == "dense"
    assert backend_layout("d-ffa") == "dense"
    assert backend_layout("s-ffa") == "shared"


def test_core_builder_shares_one_plan_cache_across_layers() -> None:
    plan = PrefixTreePlan.uniform(prompt_length=3, response_length=2, group_size=2)
    builder = build_core_attention("s-ffa", plan)
    options = {
        "config": None,
        "attn_mask_type": AttnMaskType.causal,
        "attention_type": "self",
        "cp_comm_type": None,
        "softmax_scale": None,
        "pg_collection": None,
    }

    first = builder(layer_number=1, **options)
    second = builder(layer_number=2, **options)

    assert first.state is second.state
