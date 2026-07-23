# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import pytest
from torch import nn

from relax.backends.megatron.prefix_share.model_adapter import (
    _unsupported_reason,
    install_prefix_model,
    select_prefix_model,
)


def _args(**overrides) -> Namespace:
    values = {
        "train_prefix_share": True,
        "train_prefix_share_attention_backend": "magi",
        "loss_type": "policy_loss",
        "qkv_format": "thd",
        "use_opd": False,
        "opd_log_prob_top_k": 0,
        "dynamic_context_parallel": False,
    }
    values.update(overrides)
    return Namespace(**values)


def _model(**config_overrides) -> nn.Module:
    model = nn.Module()
    config = {
        "linear_attention_freq": None,
        "experimental_attention_variant": None,
        "attention_dropout": 0.0,
        "hidden_dropout": 0.0,
        "mtp_num_layers": None,
        "num_moe_experts": None,
    }
    config.update(config_overrides)
    model.config = SimpleNamespace(**config)
    return model


@pytest.mark.parametrize(
    ("args", "model", "cp_size", "reason"),
    [
        (_args(loss_type="sft"), _model(), 2, "SFT"),
        (_args(), _model(mtp_num_layers=1), 2, "MTP"),
        (_args(train_prefix_share_attention_backend="flex"), _model(), 2, "MagiAttention"),
        (_args(qkv_format="bshd"), _model(), 1, "THD"),
        (_args(use_opd=True, opd_log_prob_top_k=16), _model(), 2, "top-k"),
        (_args(loss_type="value_loss", dynamic_context_parallel=True), _model(), 2, "dynamic-CP"),
        (_args(), _model(experimental_attention_variant="gated_delta_net"), 2, "GDN"),
        (_args(), _model(num_moe_experts=8), 2, "MoE"),
    ],
)
def test_prefix_share_capability_rejects_unsupported_execution(
    args: Namespace,
    model: nn.Module,
    cp_size: int,
    reason: str,
) -> None:
    assert reason in _unsupported_reason(args, model, cp_size)


def test_prefix_share_capability_accepts_phase_one_execution() -> None:
    assert _unsupported_reason(_args(), _model(), cp_size=2) is None


def test_prefix_share_capability_falls_back_for_dynamic_critic() -> None:
    reason = _unsupported_reason(
        _args(dynamic_context_parallel=True),
        _model(),
        cp_size=2,
        role="critic",
    )

    assert reason is not None
    assert "dynamic-CP" in reason


def test_prefix_share_unknown_model_falls_back_to_dense() -> None:
    args = _args()
    model = _model()
    model.pg_collection = SimpleNamespace(cp=SimpleNamespace(size=lambda: 2))

    install_prefix_model(args, model)
    assert args.train_prefix_share is False


def test_prefix_share_selects_qwen3_vl_adapter() -> None:
    module = pytest.importorskip("megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model")
    model = object.__new__(module.Qwen3VLModel)
    nn.Module.__init__(model)
    model.config = _model().config
    model.pg_collection = SimpleNamespace(cp=SimpleNamespace(size=lambda: 2))

    adapter, reason = select_prefix_model(_args(), model)

    assert adapter is not None
    assert reason is None
