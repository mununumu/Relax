# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.utils.arguments import _validate_train_prefix_share_args


def _args(**overrides) -> Namespace:
    values = {
        "train_prefix_share": True,
        "train_prefix_share_attention_backend": "flex",
        "colocate": True,
        "fully_async": False,
        "hybrid": False,
        "partial_rollout": False,
        "megatron_to_hf_mode": "bridge",
        "qkv_format": "thd",
        "use_dynamic_batch_size": True,
        "dynamic_context_parallel": False,
        "allgather_cp": False,
        "enable_mtp_training": False,
        "use_opd": False,
        "use_rollout_routing_replay": False,
        "multimodal_keys": {"image": "image"},
    }
    values.update(overrides)
    return Namespace(**values)


def test_validate_train_prefix_share_accepts_target_scope() -> None:
    _validate_train_prefix_share_args(_args(), is_sft=False)


def test_validate_train_prefix_share_rejects_unqualified_modes() -> None:
    with pytest.raises(ValueError, match="fully-async.*MTP"):
        _validate_train_prefix_share_args(_args(fully_async=True, enable_mtp_training=True), is_sft=False)


def test_validate_train_prefix_share_rejects_non_image_multimodal_inputs() -> None:
    with pytest.raises(ValueError, match="image-only"):
        _validate_train_prefix_share_args(_args(multimodal_keys={"video": "video"}), is_sft=False)
