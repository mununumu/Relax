# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from relax.backends.megatron.prefix_share import build_prefix_tree
from relax.backends.megatron.prefix_share.attention import PrefixTreeCoreAttention
from relax.backends.megatron.prefix_share.qwen3_vl import Qwen3VLPrefixAdapter, build_position_ids
from relax.backends.megatron.prefix_share.types import FlexAttentionMetadata, PrefixTreeMetadata
from relax.utils.training.prefix_tree import build_prefix_paths


def _metadata():
    samples = [
        SimpleNamespace(group_index=0, tokens=[1, 2, 3, 4]),
        SimpleNamespace(group_index=0, tokens=[1, 2, 5, 6]),
        SimpleNamespace(group_index=0, tokens=[1, 2, 5, 7]),
    ]
    plan = build_prefix_tree(
        [torch.tensor(sample.tokens) for sample in samples],
        [torch.tensor(path) for path in build_prefix_paths(samples)],
        total_lengths=[4, 4, 4],
        response_lengths=[2, 2, 2],
    )
    return PrefixTreeMetadata(plan=plan, attention=FlexAttentionMetadata(block_mask=None))


def test_position_ids_follow_tree_depth() -> None:
    metadata = _metadata()
    linear = torch.arange(8).view(1, 1, 8).expand(3, -1, -1).clone()

    positions = build_position_ids(linear, metadata.plan)

    assert positions[:, 0, :7].tolist() == [[0, 1, 2, 3, 2, 3, 3]] * 3
    assert torch.count_nonzero(positions[:, :, 7:]) == 0


def test_adapter_replaces_language_attention_only() -> None:
    module = pytest.importorskip("megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model")
    Qwen3VLModel = module.Qwen3VLModel

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.core_attention = nn.Identity()
            self.config = SimpleNamespace(softmax_scale=None)

    model = object.__new__(Qwen3VLModel)
    nn.Module.__init__(model)
    model.language_model = nn.Module()
    model.language_model.decoder = nn.Module()
    model.language_model.decoder.layers = nn.ModuleList(
        [nn.ModuleDict({"self_attention": Attention()}) for _ in range(2)]
    )
    model.vision_model = nn.Module()
    vision_attention = nn.Identity()
    model.vision_model.core_attention = vision_attention

    Qwen3VLPrefixAdapter.install(
        Namespace(train_prefix_share_attention_backend="flex"),
        model,
    )

    assert all(
        isinstance(layer["self_attention"].core_attention, PrefixTreeCoreAttention)
        for layer in model.language_model.decoder.layers
    )
    assert model.vision_model.core_attention is vision_attention
