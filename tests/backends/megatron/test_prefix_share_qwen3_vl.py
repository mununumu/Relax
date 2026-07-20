# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import torch
from torch import nn

from relax.backends.megatron.prefix_share.attention import PrefixShareCoreAttention
from relax.backends.megatron.prefix_share.materialize import build_prefix_groups, compact_prefix_shared_tokens
from relax.backends.megatron.prefix_share.qwen3_vl import (
    build_prefix_shared_position_ids,
    install_qwen3_vl_prefix_share,
)
from relax.backends.megatron.prefix_share.types import FlexAttentionMetadata, PrefixShareBatchMetadata


def test_build_prefix_shared_position_ids_restarts_groups_and_branches() -> None:
    tokens = [
        torch.tensor([1, 2, 3, 4, 5]),
        torch.tensor([1, 2, 3, 6, 7]),
        torch.tensor([8, 9, 10, 11]),
    ]
    groups = build_prefix_groups(
        [b"a" * 32, b"a" * 32, b"b" * 32],
        total_lengths=[5, 5, 4],
        response_lengths=[2, 2, 2],
    )
    layout = compact_prefix_shared_tokens(tokens, groups)
    metadata = PrefixShareBatchMetadata(
        layout=layout,
        backend="flex",
        padded_token_count=16,
        attention=FlexAttentionMetadata(block_mask=SimpleNamespace()),
    )
    # Simulate Bridge positions: group B and the second A suffix continue linearly.
    linear_positions = torch.arange(16).view(1, 1, 16).expand(3, -1, -1).clone()

    actual = build_prefix_shared_position_ids(linear_positions, metadata)

    assert actual[:, 0, 0:3].tolist() == [[0, 1, 2]] * 3
    assert actual[:, 0, 3:5].tolist() == [[3, 4]] * 3
    assert actual[:, 0, 5:7].tolist() == [[3, 4]] * 3
    assert actual[:, 0, 7:9].tolist() == [[0, 1]] * 3
    assert actual[:, 0, 9:11].tolist() == [[2, 3]] * 3
    assert torch.count_nonzero(actual[:, :, 11:]) == 0


def test_build_prefix_shared_position_ids_preserves_prefix_mrope_offsets() -> None:
    tokens = [torch.tensor([1, 2, 3, 4])]
    groups = build_prefix_groups([b"a" * 32], total_lengths=[4], response_lengths=[1])
    layout = compact_prefix_shared_tokens(tokens, groups)
    metadata = PrefixShareBatchMetadata(
        layout=layout,
        backend="flex",
        padded_token_count=4,
        attention=FlexAttentionMetadata(block_mask=SimpleNamespace()),
    )
    positions = torch.tensor(
        [
            [[5, 6, 7, 8]],
            [[5, 6, 9, 10]],
            [[5, 6, 11, 12]],
        ]
    )

    actual = build_prefix_shared_position_ids(positions, metadata)

    assert actual[:, 0, :3].tolist() == [[0, 1, 2], [0, 1, 4], [0, 1, 6]]
    assert actual[:, 0, 3].tolist() == [7, 7, 7]


def test_physical_mrope_matches_independent_qwen3_vl_branches() -> None:
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import get_rope_index

    vision_start = 151652
    image_token = 151655
    prefix = [10, vision_start, image_token, image_token, image_token, image_token, 11]
    logical_tokens = [
        torch.tensor([*prefix, 20, 21]),
        torch.tensor([*prefix, 30, 31]),
    ]
    groups = build_prefix_groups(
        [b"a" * 32, b"a" * 32],
        total_lengths=[9, 9],
        response_lengths=[2, 2],
    )
    layout = compact_prefix_shared_tokens(logical_tokens, groups)
    metadata = PrefixShareBatchMetadata(
        layout=layout,
        backend="flex",
        padded_token_count=layout.real_token_count,
        attention=FlexAttentionMetadata(block_mask=SimpleNamespace()),
    )
    image_grid_thw = torch.tensor([[1, 4, 4]])

    physical_positions, _ = get_rope_index(
        2,
        image_token,
        151656,
        vision_start,
        layout.physical_tokens.unsqueeze(0),
        image_grid_thw=image_grid_thw,
    )
    physical_positions = build_prefix_shared_position_ids(physical_positions, metadata)

    for response_position, suffix_range in enumerate(layout.group_ranges[0].suffixes):
        logical_positions, _ = get_rope_index(
            2,
            image_token,
            151656,
            vision_start,
            logical_tokens[response_position].unsqueeze(0),
            image_grid_thw=image_grid_thw,
        )
        prefix_start, prefix_stop = layout.group_ranges[0].prefix
        suffix_start, suffix_stop = suffix_range
        torch.testing.assert_close(physical_positions[:, :, prefix_start:prefix_stop], logical_positions[:, :, :7])
        torch.testing.assert_close(physical_positions[:, :, suffix_start:suffix_stop], logical_positions[:, :, 7:])


def test_installer_replaces_only_qwen_language_core_attention() -> None:
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel

    class TEDotProductAttention(nn.Module):
        pass

    class QualifiedSelfAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.core_attention = TEDotProductAttention()
            self.config = SimpleNamespace(
                attention_dropout=0.0,
                softmax_type="vanilla",
                num_attention_heads=32,
                num_query_groups=8,
                kv_channels=128,
                sequence_parallel=True,
                softmax_scale=None,
            )
            self.checkpoint_core_attention = False

    class LanguageModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = nn.Module()
            self.decoder.layers = nn.ModuleList(
                [nn.ModuleDict({"self_attention": QualifiedSelfAttention()}) for _ in range(36)]
            )

    model = object.__new__(Qwen3VLModel)
    nn.Module.__init__(model)
    model.use_dist_train = False
    model.image_token_id = 151655
    model.video_token_id = 151656
    model.vision_start_token_id = 151652
    model.language_model = LanguageModel()
    vision_core = nn.Identity()
    model.vision_model = nn.Module()
    model.vision_model.core_attention = vision_core
    args = Namespace(
        train_prefix_share=True,
        train_prefix_share_attention_backend="flex",
        num_layers=36,
    )

    install_qwen3_vl_prefix_share(args, model)

    assert all(
        isinstance(layer["self_attention"].core_attention, PrefixShareCoreAttention)
        for layer in model.language_model.decoder.layers
    )
    assert model.vision_model.core_attention is vision_core
