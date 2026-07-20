# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch
import torch.nn.functional as F

from relax.backends.megatron.prefix_share.attention import PrefixShareCoreAttention, get_prefix_attention_backend
from relax.backends.megatron.prefix_share.materialize import build_prefix_groups, compact_prefix_shared_tokens


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Prefix Share attention requires CUDA")


def test_prefix_share_core_preserves_te_empty_extra_state_key() -> None:
    core = PrefixShareCoreAttention(get_prefix_attention_backend("flex"))

    state = core.state_dict()

    assert list(state) == ["_extra_state"]
    assert state["_extra_state"].dtype == torch.uint8
    assert state["_extra_state"].numel() == 0
    assert core.sharded_state_dict(prefix="core.", metadata={"dp_cp_group": None}) == {}


def _layout():
    tokens = [
        torch.tensor([1, 2, 3, 4, 5], device="cuda"),
        torch.tensor([1, 2, 3, 6, 7], device="cuda"),
        torch.tensor([8, 9, 10, 11], device="cuda"),
    ]
    groups = build_prefix_groups(
        [b"a" * 32, b"a" * 32, b"b" * 32],
        total_lengths=[5, 5, 4],
        response_lengths=[2, 2, 2],
    )
    return compact_prefix_shared_tokens(tokens, groups)


def _dense_reference(query, key, value, layout, padded_token_count):
    allowed = torch.zeros((padded_token_count, padded_token_count), dtype=torch.bool, device=query.device)
    for ranges in layout.group_ranges:
        prefix_start, prefix_stop = ranges.prefix
        allowed[prefix_start:prefix_stop, prefix_start:prefix_stop] = torch.ones(
            (prefix_stop - prefix_start, prefix_stop - prefix_start), dtype=torch.bool, device=query.device
        ).tril()
        for suffix_start, suffix_stop in ranges.suffixes:
            allowed[suffix_start:suffix_stop, prefix_start:prefix_stop] = True
            allowed[suffix_start:suffix_stop, suffix_start:suffix_stop] = torch.ones(
                (suffix_stop - suffix_start, suffix_stop - suffix_start), dtype=torch.bool, device=query.device
            ).tril()
    if padded_token_count > layout.real_token_count:
        padding = padded_token_count - layout.real_token_count
        allowed[layout.real_token_count :, layout.real_token_count :] = torch.ones(
            (padding, padding), dtype=torch.bool, device=query.device
        ).tril()

    q = query.permute(1, 0, 2).unsqueeze(0)
    repeat_factor = query.size(1) // key.size(1)
    k = key.repeat_interleave(repeat_factor, dim=1).permute(1, 0, 2).unsqueeze(0)
    v = value.repeat_interleave(repeat_factor, dim=1).permute(1, 0, 2).unsqueeze(0)
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)
    return output.squeeze(0).permute(1, 0, 2)


@pytest.mark.parametrize("backend_name", ["flex", "magi"])
def test_prefix_attention_matches_dense_forest(backend_name: str) -> None:
    if backend_name == "magi":
        pytest.importorskip("magi_attention")
    torch.manual_seed(7)
    layout = _layout()
    padded_token_count = 128
    grouped_qkv = torch.randn(
        padded_token_count,
        4,
        6 * 128,
        dtype=torch.bfloat16,
        device="cuda",
        requires_grad=True,
    )
    grouped_query, key, value = torch.split(grouped_qkv, [4 * 128, 128, 128], dim=2)
    query = grouped_query.reshape(padded_token_count, 16, 128)
    reference_grouped_qkv = grouped_qkv.detach().clone().requires_grad_()
    reference_grouped_query, reference_key, reference_value = torch.split(
        reference_grouped_qkv, [4 * 128, 128, 128], dim=2
    )
    reference_query = reference_grouped_query.reshape(padded_token_count, 16, 128)
    assert key.stride() == value.stride() == (4 * 6 * 128, 6 * 128, 1)
    assert not key.is_contiguous() and not value.is_contiguous()
    backend = get_prefix_attention_backend(backend_name)
    metadata = backend.build_metadata(
        layout,
        padded_token_count=padded_token_count,
        device=query.device,
        process_group=None,
    )

    actual = backend.forward(query, key, value, metadata, softmax_scale=None)
    expected = _dense_reference(reference_query, reference_key, reference_value, layout, padded_token_count)

    torch.testing.assert_close(
        actual[: layout.real_token_count], expected[: layout.real_token_count], atol=3e-2, rtol=3e-2
    )

    actual[: layout.real_token_count].float().square().mean().backward()
    expected[: layout.real_token_count].float().square().mean().backward()
    torch.testing.assert_close(grouped_qkv.grad, reference_grouped_qkv.grad, atol=5e-2, rtol=5e-2)
