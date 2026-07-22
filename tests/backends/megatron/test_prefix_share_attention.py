# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from relax.backends.megatron.prefix_share import build_prefix_tree
from relax.backends.megatron.prefix_share.attention import PrefixTreeCoreAttention, get_prefix_attention_backend
from relax.utils.training.prefix_tree import build_prefix_paths


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Prefix-tree attention requires CUDA")


def _plan():
    samples = [
        SimpleNamespace(group_index=0, tokens=[1, 2, 3, 4]),
        SimpleNamespace(group_index=0, tokens=[1, 2, 5, 6]),
        SimpleNamespace(group_index=0, tokens=[1, 2, 5, 7]),
    ]
    return build_prefix_tree(
        [torch.tensor(sample.tokens, device="cuda") for sample in samples],
        [torch.tensor(path) for path in build_prefix_paths(samples)],
        total_lengths=[4, 4, 4],
        response_lengths=[2, 2, 2],
    )


def _dense_reference(query, key, value, plan, padded_token_count):
    allowed = torch.zeros((padded_token_count, padded_token_count), dtype=torch.bool, device=query.device)
    for query_index in range(plan.physical_token_count):
        key_index = query_index
        while key_index >= 0:
            allowed[query_index, key_index] = True
            key_index = plan.parents[key_index]
    padding = padded_token_count - plan.physical_token_count
    if padding:
        allowed[plan.physical_token_count :, plan.physical_token_count :] = torch.ones(
            (padding, padding), dtype=torch.bool, device=query.device
        ).tril()

    q = query.permute(1, 0, 2).unsqueeze(0)
    repeat_factor = query.size(1) // key.size(1)
    k = key.repeat_interleave(repeat_factor, dim=1).permute(1, 0, 2).unsqueeze(0)
    v = value.repeat_interleave(repeat_factor, dim=1).permute(1, 0, 2).unsqueeze(0)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed).squeeze(0).permute(1, 0, 2)


def test_core_attention_preserves_empty_te_state() -> None:
    core = PrefixTreeCoreAttention(get_prefix_attention_backend("flex"))
    assert core.state_dict()["_extra_state"].numel() == 0
    assert core.sharded_state_dict() == {}


@pytest.mark.parametrize("backend_name", ["flex", "magi"])
def test_prefix_attention_matches_dense_tree(backend_name: str) -> None:
    if backend_name == "magi":
        pytest.importorskip("magi_attention")
    plan = _plan()
    padded_token_count = 128
    torch.manual_seed(7)
    qkv = torch.randn(padded_token_count, 4, 6 * 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    grouped_query, key, value = torch.split(qkv, [4 * 128, 128, 128], dim=2)
    query = grouped_query.reshape(padded_token_count, 16, 128)
    reference_qkv = qkv.detach().clone().requires_grad_()
    reference_query, reference_key, reference_value = torch.split(reference_qkv, [4 * 128, 128, 128], dim=2)
    reference_query = reference_query.reshape(padded_token_count, 16, 128)
    backend = get_prefix_attention_backend(backend_name)
    metadata = backend.build_metadata(
        plan, padded_token_count=padded_token_count, device=query.device, process_group=None
    )

    actual = backend.forward(query, key, value, metadata, None)
    expected = _dense_reference(reference_query, reference_key, reference_value, plan, padded_token_count)

    torch.testing.assert_close(
        actual[: plan.physical_token_count], expected[: plan.physical_token_count], atol=3e-2, rtol=3e-2
    )
    actual[: plan.physical_token_count].float().square().mean().backward()
    expected[: plan.physical_token_count].float().square().mean().backward()
    torch.testing.assert_close(qkv.grad, reference_qkv.grad, atol=5e-2, rtol=5e-2)
