# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Opt-in two-GPU probe for the Prefix Share TP2 + SP core-attention seam."""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_tp2_sp_probe(rank: int, world_size: int, port: int, backend_name: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.attention import AttnMaskType, PackedSeqParams
    from megatron.core.transformer.transformer_config import TransformerConfig

    from relax.backends.megatron.prefix_share.attention import PrefixShareCoreAttention, get_prefix_attention_backend
    from relax.backends.megatron.prefix_share.materialize import build_prefix_groups, compact_prefix_shared_tokens
    from relax.backends.megatron.prefix_share.types import PrefixShareBatchMetadata

    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=world_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            create_gloo_process_groups=False,
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        model_parallel_cuda_manual_seed(1234)
        config = TransformerConfig(
            tensor_model_parallel_size=world_size,
            pipeline_model_parallel_size=1,
            sequence_parallel=True,
            context_parallel_size=1,
            num_layers=1,
            hidden_size=2560,
            num_attention_heads=32,
            num_query_groups=8,
            kv_channels=128,
            ffn_hidden_size=9728,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            add_bias_linear=False,
            qk_layernorm=True,
            normalization="RMSNorm",
            layernorm_epsilon=1e-6,
        )
        submodules = get_gpt_layer_with_transformer_engine_spec(qk_layernorm=True).submodules.self_attention.submodules
        self_attention = Qwen3VLSelfAttention(
            config,
            submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection(tp=tp_group, cp=cp_group),
        ).cuda()
        assert type(self_attention.q_layernorm).__name__ != "IdentityOp"
        assert type(self_attention.k_layernorm).__name__ != "IdentityOp"

        logical_tokens = [
            torch.tensor([1, 2, 3, 4, 5], device=rank),
            torch.tensor([1, 2, 3, 6, 7], device=rank),
            torch.tensor([8, 9, 10, 11], device=rank),
        ]
        groups = build_prefix_groups(
            [b"a" * 32, b"a" * 32, b"b" * 32],
            total_lengths=[5, 5, 4],
            response_lengths=[2, 2, 2],
        )
        layout = compact_prefix_shared_tokens(logical_tokens, groups)
        padded_token_count = 16
        backend = get_prefix_attention_backend(backend_name)
        attention_metadata = backend.build_metadata(
            layout,
            padded_token_count=padded_token_count,
            device=torch.device("cuda", rank),
            process_group=cp_group,
        )
        metadata = PrefixShareBatchMetadata(
            layout=layout,
            backend=backend_name,
            padded_token_count=padded_token_count,
            attention=attention_metadata,
        )
        packed_seq_params = PackedSeqParams(qkv_format="thd")
        packed_seq_params.prefix_share_metadata = metadata
        self_attention.core_attention = PrefixShareCoreAttention(
            backend,
            expected_local_heads=(16, 4),
            expected_head_dim=128,
        ).cuda()

        torch.manual_seed(1234)
        full_hidden = torch.randn(
            padded_token_count,
            1,
            2560,
            dtype=torch.bfloat16,
            device=rank,
        )
        local_hidden = full_hidden.chunk(world_size, dim=0)[rank].detach().clone()
        call_count = 0

        def layer(hidden_states: torch.Tensor) -> torch.Tensor:
            nonlocal call_count
            call_count += 1
            output, _ = self_attention(
                hidden_states,
                None,
                rotary_pos_emb=None,
                packed_seq_params=packed_seq_params,
            )
            assert output.shape == (padded_token_count // world_size, 1, 2560)
            return output

        direct_hidden = local_hidden.detach().clone().requires_grad_()
        direct_output = layer(direct_hidden)
        direct_output.float().square().mean().backward()
        direct_hidden_grad = direct_hidden.grad.detach().clone()
        direct_param_grads = {
            name: parameter.grad.detach().clone()
            for name, parameter in self_attention.named_parameters()
            if parameter.grad is not None
        }

        self_attention.zero_grad(set_to_none=True)
        call_count = 0
        checkpoint_hidden = local_hidden.detach().clone().requires_grad_()
        output = tensor_parallel.checkpoint(layer, False, checkpoint_hidden)
        output.float().square().mean().backward()
        assert call_count == 2
        assert checkpoint_hidden.grad is not None and torch.isfinite(checkpoint_hidden.grad).all()
        torch.testing.assert_close(output, direct_output, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(checkpoint_hidden.grad, direct_hidden_grad, atol=3e-2, rtol=3e-2)
        checkpoint_param_grads = {
            name: parameter.grad for name, parameter in self_attention.named_parameters() if parameter.grad is not None
        }
        assert checkpoint_param_grads.keys() == direct_param_grads.keys()
        for name, gradient in checkpoint_param_grads.items():
            torch.testing.assert_close(gradient, direct_param_grads[name], atol=3e-2, rtol=3e-2)

        descriptor_values = [
            metadata.padded_token_count,
            metadata.layout.real_token_count,
            len(metadata.layout.groups),
        ]
        for ranges in metadata.layout.group_ranges:
            descriptor_values.extend((*ranges.prefix, len(ranges.suffixes)))
            for suffix in ranges.suffixes:
                descriptor_values.extend(suffix)
        descriptor = torch.tensor(descriptor_values, device=rank, dtype=torch.int64)
        descriptors = [torch.empty_like(descriptor) for _ in range(world_size)]
        dist.all_gather(descriptors, descriptor)
        assert all(torch.equal(descriptors[0], item) for item in descriptors[1:])
    finally:
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("backend_name", ["flex", "magi"])
def test_prefix_share_tp2_sp_recompute_probe(backend_name: str) -> None:
    if os.environ.get("RUN_PREFIX_SHARE_DISTRIBUTED_TEST") != "1":
        pytest.skip("set RUN_PREFIX_SHARE_DISTRIBUTED_TEST=1 to run the two-GPU probe")
    if torch.cuda.device_count() < 2:
        pytest.skip("the Prefix Share TP2 + SP probe requires two CUDA devices")
    if backend_name == "magi":
        pytest.importorskip("magi_attention")

    mp.spawn(_run_tp2_sp_probe, args=(2, _free_port(), backend_name), nprocs=2, join=True)
