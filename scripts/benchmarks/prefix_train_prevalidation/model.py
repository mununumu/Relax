# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from megatron.bridge import AutoBridge
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnBackend
from torch import Tensor, nn
from transformers import AutoConfig

from .backends import AttentionRecorder, BackendName, backend_layout, build_core_attention
from .layouts import Layout, PrefixTreePlan


@dataclass(frozen=True)
class ModelBuildMetadata:
    model_path: str
    loaded_checkpoint: bool
    layers: int
    parameters: int
    trainable_parameters: int
    state_keys: int


def packed_seq_params(plan: PrefixTreePlan, layout: Layout, device: torch.device) -> PackedSeqParams:
    if layout == "dense":
        cumulative = plan.dense_cu_seqlens
        maximum = plan.prompt_length + max(plan.response_lengths)
    else:
        cumulative = (0, plan.shared_tokens)
        maximum = plan.shared_tokens
    cu_seqlens = torch.tensor(cumulative, device=device, dtype=torch.int32)
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=maximum,
        max_seqlen_kv=maximum,
    )


def _bridge_and_provider(model_path: Path, load_checkpoint: bool):
    if load_checkpoint:
        bridge = AutoBridge.from_hf_pretrained(
            model_path,
            dtype=torch.bfloat16,
            local_files_only=True,
        )
    else:
        hf_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        bridge = AutoBridge.from_hf_config(hf_config)
    provider = bridge.to_megatron_provider(load_weights=False)
    return bridge, provider


def _configure_provider(
    provider,
    backend: BackendName,
    plan: PrefixTreePlan,
    layout: Layout,
    layers: int,
    load_checkpoint: bool,
    full_recompute: bool,
    force_te_auto: bool,
    pg_collection,
) -> None:
    provider.tensor_model_parallel_size = 1
    provider.pipeline_model_parallel_size = 1
    provider.context_parallel_size = 1
    provider.expert_model_parallel_size = 1
    provider.expert_tensor_parallel_size = 1
    provider.sequence_parallel = False
    provider.num_layers = layers
    provider.bf16 = True
    provider.fp16 = False
    provider.params_dtype = torch.bfloat16
    provider.perform_initialization = not load_checkpoint
    provider.attention_dropout = 0.0
    provider.hidden_dropout = 0.0
    provider.attention_softmax_in_fp32 = True
    provider.apply_rope_fusion = False
    provider.calculate_per_token_loss = True
    provider.gradient_accumulation_fusion = False
    provider.cross_entropy_loss_fusion = False
    provider.cuda_graph_impl = "none"
    provider.cuda_graph_scope = []
    provider.add_encoder = False
    provider.add_decoder = True
    provider.seq_length = plan.token_count(layout)
    provider.language_max_sequence_length = plan.token_count(layout)
    provider.recompute_granularity = "full" if full_recompute else None
    provider.recompute_method = "uniform" if full_recompute else None
    provider.recompute_num_layers = 1 if full_recompute else None
    provider.attention_backend = AttnBackend.auto if backend == "s-te-u" or force_te_auto else AttnBackend.flash
    provider._pg_collection = pg_collection
    provider.finalize()


def _layer_spec(provider, backend: BackendName, plan: PrefixTreePlan, recorder: AttentionRecorder | None):
    spec = copy.deepcopy(
        get_gpt_layer_with_transformer_engine_spec(
            num_experts=None,
            moe_grouped_gemm=False,
            qk_layernorm=provider.qk_layernorm,
            fp8=False,
        )
    )
    spec.submodules.self_attention.module = Qwen3VLSelfAttention
    spec.submodules.self_attention.submodules.core_attention = build_core_attention(
        backend,
        plan,
        recorder=recorder,
    )
    return spec


def build_qwen3_vl_model(
    *,
    model_path: Path,
    backend: BackendName,
    plan: PrefixTreePlan,
    layers: int,
    load_checkpoint: bool,
    full_recompute: bool,
    pg_collection,
    recorder: AttentionRecorder | None = None,
    force_te_auto: bool = False,
) -> tuple[Qwen3VLModel, ModelBuildMetadata]:
    """Build the decoder-only Qwen3-VL wrapper while preserving Bridge weight
    names."""

    layout = backend_layout(backend)
    bridge, provider = _bridge_and_provider(model_path, load_checkpoint)
    _configure_provider(
        provider,
        backend,
        plan,
        layout,
        layers,
        load_checkpoint,
        full_recompute,
        force_te_auto,
        pg_collection,
    )
    spec = _layer_spec(provider, backend, plan, recorder)
    vision_config = copy.deepcopy(provider.vision_config)
    vision_config.deepstack_visual_indexes = []
    model = Qwen3VLModel(
        language_transformer_config=provider,
        language_transformer_layer_spec=spec,
        vision_transformer_config=vision_config,
        parallel_output=True,
        pre_process=True,
        post_process=True,
        pg_collection=pg_collection,
        add_encoder=False,
        add_decoder=True,
    ).cuda()
    if load_checkpoint:
        bridge.load_hf_weights([model])
    model.train()
    state = model.state_dict()
    metadata = ModelBuildMetadata(
        model_path=str(model_path),
        loaded_checkpoint=load_checkpoint,
        layers=layers,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        trainable_parameters=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        state_keys=len(state),
    )
    return model, metadata


class Qwen3VLTrainUnit(nn.Module):
    """Common response-only head/loss wrapper around the Qwen3-VL language
    decoder."""

    def __init__(
        self,
        model: Qwen3VLModel,
        plan: PrefixTreePlan,
        layout: Layout,
        seed: int,
    ) -> None:
        super().__init__()
        if model.language_model is None:
            raise ValueError("Qwen3VLModel was constructed without a language decoder")
        self.model = model
        self.plan = plan
        self.layout = layout
        self._last_transformer_forward: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        self._last_transformer_backward_start: torch.cuda.Event | None = None
        self._build_batch(seed)

    @property
    def language_model(self):
        return self.model.language_model

    def _build_batch(self, seed: int) -> None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        vocab_size = int(self.language_model.vocab_size)
        shared_ids = torch.randint(
            low=0,
            high=min(vocab_size, 100_000),
            size=(self.plan.shared_tokens,),
            generator=generator,
            dtype=torch.long,
        )
        targets = torch.cat([shared_ids[start:end] for start, end in self.plan.shared_suffix_ranges])
        if self.layout == "dense":
            dense_index = torch.cat(
                [self.plan.branch_token_indices("shared", branch) for branch in range(self.plan.group_size)]
            )
            input_ids = shared_ids.index_select(0, dense_index)
        else:
            input_ids = shared_ids
        self.register_buffer("input_ids", input_ids.view(1, -1).cuda(), persistent=False)
        self.register_buffer(
            "position_ids",
            self.plan.logical_position_ids(self.layout, device="cuda"),
            persistent=False,
        )
        self.register_buffer(
            "predictor_index",
            self.plan.predictor_indices(self.layout, device="cuda"),
            persistent=False,
        )
        self.register_buffer("targets", targets.view(1, -1).cuda(), persistent=False)
        self.packed_seq_params = packed_seq_params(self.plan, self.layout, torch.device("cuda"))

    def response_outputs(self, *, record_nested_timing: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Return scalar loss, response logits, and target-token log
        probabilities."""

        language_model = self.language_model
        transformer_start = torch.cuda.Event(enable_timing=True) if record_nested_timing else None
        transformer_end = torch.cuda.Event(enable_timing=True) if record_nested_timing else None
        if transformer_start is not None:
            transformer_start.record()
        preprocessed = language_model._preprocess(
            input_ids=self.input_ids,
            position_ids=self.position_ids,
            packed_seq_params=self.packed_seq_params,
        )
        decoder_input, rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, sequence_len_offset = preprocessed[:5]
        hidden_states = language_model.decoder(
            hidden_states=decoder_input,
            attention_mask=None,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            packed_seq_params=self.packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
        )
        if transformer_end is not None:
            transformer_end.record()
            self._last_transformer_forward = (transformer_start, transformer_end)
            backward_start = torch.cuda.Event(enable_timing=True)

            def mark_transformer_backward_start(gradient: Tensor) -> Tensor:
                backward_start.record()
                return gradient

            hidden_states.register_hook(mark_transformer_backward_start)
            self._last_transformer_backward_start = backward_start
        predictor_hidden = hidden_states.index_select(0, self.predictor_index)
        output_weight = None
        if language_model.share_embeddings_and_output_weights:
            output_weight = language_model.shared_embedding_or_output_weight()
        logits, _ = language_model.output_layer(
            predictor_hidden,
            weight=output_weight,
            runtime_gather_output=False,
        )
        losses = language_model.compute_language_model_loss(self.targets, logits)
        return losses.float().mean(), logits, -losses.float()

    def forward(self, *, record_nested_timing: bool = False) -> Tensor:
        loss, _, _ = self.response_outputs(record_nested_timing=record_nested_timing)
        return loss

    def transformer_forward_ms(self) -> float:
        if self._last_transformer_forward is None:
            raise RuntimeError("nested timing was not recorded")
        start, end = self._last_transformer_forward
        return start.elapsed_time(end)

    def transformer_backward_ms(self, backward_end: torch.cuda.Event) -> float:
        if self._last_transformer_backward_start is None:
            raise RuntimeError("nested timing was not recorded")
        return self._last_transformer_backward_start.elapsed_time(backward_end)


def attach_attention_recorder(model: nn.Module, recorder: AttentionRecorder | None) -> int:
    attached = 0
    for module in model.modules():
        if hasattr(module, "recorder"):
            module.recorder = recorder
            attached += 1
    return attached


def gradient_evidence(model: nn.Module) -> dict[str, Any]:
    squared_norm = torch.zeros((), device="cuda", dtype=torch.float32)
    selected: dict[str, dict[str, Any]] = {}
    preferred = (
        "language_model.embedding.word_embeddings.weight",
        "language_model.decoder.layers.0.self_attention.linear_qkv.weight",
        "language_model.decoder.layers.0.mlp.linear_fc1.weight",
        "language_model.decoder.final_layernorm.weight",
    )
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach().float()
        squared_norm.add_(gradient.square().sum())
        if name in preferred:
            sample = gradient.flatten()[:256].cpu()
            selected[name] = {
                "max_abs": sample.abs().max().item(),
                "mean": sample.mean().item(),
                "sha256": hashlib.sha256(sample.numpy().tobytes()).hexdigest(),
            }
    return {"global_l2_norm": squared_norm.sqrt().item(), "selected": selected}
