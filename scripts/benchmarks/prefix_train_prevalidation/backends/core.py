# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

from collections import defaultdict
from functools import partial
from typing import Callable, Literal, TypeVar

import torch
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from torch import Tensor, nn
from transformer_engine.pytorch import DotProductAttention

from ..layouts import Layout, PrefixTreePlan


BackendName = Literal["d0", "d-ffa", "s-te-u", "s-te-2", "s-flex", "s-ffa"]
BACKEND_NAMES: tuple[BackendName, ...] = ("d0", "d-ffa", "s-te-u", "s-te-2", "s-flex", "s-ffa")
ResultT = TypeVar("ResultT")


def backend_layout(backend: BackendName) -> Layout:
    return "dense" if backend in ("d0", "d-ffa") else "shared"


class SharedAttentionState:
    """Model-scope lazy cache shared by every layer bound to one immutable
    plan."""

    FLEX_BLOCK_SIZE = 128

    def __init__(self, plan: PrefixTreePlan) -> None:
        self.plan = plan
        self._tree_masks: dict[torch.device, Tensor] = {}
        self._te2_metadata: dict[torch.device, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
        self._magi_ranges: dict[torch.device, tuple[Tensor, Tensor, Tensor]] = {}
        self._dense_magi_ranges: dict[torch.device, tuple[Tensor, Tensor, Tensor]] = {}
        self._flex_block_masks: dict[torch.device, object] = {}
        self.compiled_flex_attention = None

    def tree_mask(self, device: torch.device) -> Tensor:
        if device not in self._tree_masks:
            self._tree_masks[device] = self.plan.tree_attention_mask(device=device)
        return self._tree_masks[device]

    def te2_metadata(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if device not in self._te2_metadata:
            self._te2_metadata[device] = (
                torch.tensor([0, self.plan.prompt_length], device=device, dtype=torch.int32),
                torch.tensor(self.plan.suffix_cu_seqlens, device=device, dtype=torch.int32),
                torch.tensor(self.plan.suffix_kv_cu_seqlens, device=device, dtype=torch.int32),
                self.plan.suffix_kv_indices(device=device),
            )
        return self._te2_metadata[device]

    def magi_ranges(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        if device not in self._magi_ranges:
            self._magi_ranges[device] = self.plan.magi_ranges(device=device)
        return self._magi_ranges[device]

    def dense_magi_ranges(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        if device not in self._dense_magi_ranges:
            self._dense_magi_ranges[device] = self.plan.dense_magi_ranges(device=device)
        return self._dense_magi_ranges[device]

    def flex_block_mask(self, device: torch.device):
        if device in self._flex_block_masks:
            return self._flex_block_masks[device]
        from torch.nn.attention.flex_attention import create_block_mask

        branch_ids = self.plan.shared_branch_ids(device=device)
        prompt_length = self.plan.prompt_length

        def tree_mask(batch, head, query_index, key_index):
            del batch, head
            query_is_prefix = query_index < prompt_length
            key_is_prefix = key_index < prompt_length
            prefix_allowed = query_is_prefix & key_is_prefix & (key_index <= query_index)
            suffix_allowed = (~query_is_prefix) & (
                key_is_prefix | ((branch_ids[query_index] == branch_ids[key_index]) & (key_index <= query_index))
            )
            return prefix_allowed | suffix_allowed

        block_mask = create_block_mask(
            tree_mask,
            B=1,
            H=None,
            Q_LEN=self.plan.shared_tokens,
            KV_LEN=self.plan.shared_tokens,
            device=device,
            BLOCK_SIZE=self.FLEX_BLOCK_SIZE,
            _compile=True,
        )
        self._flex_block_masks[device] = block_mask
        return block_mask

    def flex_attention(self):
        if self.compiled_flex_attention is None:
            from torch.nn.attention.flex_attention import flex_attention

            self.compiled_flex_attention = torch.compile(flex_attention, dynamic=False)
        return self.compiled_flex_attention


class AttentionRecorder:
    """CUDA-event recorder for a separate instrumented model iteration."""

    def __init__(self) -> None:
        self.phase = "unclassified"
        self._events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def call(self, function: Callable[[], Tensor], query: Tensor) -> Tensor:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = function()
        end.record()
        label = "original_forward" if self.phase == "model_forward" else "recompute_forward"
        self._events[label].append((start, end))

        if output.requires_grad and query.requires_grad:
            backward_start = torch.cuda.Event(enable_timing=True)
            backward_end = torch.cuda.Event(enable_timing=True)

            def record_backward_start(gradient: Tensor) -> Tensor:
                backward_start.record()
                return gradient

            def record_backward_end(gradient: Tensor) -> Tensor:
                backward_end.record()
                self._events["attention_backward"].append((backward_start, backward_end))
                return gradient

            output.register_hook(record_backward_start)
            query.register_hook(record_backward_end)
        return output

    def region(self, label: str, function: Callable[[], ResultT]) -> ResultT:
        """Record a nested forward-only region without synchronizing the hot
        path."""

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = function()
        end.record()
        self._events[f"{self.phase}.{label}"].append((start, end))
        return output

    def summarize(self) -> dict[str, float]:
        torch.cuda.synchronize()
        return {
            label: sum(start.elapsed_time(end) for start, end in event_pairs)
            for label, event_pairs in self._events.items()
        }


class _RecordedCoreMixin:
    recorder: AttentionRecorder | None

    def _record(self, function: Callable[[], Tensor], query: Tensor) -> Tensor:
        if self.recorder is None:
            return function()
        return self.recorder.call(function, query)

    def _record_region(self, label: str, function: Callable[[], ResultT]) -> ResultT:
        if self.recorder is None:
            return function()
        return self.recorder.region(label, function)


class TEDenseCore(_RecordedCoreMixin, TEDotProductAttention):
    """Default MCore TE attention with optional instrumentation only."""

    def __init__(self, *args, recorder: AttentionRecorder | None = None, **kwargs) -> None:
        self.recorder = recorder
        super().__init__(*args, **kwargs)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        /,
        *,
        attn_mask_type: AttnMaskType,
        attention_bias: Tensor | None,
        packed_seq_params: PackedSeqParams | None,
    ) -> Tensor:
        def call_te() -> Tensor:
            return super(TEDenseCore, self).forward(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
            )

        return self._record(call_te, query)


class TEUnfusedSharedCore(_RecordedCoreMixin, TEDotProductAttention):
    """One-call TE arbitrary-mask baseline over the shared physical stream."""

    def __init__(
        self,
        *args,
        plan: PrefixTreePlan,
        state: SharedAttentionState,
        recorder: AttentionRecorder | None = None,
        **kwargs,
    ) -> None:
        self.plan = plan
        self.state = state
        self.recorder = recorder
        super().__init__(*args, **kwargs)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        /,
        *,
        attn_mask_type: AttnMaskType,
        attention_bias: Tensor | None,
        packed_seq_params: PackedSeqParams | None,
    ) -> Tensor:
        del attention_mask, attn_mask_type, packed_seq_params
        if attention_bias is not None:
            raise ValueError("S-TE-U does not support attention bias")
        tree_mask = self.state.tree_mask(query.device)

        def call_te() -> Tensor:
            output = super(TEUnfusedSharedCore, self).forward(
                query.unsqueeze(1),
                key.unsqueeze(1),
                value.unsqueeze(1),
                tree_mask,
                attn_mask_type=AttnMaskType.arbitrary,
                attention_bias=None,
                packed_seq_params=None,
            )
            return output.squeeze(1)

        return self._record(call_te, query)


class TETwoCallSharedCore(_RecordedCoreMixin, TEDotProductAttention):
    """Fused prefix call plus rectangular bottom-right-causal suffix call."""

    def __init__(
        self,
        *args,
        plan: PrefixTreePlan,
        state: SharedAttentionState,
        recorder: AttentionRecorder | None = None,
        **kwargs,
    ) -> None:
        self.plan = plan
        self.state = state
        self.recorder = recorder
        super().__init__(*args, **kwargs)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        /,
        *,
        attn_mask_type: AttnMaskType,
        attention_bias: Tensor | None,
        packed_seq_params: PackedSeqParams | None,
    ) -> Tensor:
        del attention_mask, attn_mask_type, packed_seq_params
        if attention_bias is not None:
            raise ValueError("S-TE-2 does not support attention bias")

        def call_te() -> Tensor:
            prefix = self.plan.prompt_length
            prefix_cu, suffix_cu, suffix_kv_cu, suffix_kv_index = self.state.te2_metadata(query.device)
            prefix_output = self._record_region(
                "prefix_te",
                lambda: DotProductAttention.forward(
                    self,
                    query[:prefix],
                    key[:prefix],
                    value[:prefix],
                    qkv_format="thd",
                    cu_seqlens_q=prefix_cu,
                    cu_seqlens_kv=prefix_cu,
                    max_seqlen_q=prefix,
                    max_seqlen_kv=prefix,
                    attn_mask_type="padding_causal",
                    num_splits=self.num_splits if self.num_splits is not None else 1,
                ),
            )

            def gather_suffix_kv() -> tuple[Tensor, Tensor]:
                suffix_key = key.index_select(0, suffix_kv_index)
                suffix_value = value.index_select(0, suffix_kv_index)
                return suffix_key, suffix_value

            suffix_kv = self._record_region("prefix_kv_gather", gather_suffix_kv)
            suffix_output = self._record_region(
                "suffix_te",
                lambda: DotProductAttention.forward(
                    self,
                    query[prefix:],
                    suffix_kv[0],
                    suffix_kv[1],
                    qkv_format="thd",
                    cu_seqlens_q=suffix_cu,
                    cu_seqlens_kv=suffix_kv_cu,
                    max_seqlen_q=max(self.plan.response_lengths),
                    max_seqlen_kv=prefix + max(self.plan.response_lengths),
                    attn_mask_type="padding_causal_bottom_right",
                    num_splits=self.num_splits if self.num_splits is not None else 1,
                ),
            )

            def assemble_output() -> Tensor:
                output = torch.cat((prefix_output, suffix_output), dim=0)
                return output.reshape(output.size(0), -1)

            return self._record_region("output_assembly", assemble_output)

        return self._record(call_te, query)


class FlexSharedCore(_RecordedCoreMixin, nn.Module):
    """PyTorch FlexAttention adapter for the tree mask."""

    def __init__(
        self,
        *,
        config,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        cp_comm_type: str | None,
        softmax_scale: float | None,
        pg_collection,
        plan: PrefixTreePlan,
        state: SharedAttentionState,
        recorder: AttentionRecorder | None = None,
    ) -> None:
        del layer_number, attn_mask_type, attention_type, cp_comm_type, pg_collection
        super().__init__()
        self.plan = plan
        self.state = state
        self.recorder = recorder
        self.softmax_scale = softmax_scale
        self.num_attention_heads = config.num_attention_heads
        self.num_query_groups = config.num_query_groups

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        /,
        *,
        attn_mask_type: AttnMaskType,
        attention_bias: Tensor | None,
        packed_seq_params: PackedSeqParams | None,
    ) -> Tensor:
        del attention_mask, attn_mask_type, packed_seq_params
        if attention_bias is not None:
            raise ValueError("S-Flex does not support attention bias")

        def call_flex() -> Tensor:
            output = self.state.flex_attention()(
                query.transpose(0, 1).unsqueeze(0),
                key.transpose(0, 1).unsqueeze(0),
                value.transpose(0, 1).unsqueeze(0),
                block_mask=self.state.flex_block_mask(query.device),
                scale=self.softmax_scale,
                enable_gqa=self.num_attention_heads != self.num_query_groups,
                # This is self-attention, even when the physical tree is short.
                # AUTO can misclassify it as decoding and has no valid H20 kernel
                # for the Qwen GQA/value stride combination.
                kernel_options={
                    "BACKEND": "TRITON",
                    "ROWS_GUARANTEED_SAFE": self.plan.tree_boundaries_are_aligned(
                        SharedAttentionState.FLEX_BLOCK_SIZE
                    ),
                },
            )
            output = output.squeeze(0).transpose(0, 1).contiguous()
            return output.reshape(output.size(0), -1)

        return self._record(call_flex, query)


class MagiCore(_RecordedCoreMixin, nn.Module):
    """Magi local FFA adapter for dense causal or shared-tree ranges."""

    def __init__(
        self,
        *,
        config,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        cp_comm_type: str | None,
        softmax_scale: float | None,
        pg_collection,
        plan: PrefixTreePlan,
        state: SharedAttentionState | None = None,
        layout: Layout,
        recorder: AttentionRecorder | None = None,
        deterministic: bool = False,
    ) -> None:
        del config, layer_number, attn_mask_type, attention_type, cp_comm_type, pg_collection
        super().__init__()
        self.plan = plan
        self.state = state if state is not None else SharedAttentionState(plan)
        self.layout = layout
        self.recorder = recorder
        self.softmax_scale = softmax_scale
        self.deterministic = deterministic

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        /,
        *,
        attn_mask_type: AttnMaskType,
        attention_bias: Tensor | None,
        packed_seq_params: PackedSeqParams | None,
    ) -> Tensor:
        del attention_mask, attn_mask_type, packed_seq_params
        if attention_bias is not None:
            raise ValueError("Magi FFA backends do not support attention bias")

        def call_magi() -> Tensor:
            from magi_attention.functional import flex_flash_attn_func

            ranges = (
                self.state.dense_magi_ranges(query.device)
                if self.layout == "dense"
                else self.state.magi_ranges(query.device)
            )
            q_ranges, k_ranges, attention_types = ranges
            contiguous_query = query.contiguous()
            contiguous_key = key.contiguous()
            contiguous_value = value.contiguous()
            output, _ = flex_flash_attn_func(
                contiguous_query,
                contiguous_key,
                contiguous_value,
                q_ranges,
                k_ranges,
                attention_types,
                softmax_scale=self.softmax_scale,
                deterministic=self.deterministic,
                disable_fwd_atomic_reduction=self.layout == "dense",
                # GQA still reduces four query heads into each K/V head.
                disable_bwd_dkv_atomic_reduction=False,
                auto_range_merge=False,
                pack_gqa=False,
                cat_gqa=False,
            )
            return output.reshape(output.size(0), -1)

        return self._record(call_magi, query)


def build_core_attention(
    backend: BackendName,
    plan: PrefixTreePlan,
    *,
    recorder: AttentionRecorder | None = None,
    deterministic: bool = False,
):
    """Return a builder compatible with
    SelfAttentionSubmodules.core_attention."""

    state = SharedAttentionState(plan)
    builders = {
        "d0": partial(TEDenseCore, recorder=recorder),
        "d-ffa": partial(MagiCore, plan=plan, state=state, layout="dense", recorder=recorder),
        "s-te-u": partial(TEUnfusedSharedCore, plan=plan, state=state, recorder=recorder),
        "s-te-2": partial(TETwoCallSharedCore, plan=plan, state=state, recorder=recorder),
        "s-flex": partial(FlexSharedCore, plan=plan, state=state, recorder=recorder),
        "s-ffa": partial(
            MagiCore,
            plan=plan,
            state=state,
            layout="shared",
            recorder=recorder,
            deterministic=deterministic,
        ),
    }
    try:
        return builders[backend]
    except KeyError as error:
        raise ValueError(f"unknown backend {backend!r}; expected one of {tuple(builders)}") from error
