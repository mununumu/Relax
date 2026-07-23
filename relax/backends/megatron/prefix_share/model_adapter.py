# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from typing import Literal, Protocol

from torch import nn

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


class PrefixModelAdapter(Protocol):
    """Model-specific installation seam; GDN models can provide another
    adapter."""

    @staticmethod
    def supports(model: nn.Module) -> bool: ...

    @staticmethod
    def install(args: Namespace, model: nn.Module) -> None: ...


def _unsupported_reason(
    args: Namespace,
    model: nn.Module,
    cp_size: int,
    role: Literal["actor", "critic"] = "actor",
) -> str | None:
    loss_type = args.loss_type
    if loss_type == "sft":
        return "SFT does not have prefix-tree response semantics"
    if loss_type not in ("policy_loss", "value_loss"):
        return f"loss type {loss_type!r} is not supported"
    if getattr(model.config, "mtp_num_layers", None):
        return "MTP labels cannot represent multiple outgoing tree edges"
    if (cp_size > 1 or args.dynamic_context_parallel) and args.train_prefix_share_attention_backend != "magi":
        return "CP requires the MagiAttention backend"
    if args.qkv_format != "thd":
        return "Prefix Share requires THD layout"
    if args.use_opd and args.opd_log_prob_top_k > 0:
        return "TP-global top-k recovery is not implemented"
    if args.dynamic_context_parallel and (role == "critic" or loss_type == "value_loss"):
        return "dynamic-CP value recovery is not implemented"

    config = model.config
    if (
        getattr(config, "experimental_attention_variant", None) == "gated_delta_net"
        or getattr(config, "linear_attention_freq", None) is not None
    ):
        return "GDN requires a tree-state scan"
    if config.num_moe_experts:
        return "MoE router losses are not multiplicity-aware"
    if getattr(config, "attention_dropout", 0.0) != 0.0 or getattr(config, "hidden_dropout", 0.0) != 0.0:
        return "dropout changes shared-node execution semantics"
    return None


def select_prefix_model(
    args: Namespace,
    model: nn.Module,
    role: Literal["actor", "critic"] = "actor",
) -> tuple[type[PrefixModelAdapter] | None, str | None]:
    from .qwen3_vl import Qwen3VLPrefixAdapter

    adapters: tuple[type[PrefixModelAdapter], ...] = (Qwen3VLPrefixAdapter,)
    adapter = next((candidate for candidate in adapters if candidate.supports(model)), None)
    if adapter is None:
        return None, f"model {type(model).__name__} has no Prefix Share adapter"
    return adapter, _unsupported_reason(args, model, model.pg_collection.cp.size(), role)


def install_prefix_model(
    args: Namespace,
    model: nn.Module,
    role: Literal["actor", "critic"] = "actor",
) -> None:
    adapter, reason = select_prefix_model(args, model, role)
    if reason is not None:
        args.train_prefix_share = False
        logger.warning(f"Prefix Share disabled: {reason}; using dense execution.")
        return

    assert adapter is not None
    adapter.install(args, model)
