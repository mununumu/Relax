# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from typing import Protocol

from torch import nn


class PrefixModelAdapter(Protocol):
    """Model-specific installation seam; GDN models can provide another
    adapter."""

    @staticmethod
    def supports(model: nn.Module) -> bool: ...

    @staticmethod
    def install(args: Namespace, model: nn.Module) -> None: ...


def install_prefix_model(args: Namespace, model: nn.Module) -> None:
    from .qwen3_vl import Qwen3VLPrefixAdapter

    adapters: tuple[type[PrefixModelAdapter], ...] = (Qwen3VLPrefixAdapter,)
    next(adapter for adapter in adapters if adapter.supports(model)).install(args, model)
