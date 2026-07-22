# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Sequence

from relax.utils.types import Sample


def build_prefix_paths(samples: Sequence[Sample]) -> list[list[int]]:
    """Encode per-group token tries without changing sample order or
    batching."""
    nodes: dict[tuple[int | None, int, int], int] = {}
    paths: list[list[int]] = []
    for sample in samples:
        parent = -1
        path: list[int] = []
        for token in sample.tokens:
            key = (sample.group_index, parent, token)
            parent = nodes.setdefault(key, len(nodes))
            path.append(parent)
        paths.append(path)
    return paths
