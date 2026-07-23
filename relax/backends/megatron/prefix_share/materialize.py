# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Build a physical prefix forest from logical rollout trajectories."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import torch

from .types import PrefixTreeComponent, PrefixTreePlan


def build_prefix_tree(
    tokens: Sequence[torch.Tensor],
    node_paths: Sequence[torch.Tensor],
    total_lengths: Sequence[int],
    response_lengths: Sequence[int],
) -> PrefixTreePlan:
    """Materialize unique nodes in preorder and map logical targets back to
    them."""
    node_tokens: dict[int, torch.Tensor] = {}
    parents: dict[int, int] = {}
    children: dict[int, list[int]] = defaultdict(list)
    multiplicities: Counter[int] = Counter()
    logical_paths: list[list[int]] = []
    canonical_samples: dict[int, int] = {}

    for sample_position, (sample_tokens, raw_path) in enumerate(zip(tokens, node_paths, strict=True)):
        path = [int(node) for node in raw_path]
        logical_paths.append(path)
        canonical_samples.setdefault(path[0], sample_position)
        for offset, node in enumerate(path):
            parent = path[offset - 1] if offset else -1
            node_tokens.setdefault(node, sample_tokens[offset])
            parents[node] = parent
            multiplicities[node] += 1
            if parent >= 0 and node not in children[parent]:
                children[parent].append(node)

    physical_nodes: list[int] = []
    physical_parents: list[int] = []
    subtree_ends: list[int] = []
    depths: list[int] = []
    components: list[PrefixTreeComponent] = []
    node_to_physical: dict[int, int] = {}

    for root in canonical_samples:
        start = len(physical_nodes)
        stack = [(root, 0, False)]
        while stack:
            node, depth, visited = stack.pop()
            if visited:
                subtree_ends[node_to_physical[node]] = len(physical_nodes)
                continue

            physical_index = len(physical_nodes)
            node_to_physical[node] = physical_index
            physical_nodes.append(node)
            physical_parents.append(node_to_physical.get(parents[node], -1))
            depths.append(depth)
            subtree_ends.append(0)
            stack.append((node, depth, True))
            stack.extend((child, depth + 1, False) for child in reversed(children[node]))

        shared_prefix_length = 1
        node = root
        while len(children[node]) == 1 and multiplicities[children[node][0]] == multiplicities[root]:
            node = children[node][0]
            shared_prefix_length += 1
        components.append(
            PrefixTreeComponent(
                span=(start, len(physical_nodes)),
                shared_prefix_length=shared_prefix_length,
                canonical_sample=canonical_samples[root],
            )
        )

    response_logit_indices: list[torch.Tensor] = []
    for path, total_length, response_length in zip(logical_paths, total_lengths, response_lengths, strict=True):
        prompt_length = int(total_length) - int(response_length)
        physical_path = torch.tensor(
            [node_to_physical[node] for node in path], dtype=torch.long, device=tokens[0].device
        )
        response_logit_indices.append(physical_path[prompt_length - 1 : -1])

    return PrefixTreePlan(
        tokens=torch.stack([node_tokens[node] for node in physical_nodes]),
        parents=tuple(physical_parents),
        subtree_ends=tuple(subtree_ends),
        depths=tuple(depths),
        multiplicities=tuple(multiplicities[node] for node in physical_nodes),
        response_logit_indices=tuple(response_logit_indices),
        components=tuple(components),
    )


def select_multimodal_inputs(
    multimodal_inputs: Sequence[dict[str, Any] | None] | None,
    plan: PrefixTreePlan,
) -> list[dict[str, Any] | None] | None:
    if multimodal_inputs is None:
        return None
    return [
        (
            {
                key: value
                for key, value in multimodal_inputs[component.canonical_sample].items()
                if key not in ("image_input_mask", "video_input_mask")
            }
            if multimodal_inputs[component.canonical_sample] is not None
            else None
        )
        for component in plan.components
    ]
