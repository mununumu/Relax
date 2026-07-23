# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Plot the run-level JSON emitted by Prefix Share training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean


def _reduction_ratio(tokens: dict[str, int]) -> float:
    return tokens["reduced"] / tokens["logical"] if tokens["logical"] else 0.0


def plot_prefix_share_stats(
    input_path: Path,
    output_dir: Path,
    *,
    image_format: str = "png",
    dpi: int = 160,
) -> list[Path]:
    """Generate the three standard Prefix Share efficiency plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    document = json.loads(input_path.read_text(encoding="utf-8"))
    records = sorted(document["steps"], key=lambda record: record["step"])
    steps = [record["step"] for record in records]
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    def save(figure, name: str) -> None:
        output_path = output_dir / f"{name}.{image_format}"
        figure.tight_layout()
        figure.savefig(output_path, dpi=dpi)
        plt.close(figure)
        outputs.append(output_path)

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(steps, [_reduction_ratio(record["tokens"]) for record in records], marker="o", markersize=3)
    axis.set(title="Prefix Share token reduction", xlabel="Optimizer step", ylabel="Token reduction ratio")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.grid(alpha=0.25)
    save(figure, "token_reduction_ratio")

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(steps, [len(record["microbatches"]) for record in records], marker="o", markersize=3)
    axis.set(title="Microbatches per optimizer step", xlabel="Optimizer step", ylabel="Microbatch count")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.25)
    save(figure, "microbatch_count")

    microbatch_ratios = [
        [_reduction_ratio(microbatch["tokens"]) for microbatch in record["microbatches"]] for record in records
    ]
    minimum = [min(ratios) for ratios in microbatch_ratios]
    mean = [fmean(ratios) for ratios in microbatch_ratios]
    maximum = [max(ratios) for ratios in microbatch_ratios]
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.fill_between(steps, minimum, maximum, alpha=0.2, label="min-max")
    axis.plot(steps, minimum, linestyle="--", linewidth=1, label="min")
    axis.plot(steps, mean, marker="o", markersize=3, label="mean")
    axis.plot(steps, maximum, linestyle="--", linewidth=1, label="max")
    axis.set(
        title="Microbatch token reduction within each optimizer step",
        xlabel="Optimizer step",
        ylabel="Token reduction ratio",
    )
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.grid(alpha=0.25)
    axis.legend()
    save(figure, "microbatch_reduction_min_mean_max")

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to prefix_share_stats.json")
    parser.add_argument("--output-dir", type=Path, help="Defaults to <input directory>/plots")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="png", dest="image_format")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()

    output_dir = args.output_dir or args.input.parent / "plots"
    for output in plot_prefix_share_stats(
        args.input,
        output_dir,
        image_format=args.image_format,
        dpi=args.dpi,
    ):
        print(output)


if __name__ == "__main__":
    main()
