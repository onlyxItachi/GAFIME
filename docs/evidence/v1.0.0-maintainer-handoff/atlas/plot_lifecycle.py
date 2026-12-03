"""Render matched CUDA cold lifecycle observations from the compact table."""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from extract_lifecycle import DEVICES
from plot_svg import save_svg


ROOT = Path(__file__).resolve().parent
INK = "#152238"
PROFILES = (
    ("fp32", "FP32", "#2b64b4", "o"),
    ("mixed", "Mixed", "#11847b", "s"),
    ("fp64", "FP64", "#b4641b", "^"),
)
PANELS = (
    ("python_import", "Python import"),
    ("dynamic_library_load", "Dynamic library load"),
    ("runtime_context_initialization", "Runtime context initialization"),
    ("first_upload", "First upload"),
    ("first_execution", "First execution"),
    ("explicit_cleanup", "Explicit cleanup"),
)


def render(data, output):
    groups = defaultdict(list)
    with (data / "lifecycle-samples.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            groups[row["device"], row["profile"], row["phase"]].append(
                int(row["duration_ns"]) / 1_000_000
            )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#c6d2db",
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.fonttype": "path",
            "svg.hashsalt": "gafime-v1-performance-atlas-lifecycle",
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.0), facecolor="white")
    fig.subplots_adjust(
        left=0.08, right=0.976, bottom=0.15, top=0.79, wspace=0.35, hspace=0.58
    )
    fig.text(0.08, 0.945, "Cold CUDA lifecycle", fontsize=23, fontweight="bold")
    fig.text(
        0.08,
        0.893,
        "Frozen v1.0.0 · 30 fresh processes per device and precision · median and interquartile range",
        fontsize=11,
    )
    for ax, (phase, title) in zip(axes.flat, PANELS, strict=True):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.grid(axis="y", color="#dde5ed", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.spines[["top", "right"]].set_visible(False)
        for p, (profile, _, color, marker) in enumerate(PROFILES):
            for i, device in enumerate(DEVICES):
                values = groups[device, profile, phase]
                lo, _, hi = statistics.quantiles(values, n=4, method="inclusive")
                median = statistics.median(values)
                ax.errorbar(
                    i + (p - 1) * 0.18,
                    median,
                    yerr=[[median - lo], [hi - median]],
                    fmt=marker,
                    color=color,
                    capsize=2.5,
                    markersize=4.5,
                    linewidth=1.2,
                )
        ax.set_xticks(range(len(DEVICES)), ["T4", "L4", "A100", "Blackwell"])
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("ms")
    legend = [
        Line2D([0], [0], color=color, marker=marker, linestyle="none", label=label)
        for _, label, color, marker in PROFILES
    ]
    fig.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.982, 0.89),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.08,
        0.052,
        "One Pearson candidate on a 4 × 2 fixture. Phase axes are independent. "
        "These ABI probes leave public compilation and complete application setup outside the timer.",
        fontsize=9,
        color="#40566c",
    )
    save_svg(fig, output / "lifecycle-cuda.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    render(args.data, args.output)
