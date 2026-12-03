"""Plot GAFIME v1.0.0 profiling and native qualification observations."""

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

from plot_svg import save_svg


GPUS = {
    "l4": ("L4", "#11847b"),
    "a100": ("A100", "#2b64b4"),
    "blackwell": ("RTX PRO 6000 Blackwell", "#b4641b"),
}
SM_TARGETS = {
    "sm_75": ("T4 · sm_75", "#778391"),
    "sm_89": ("L4 · sm_89", "#11847b"),
    "sm_80": ("A100 · sm_80", "#2b64b4"),
    "sm_120": ("Blackwell · sm_120", "#b4641b"),
}
PRECISION = {
    "fp32": ("FP32", "#2b64b4"),
    "mixed": ("Mixed", "#11847b"),
    "fp64": ("FP64", "#b4641b"),
}
KERNELS = {
    "continuous_kernel": "Continuous\n262,144 × 32",
    "mutual_info_kernel": "MI · 64 bins\n65,536 × 32",
    "spearman_kernel": "Cached Spearman\n4,096 × 32",
}
FAMILIES = {
    "continuous": "Continuous",
    "time_series": "Time series",
    "decision_path": "Decision path",
}
NAVY = "#152238"
MUTED = "#526681"
GRID = "#dfe7ef"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": NAVY,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "path",
            "svg.hashsalt": "gafime-v1-performance-atlas",
        }
    )


def chart(rows, columns, height, title, subtitle):
    fig, axes = plt.subplots(rows, columns, figsize=(10.4, height), squeeze=False)
    fig.text(0.07, 0.967, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.07, 0.967 - 0.30 / height, subtitle, fontsize=9, color=MUTED, va="top")
    return fig, axes


def save(fig, output, name, footnote):
    fig.text(
        0.07, 0.028, footnote, fontsize=8, color=MUTED, va="bottom", linespacing=1.5
    )
    save_svg(fig, output / name)
    plt.close(fig)


def legend(fig, labels, position, *, line=False):
    guides = [
        Line2D(
            [0],
            [0],
            color=color,
            marker="o" if line else "s",
            linestyle="-" if line else "",
            lw=1.4,
            markersize=6,
            label=label,
        )
        for label, color in labels
    ]
    fig.legend(
        guides,
        [guide.get_label() for guide in guides],
        ncol=len(guides),
        loc="center left",
        bbox_to_anchor=position,
        fontsize=9,
        handlelength=1.4,
    )


def axis_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(length=0, pad=5)


def read_table(data, stem):
    with (data / f"profile-{stem}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def ncu_figure(data, output):
    records = [row for row in read_table(data, "ncu") if row["precision"] == "mixed"]
    fig, axes = chart(
        2,
        2,
        6.3,
        "CUDA kernel counters",
        "GAFIME v1.0.0 · Nsight Compute captures · mixed precision",
    )
    fields = (
        ("duration_seconds", "Kernel time (ms)", 1000, None, (0.5, 1, 2, 5, 10, 20)),
        ("l2_hit_rate_pct", "L2 hit rate (%)", 1, (70, 105), None),
        ("sm_throughput_pct", "SM throughput (% of peak sustained)", 1, (0, 85), None),
        (
            "dram_pct_of_peak",
            "DRAM throughput (% of peak sustained)",
            1,
            (0, 1.9),
            None,
        ),
    )
    for ax, (field, label, scale, limits, ticks) in zip(axes.flat, fields, strict=True):
        for work, kernel in enumerate(KERNELS):
            for gpu_index, (gpu, (_, color)) in enumerate(GPUS.items()):
                values = [
                    float(row[field]) * scale
                    for row in records
                    if row["kernel"] == kernel and row["gpu"] == gpu and row[field]
                ]
                center = work + (gpu_index - 1) * 0.20
                jitter = [
                    (rep - (len(values) - 1) / 2) * 0.028 for rep in range(len(values))
                ]
                ax.scatter(
                    [center + shift for shift in jitter],
                    values,
                    color=color,
                    alpha=0.48,
                    s=15,
                    zorder=3,
                    linewidths=0,
                )
                ax.hlines(
                    statistics.median(values),
                    center - 0.079,
                    center + 0.079,
                    color=color,
                    linewidth=2.2,
                    zorder=4,
                )
        ax.set_title(label, loc="left", pad=9)
        ax.set_xlim(-0.52, 2.52)
        ax.set_xticks(range(len(KERNELS)), KERNELS.values())
        axis_grid(ax)
        if limits:
            ax.set_ylim(*limits)
        if ticks:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda tick, _: f"{tick:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
    legend(fig, GPUS.values(), (0.056, 0.86))
    fig.subplots_adjust(
        left=0.09, right=0.97, top=0.78, bottom=0.17, hspace=0.57, wspace=0.25
    )
    save(
        fig,
        output,
        "profile-ncu.svg",
        "Dots show five matching grid launches per GPU and kernel; lines show medians. "
        "These timings include profiler instrumentation.\n"
        "The profiler reports a few L2 samples above 100%; values are shown as recorded. No T4 capture was available.",
    )


def nsys_figure(data, output):
    records = read_table(data, "nsys")
    fig, axes = chart(
        1,
        3,
        4.35,
        "Where captured CUDA activity spent time",
        "GAFIME v1.0.0 · Nsight Systems · continuous 262,144 × 32 workload",
    )
    activity = {
        "kernel": ("Kernels", "#2b64b4"),
        "copy": ("Memory copies", "#dc9b57"),
        "memset": ("Memory sets", "#176956"),
    }
    for ax, (gpu, (label, _)) in zip(axes.flat, GPUS.items(), strict=True):
        for idx, (precision, (name, _)) in enumerate(PRECISION.items()):
            cursor = 0.0
            for kind, (_, color) in activity.items():
                duration = (
                    sum(
                        int(row["sum_activity_ns"])
                        for row in records
                        if row["gpu"] == gpu
                        and row["precision"] == precision
                        and row["activity"] == kind
                    )
                    / 1e6
                )
                ax.bar(idx, duration, bottom=cursor, width=0.57, color=color, zorder=3)
                cursor += duration
            ax.text(
                idx,
                cursor + 3.2,
                f"{cursor:.1f}",
                ha="center",
                va="bottom",
                color=MUTED,
                fontsize=8,
            )
        ax.set_title(label, loc="left", pad=10)
        ax.set_xticks(range(len(PRECISION)), [v[0] for v in PRECISION.values()])
        ax.set_ylim(0, 201)
        ax.yaxis.set_major_locator(FixedLocator((0, 50, 100, 150, 200)))
        axis_grid(ax)
    axes[0, 0].set_ylabel("Summed event duration (ms)")
    legend(fig, activity.values(), (0.056, 0.84))
    fig.subplots_adjust(left=0.09, right=0.975, top=0.74, bottom=0.19, wspace=0.26)
    save(
        fig,
        output,
        "profile-nsys.svg",
        "Each bar sums recorded CUDA device event durations from one profiler export. Events can overlap.\n"
        "The chart measures device activity only. See the version comparison for application-level wall time.",
    )


def static_figure(data, output):
    records = read_table(data, "static")
    fig, axes = chart(
        1,
        2,
        4.85,
        "Register and shared-memory requirements in the CUDA wheel",
        "GAFIME v1.0.0 · static SASS resource report for four compute targets",
    )
    left, right = axes[0]
    selected = (
        "continuous route variants",
        "spearman route variants",
        "mi bins=64",
        "mi bins=96",
    )
    labels = ("Continuous", "Spearman", "MI · 64 bins", "MI · 96 bins")
    for idx, (sm, (_, color)) in enumerate(SM_TARGETS.items()):
        bounds = [
            next(
                row
                for row in records
                if row["architecture"] == sm and row["route"] == route
            )
            for route in selected
        ]
        shifted = [pos + (idx - 1.5) * 0.16 for pos in range(len(selected))]
        for center, record in zip(shifted, bounds, strict=True):
            start = int(record["registers_per_thread_min"])
            end = int(record["registers_per_thread_max"])
            left.vlines(center, start, end, color=color, lw=2.0, zorder=3)
            left.scatter(
                [center] * 2, [start, end], color=color, s=14, zorder=4, linewidths=0
            )
        mi = sorted(
            (int(row["route"].split("=")[1]), int(row["shared_bytes_max"]) / 1024)
            for row in records
            if row["architecture"] == sm and row["route"].startswith("mi bins=")
        )
        xs, ys = zip(*mi, strict=True)
        if sm in {"sm_75", "sm_120"}:
            curve, curve_color = (
                ("T4 / L4 / A100", NAVY) if sm == "sm_75" else ("Blackwell", color)
            )
            right.plot(
                xs,
                ys,
                color=curve_color,
                marker="o",
                markersize=3.5,
                lw=1.4,
                label=curve,
            )
    left.set_title("Registers per thread across binary variants", loc="left", pad=9)
    left.set_xticks(range(len(labels)), labels, rotation=13, ha="right")
    left.set_ylim(20, 72)
    left.yaxis.set_major_locator(MaxNLocator(6, integer=True))
    axis_grid(left)
    right.set_title("Max static shared memory per MI variant", loc="left", pad=9)
    right.set_ylabel("Static shared memory (KiB)")
    right.set_xlabel("Histogram bins")
    right.set_xticks((2, 12, 24, 48, 64, 96))
    right.set_ylim(0, 42)
    right.legend(loc="upper left", fontsize=8)
    axis_grid(right)
    legend(fig, SM_TARGETS.values(), (0.056, 0.855), line=True)
    fig.subplots_adjust(left=0.09, right=0.968, top=0.76, bottom=0.215, wspace=0.29)
    save(
        fig,
        output,
        "profile-static.svg",
        "Markers delimit the static minimum and maximum per target. T4, L4 and A100 share one curve.\n"
        "These are binary resource properties. Active occupancy, cache behavior and spills require runtime measurement.",
    )


def native_figure(data, output):
    records = read_table(data, "native")
    fig, axes = chart(
        1,
        2,
        4.55,
        "ROCm and Metal precision validation timings",
        "GAFIME v1.0.0 · elapsed wall time per family in the installed-wheel correctness harness",
    )
    for ax, backend, title, precisions in (
        (axes[0, 0], "rocm", "AMD Radeon 890M · ROCm", list(PRECISION)),
        (axes[0, 1], "metal", "Apple Silicon · hosted Metal", ["fp32"]),
    ):
        for idx, precision in enumerate(precisions):
            relevant = {
                row["family"]: row
                for row in records
                if row["backend"] == backend and row["precision"] == precision
            }
            values = [float(relevant[family]["seconds"]) for family in FAMILIES]
            centers = [
                j + (idx - (len(precisions) - 1) / 2) * 0.23
                for j in range(len(FAMILIES))
            ]
            ax.bar(
                centers,
                values,
                width=0.22 if backend == "rocm" else 0.45,
                color=PRECISION[precision][1],
                zorder=3,
            )
            for x, value in zip(centers, values, strict=True):
                ax.text(
                    x,
                    value,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=MUTED,
                    zorder=4,
                )
        ax.set_title(title, loc="left", pad=9)
        ax.set_xticks(range(len(FAMILIES)), FAMILIES.values())
        ax.set_ylim(0, 0.38 if backend == "rocm" else 7.5)
        ax.set_ylabel("Correctness harness elapsed (s)")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        axis_grid(ax)
    legend(fig, PRECISION.values(), (0.056, 0.85))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.74, bottom=0.195, wspace=0.24)
    save(
        fig,
        output,
        "profile-native.svg",
        "Single run per precision and family on 48–56 source rows. ROCm exercised graph execution; Metal exercised FP32 only.\n"
        "Panels use separate scales. Each case includes eager and compiled work, repeat/replacement, checks and cleanup.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).parent
    parser.add_argument("--data", type=Path, default=here / "data")
    parser.add_argument("--output", type=Path, default=here / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    for plot in (ncu_figure, nsys_figure, static_figure, native_figure):
        plot(args.data, args.output)


if __name__ == "__main__":
    main()
