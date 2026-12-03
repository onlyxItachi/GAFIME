"""Render CUDA and Core figures from the atlas's compact measured CSVs."""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from plot_svg import save_svg

ROOT = Path(__file__).resolve().parent
DEVICES = ("T4", "L4", "A100", "Blackwell")
DEVICE_LABELS = {
    "T4": "Tesla T4 · Turing",
    "L4": "NVIDIA L4 · Ada",
    "A100": "A100-SXM4-80GB · Ampere",
    "Blackwell": "RTX PRO 6000 · Blackwell",
}
COLORS = {"T4": "#778391", "L4": "#11847b", "A100": "#2b64b4", "Blackwell": "#b4641b"}
PRECISIONS = {
    "fp32": ("FP32", "#2b64b4", "o"),
    "mixed": ("Mixed", "#11847b", "D"),
    "fp64": ("FP64", "#b4641b", "^"),
}
INK = "#152238"
SUBTLE = "#516178"
GRID = "#e0e6ef"
MARKERS = {"T4": "o", "L4": "s", "A100": "D", "Blackwell": "^"}
FIXTURES = {
    "openml_cpu_act_197": ("CPU Activity", "o"),
    "openml_house_16h_574": ("House 16H", "s"),
    "sklearn_friedman1_32768x24": ("Friedman 1", "D"),
}
AB_COLORS = {"0.4.7": "#778391", "1.0.0": "#2b64b4"}
MILLION = 1_000_000
GIB = 2**30


def load(data, name):
    with (data / f"cuda-{name}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.labelcolor": SUBTLE,
            "axes.edgecolor": GRID,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "text.color": INK,
            "xtick.color": SUBTLE,
            "ytick.color": SUBTLE,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "gafime-v1-performance-atlas",
        }
    )


def framing(fig, title, subtitle, footer):
    fig.text(0.045, 0.955, title, fontsize=22, weight="bold", va="top")
    fig.text(0.045, 0.878, subtitle, fontsize=9.5, color=SUBTLE, va="top")
    fig.text(
        0.045, 0.035, footer, fontsize=8, color=SUBTLE, va="bottom", linespacing=1.5
    )


def save(fig, out, name, png=False):
    save_svg(fig, out / f"cuda-{name}.svg")
    if png:
        fig.savefig(out / f"cuda-{name}.png", dpi=220)
    plt.close(fig)


def legend_device(fig, *, y):
    handles = [
        Line2D(
            [], [], color=COLORS[d], marker=MARKERS[d], label=DEVICE_LABELS[d], lw=1.7
        )
        for d in DEVICES
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncols=4,
        fontsize=8.5,
    )


def legend_precision(fig, *, y):
    handles = [
        Line2D([], [], color=color, marker=marker, label=label, lw=1.7)
        for label, color, marker in PRECISIONS.values()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncols=3,
        fontsize=9,
    )


def version(ab_cells, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.6), sharey=True)
    fig.subplots_adjust(left=0.231, right=0.96, bottom=0.225, top=0.73, wspace=0.22)
    framing(
        fig,
        "Four CUDA architectures, two timing boundaries",
        "GAFIME v0.4.7 repeated eager vs v1.0.0 compiled replay · three matched fixtures",
        "Each point divides the two medians from 15 recorded repeats per version (3 workers × 5). "
        "The dashed line is equal timing.\n"
        "Compiled replay begins after residency and compilation. The eager call can incur its own staging.",
    )
    for a, boundary, title, ticks, xmax in zip(
        axes,
        ("report", "full"),
        ("Report return", "Report + Python materialization"),
        ([1, 10, 20, 30, 40, 50], [1, 2, 3, 4, 5]),
        (58, 5.1),
    ):
        a.set_title(title, loc="left", pad=10)
        a.grid(axis="x")
        a.axvline(1, color=SUBTLE, linestyle=(0, (3, 3)), linewidth=1.0)
        a.set_xlim(0, xmax)
        a.set_xticks(ticks, [f"{n}×" for n in ticks])
        a.set_ylim(-0.55, 3.55)
        a.set_yticks([3, 2, 1, 0], list(DEVICE_LABELS.values()))
        a.set_xlabel("Speedup · v0.4.7 ÷ v1.0.0", labelpad=10)
        for cell in ab_cells:
            d, fixture = cell["device"], cell["fixture"]
            position = list(FIXTURES).index(fixture)
            y = 3 - DEVICES.index(d) + (0.23, 0.0, -0.23)[position]
            speedup = float(cell[f"{boundary}_speedup"])
            color = COLORS[d]
            a.plot(
                speedup,
                y,
                marker=FIXTURES[fixture][1],
                markersize=7 if position == 0 else 5.5,
                color=color,
                mfc=color if position == 0 else "white",
                mec=color,
                mew=1.35,
            )
            if position == 0:
                a.annotate(
                    f"{speedup:.2f}×",
                    (speedup, y),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    weight="bold",
                    color=INK,
                )
    handles = [
        Line2D(
            [],
            [],
            color=INK,
            marker=marker,
            linestyle="",
            label=label,
            mfc=(INK if marker == "o" else "white"),
        )
        for label, marker in FIXTURES.values()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.14),
        ncols=3,
        fontsize=9,
    )
    save(fig, out, "version", png=True)


def ab_timings(ab_samples, out):
    fig, axes = plt.subplots(1, 4, figsize=(12.1, 5.3), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.225, top=0.725, wspace=0.25)
    framing(
        fig,
        "A/B repeat distributions on CPU Activity",
        "8,192 rows × 21 features · 1,561 candidates · 15 recorded samples per version and timing boundary",
        "Whiskers show the full observed range. Thick lines mark the middle 50% and dots mark medians. "
        "The x-axis is logarithmic.\n"
        "A/B figures exclude v1 compilation and initial residency.",
    )
    for a, d in zip(axes, DEVICES):
        a.set_title(
            DEVICE_LABELS[d].replace(" · ", "\n"), fontsize=9.5, loc="center", pad=7
        )
        a.set_xscale("log")
        a.grid(axis="x", which="major")
        a.set_xticks(
            [0.3, 1, 3, 10, 30, 90], labels=["0.3", "1", "3", "10", "30", "90"]
        )
        a.tick_params(axis="x", which="minor", bottom=False)
        a.set_xlim(0.25, 105)
        a.set_ylim(0.35, 2.65)
        a.set_yticks([2, 1], ["Report return", "Report + Python\nmaterialization"])
        a.set_xlabel("Time (ms)")
        for k, metric in enumerate(("report_ns", "total_ns")):
            for j, v in enumerate(AB_COLORS):
                times = [
                    int(row[metric]) / MILLION
                    for row in ab_samples
                    if row["device"] == d
                    and row["fixture"] == "openml_cpu_act_197"
                    and row["version"] == v
                ]
                low, median, high = np.percentile(times, [25, 50, 75])
                y = 2 - k + (0.14 if j == 0 else -0.14)
                a.hlines(y, min(times), max(times), color=AB_COLORS[v], linewidth=1.0)
                a.hlines(y, low, high, color=AB_COLORS[v], linewidth=5)
                a.plot(median, y, marker="o", markersize=4, color=INK)
    handles = [
        Line2D([], [], color=AB_COLORS[v], lw=4, label=label)
        for v, label in (
            ("0.4.7", "v0.4.7 repeated eager"),
            ("1.0.0", "v1.0.0 compiled replay"),
        )
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.155), ncols=2
    )
    save(fig, out, "ab-timings")


def intervals(a, rows, x_key, color, marker, *, throughput=False):
    ordered = sorted(rows, key=lambda r: int(r[x_key]))
    x = [int(r[x_key]) for r in ordered]
    med = np.array([float(r["replay_median_ns"]) for r in ordered])
    p25 = np.array([float(r["replay_p25_ns"]) for r in ordered])
    p75 = np.array([float(r["replay_p75_ns"]) for r in ordered])
    if throughput:
        work = np.array([int(r["candidate_rows"]) for r in ordered])
        y, low, high = work / med, work / p75, work / p25
    else:
        y, low, high = (v / MILLION for v in (med, p25, p75))
    a.errorbar(
        x,
        y,
        yerr=(y - low, high - y),
        color=color,
        marker=marker,
        markersize=4,
        linewidth=1.6,
        capsize=2.5,
        elinewidth=1,
    )


def scaling(cells, out):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.7))
    fig.subplots_adjust(left=0.083, right=0.97, bottom=0.225, top=0.72, wspace=0.29)
    framing(
        fig,
        "How mixed-precision CUDA replay scales",
        "Unprofiled v1.0.0 resident execution · measured candidate-rows per second",
        "Points use the median of 15 measured replays and whiskers show the middle 50% of those replays. "
        "Compilation and target upload are excluded.\n"
        "The rows and feature axes are logarithmic. The arity sweep runs through each maximum arity "
        "subject to a per-arity candidate cap.",
    )
    for a, prefix, x, title, xlabel, xticks, names in (
        (
            axes[0],
            "scale_rows_",
            "rows",
            "Rows · 32 features · arity ≤2",
            "Input rows",
            [4096, 32768, 262144, 1048576, 4194304],
            ["4K", "32K", "256K", "1M", "4M"],
        ),
        (
            axes[1],
            "scale_features_",
            "features",
            "Features · 32K rows · unary",
            "Input features",
            [16, 128, 512],
            ["16", "128", "512"],
        ),
        (
            axes[2],
            "scale_arity_",
            "arity",
            "Arity · 32K rows × 24 features",
            "Maximum arity",
            [2, 3, 4, 5],
            ["2", "3", "4", "5"],
        ),
    ):
        a.set_title(title, fontsize=10, loc="left", pad=8)
        if x != "arity":
            a.set_xscale("log", base=2)
        a.set_xticks(xticks, names)
        a.set_xlabel(xlabel)
        a.set_yscale("log")
        a.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        a.grid(axis="y")
        for d in DEVICES:
            selection = [
                r
                for r in cells
                if r["device"] == d
                and r["precision"] == "mixed"
                and r["case"].startswith(prefix)
            ]
            intervals(a, selection, x, COLORS[d], MARKERS[d], throughput=True)
    axes[0].set_ylabel("Throughput (GEval/s)")
    legend_device(fig, y=0.157)
    save(fig, out, "scaling")


def precision(cells, out):
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 8), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.104, right=0.965, bottom=0.18, top=0.755, wspace=0.19, hspace=0.47
    )
    framing(
        fig,
        "Three numerical profiles, across the row sweep",
        "Continuous resident CUDA replay · 32 features · maximum arity 2 · equal work per device and profile",
        "Whiskers show the middle 50% of 15 measured replays. Both axes are logarithmic. "
        "T4 FP32 and FP64 were measured at 256K rows.",
    )
    for a, d in zip(axes.flat, DEVICES):
        a.set_title(DEVICE_LABELS[d], fontsize=10, loc="left", pad=8)
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        a.set_xticks(
            [4096, 32768, 262144, 1048576, 4194304], ["4K", "32K", "256K", "1M", "4M"]
        )
        a.grid(axis="y")
        for profile, (_, color, marker) in PRECISIONS.items():
            chosen = [
                r
                for r in cells
                if r["device"] == d
                and r["precision"] == profile
                and r["case"].startswith("scale_rows_")
            ]
            intervals(a, chosen, "rows", color, marker)
    for a in axes[:, 0]:
        a.set_ylabel("Replay time (ms)")
    for a in axes[-1, :]:
        a.set_xlabel("Input rows")
    legend_precision(fig, y=0.108)
    save(fig, out, "precision")


def lifecycle(cells, out):
    fig, a = plt.subplots(figsize=(11.1, 5.35))
    fig.subplots_adjust(left=0.25, right=0.94, bottom=0.235, top=0.74)
    framing(
        fig,
        "One compilation, many resident replays",
        "Matched mixed-precision CUDA case · 262,144 rows × 32 features · 528 candidates",
        "Compile is one recorded cold call per device. Whiskers show the middle 50% of "
        "15 replay or 10 target-update + replay samples.\n"
        "Initial data construction is outside these timers. The x-axis is logarithmic.",
    )
    phases = {
        "compile_ns": ("Cold compilation", "#b4641b", "^"),
        "target_update_replay_median_ns": ("Replace target + replay", "#11847b", "D"),
        "replay_median_ns": ("Resident replay", "#2b64b4", "o"),
    }
    a.set_xscale("log")
    a.grid(axis="x", which="major")
    a.set_yticks([3, 2, 1, 0], list(DEVICE_LABELS.values()))
    a.set_ylim(-0.6, 3.6)
    a.set_xlabel("Elapsed time (ms)")
    for row in cells:
        if row["case"] != "scale_rows_256k_x32" or row["precision"] != "mixed":
            continue
        for i, (key, (_, color, marker)) in enumerate(phases.items()):
            med = float(row[key]) / MILLION
            y = 3 - DEVICES.index(row["device"]) + (0.20 - 0.20 * i)
            if "median" in key:
                low = float(row[key.replace("median", "p25")]) / MILLION
                high = float(row[key.replace("median", "p75")]) / MILLION
                a.errorbar(
                    med,
                    y,
                    xerr=[[med - low], [high - med]],
                    marker=marker,
                    color=color,
                    markersize=6,
                    capsize=3,
                    elinewidth=1.4,
                )
            else:
                a.plot(med, y, marker=marker, color=color, markersize=7)
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="", label=label)
        for label, color, marker in phases.values()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.57, 0.153),
        ncols=3,
        fontsize=9,
    )
    save(fig, out, "lifecycle")


def memory(cells, out):
    prefixes = (
        "blackwell_flagship_8m_",
        "blackwell_flagship_16m_",
        "blackwell_flagship_24m_",
        "blackwell_g4_",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.8), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.96, bottom=0.275, top=0.74, wspace=0.25)
    framing(
        fig,
        "Host staging and device memory grow differently",
        "Large resident CUDA fixtures · observed increases above each measurement’s precompile baseline",
        "Host values are process peak RSS deltas. Device values use NVML stage snapshots. "
        "Points are offset within each fixture for readability.\n"
        "48M × 128 was exclusive to Blackwell. FP64 was blocked by its recorded host preflight.",
    )
    axes[0].set_ylabel("Observed increase (GiB)")
    axes[0].set_xticks([0, 1, 2, 3], ["8M × 64", "16M × 128", "24M × 128", "48M × 128"])
    for a, metric, title in (
        (axes[0], "host_rss_delta_peak_bytes", "Host process peak RSS"),
        (axes[1], "device_delta_peak_bytes", "Device memory peak across stages"),
    ):
        a.set_title(title, loc="left", fontsize=10.5, pad=8)
        a.set_xlabel("Input rows × features")
        a.grid(axis="y")
        for d, fmt, device_offset in (
            ("L4", ":", -0.048),
            ("A100", "--", 0),
            ("Blackwell", "-", 0.048),
        ):
            for j, (profile, (_, color, marker)) in enumerate(PRECISIONS.items()):
                series = {
                    r["case"]: r
                    for r in cells
                    if r["device"] == d and r["precision"] == profile
                }
                xy = [
                    (i + (j - 1) * 0.16 + device_offset, int(row[metric]) / GIB)
                    for i, prefix in enumerate(prefixes)
                    for name, row in series.items()
                    if name.startswith(prefix) and row[metric]
                ]
                if xy:
                    x, y = zip(*xy)
                    a.plot(
                        x,
                        y,
                        fmt,
                        color=color,
                        marker=marker,
                        ms=5,
                        lw=1.35,
                        mfc="white" if d != "Blackwell" else color,
                    )
        a.set_ylim(bottom=0)
    legend_precision(fig, y=0.193)
    handles = [
        Line2D([], [], color=INK, linestyle=fmt, label=DEVICE_LABELS[d])
        for d, fmt in (("L4", ":"), ("A100", "--"), ("Blackwell", "-"))
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.133),
        ncols=3,
        fontsize=8.5,
    )
    save(fig, out, "memory")


def core_threads(cells, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 5.7))
    fig.subplots_adjust(left=0.088, right=0.965, bottom=0.235, top=0.73, wspace=0.27)
    framing(
        fig,
        "Core execution across Colab CPU allocations",
        "Compiled resident replay · 65,536 rows × 32 features · 308 candidates · CPU-only numerical work",
        "GPU names identify the Colab host allocations. Points and whiskers show the median and middle 50% "
        "of 15 CPU replays.\n"
        "This characterization uses a different workload and hosting contract from the dedicated Stable Core gate.",
    )
    for a, title in zip(
        axes,
        ("Mixed across four allocations", "Three profiles on the Blackwell allocation"),
    ):
        a.set_title(title, loc="left", fontsize=10.5, pad=8)
        a.set_xlabel("Configured Core threads")
        a.set_ylabel("Throughput (GEval/s)")
        a.set_xscale("log", base=2)
        a.set_xticks(
            [1, 2, 4, 8, 12, 16, 32, 48], ["1", "2", "4", "8", "12", "16", "32", "48"]
        )
        a.grid(axis="y")
    for d in DEVICES:
        records = [
            r
            for r in cells
            if r["device"] == d and r["threads"] and r["precision"] == "mixed"
        ]
        intervals(axes[0], records, "threads", COLORS[d], MARKERS[d], throughput=True)
    for mode, (_, color, marker) in PRECISIONS.items():
        records = [
            r
            for r in cells
            if r["device"] == "Blackwell" and r["threads"] and r["precision"] == mode
        ]
        intervals(axes[1], records, "threads", color, marker, throughput=True)
    device_handles = [
        Line2D([], [], color=COLORS[d], marker=MARKERS[d], label=d, lw=1.7)
        for d in DEVICES
    ]
    p_handles = [
        Line2D([], [], color=color, marker=marker, label=label, lw=1.7)
        for label, color, marker in PRECISIONS.values()
    ]
    fig.legend(
        handles=device_handles,
        loc="upper center",
        bbox_to_anchor=(0.285, 0.16),
        ncols=4,
        fontsize=8.5,
    )
    fig.legend(
        handles=p_handles,
        loc="upper center",
        bbox_to_anchor=(0.765, 0.16),
        ncols=3,
        fontsize=8.5,
    )
    save(fig, out, "core-threads")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    cells = load(args.data, "scaling-cells")
    version(load(args.data, "ab-cells"), args.out)
    ab_timings(load(args.data, "ab-samples"), args.out)
    scaling(cells, args.out)
    precision(cells, args.out)
    lifecycle(cells, args.out)
    memory(cells, args.out)
    core_threads(cells, args.out)


if __name__ == "__main__":
    main(sys.argv[1:])
