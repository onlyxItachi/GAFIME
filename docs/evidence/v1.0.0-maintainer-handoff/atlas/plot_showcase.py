"""Render Shifts Weather charts from the compact, checked-in source tables."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_svg import save_svg


HERE = Path(__file__).resolve().parent
INK = "#152238"
MUTED = "#4e5f74"
GRID = "#e1e7ed"
COLORS = {"a100": "#2b64b4", "blackwell": "#b4641b"}
DEVICES = {
    "a100": "A100-SXM4-80GB",
    "blackwell": "RTX PRO 6000\nBlackwell Server Edition",
}
FEATURES = {
    "01_raw_120": "Cleaned numeric (120)",
    "02_base_140_encoded": "Encoded baseline (140)",
    "03_base_plus_k2": "Baseline + arity 2",
    "04_base_plus_k2_k3": "Baseline + arities 2–3",
    "05_base_plus_k2_k3_k45": "Baseline + arities 2–5",
    "06_base_plus_raw_top60": "Baseline + raw Top 60",
    "07_base_plus_k2345_res": "Arities 2–5 + residuals",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "svg.fonttype": "path",
        "svg.hashsalt": "gafime-showcase-v1",
    }
)


def read(data, table):
    with (data / f"showcase-{table}.csv").open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def frame(fig, title, subtitle, footer):
    fig.text(0.045, 0.95, title, size=22, weight="bold", va="top")
    fig.text(0.045, 0.884, subtitle, size=11.5, color=MUTED, va="top")
    fig.text(0.045, 0.027, footer, size=9, color=MUTED, va="bottom", linespacing=1.45)


def style(ax, grid="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=6)


def save(fig, output, name, png=False):
    save_svg(fig, output / f"showcase-{name}.svg")
    if png:
        fig.savefig(output / f"showcase-{name}.png", dpi=240)
    plt.close(fig)


def plot_mi(campaigns, passes, parity, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.68))
    fig.subplots_adjust(left=0.235, right=0.955, bottom=0.25, top=0.72, wspace=0.45)
    rows = list(campaigns.values())
    for ax, field, divisor, unit, limit in zip(
        axes,
        ("geval_s", "analyze_s"),
        (1, 60),
        ("Candidate-row evaluations per second (billions)", "Total analyze time (min)"),
        (46, 137),
        strict=True,
    ):
        for index, row in enumerate(rows):
            value = float(row[field]) / divisor
            ax.barh(index, value, height=0.47, color=COLORS[row["gpu"]])
            ax.text(
                value + limit * 0.024,
                index,
                f"{value:.2f}",
                va="center",
                weight="bold",
                size=13,
            )
        ax.set_yticks(range(len(rows)), [DEVICES[r["gpu"]] for r in rows])
        ax.set(xlim=(0, limit), ylim=(1.65, -0.65), xlabel=unit)
        style(ax)
    axes[1].tick_params(labelleft=False)
    a100_rate = float(campaigns["a100"]["geval_s"])
    blackwell_rate = float(campaigns["blackwell"]["geval_s"])
    ratio = blackwell_rate / a100_rate
    seeds = {row["gpu"]: row for row in passes if row["seed"] == parity["pass_seed"]}
    shared_ratio = float(seeds["a100"]["analyze_s"]) / float(
        seeds["blackwell"]["analyze_s"]
    )
    workload = int(campaigns["a100"]["candidate_rows"]) / 1e12
    width = int(passes[0]["rows"]) / 1e6
    bins = int(passes[0]["mi_bins"])
    identical = int(parity["bit_exact_mi_count"])
    frame(
        fig,
        "Shifts Weather mutual information discovery",
        f"{workload:.2f} trillion candidate-row evaluations per GPU · "
        f"{width:.2f}M discovery rows · {bins} bins · {passes[0]['precision']} precision",
        f"{ratio:.2f}× throughput over five size-matched passes. Shared seed {parity['pass_seed']} "
        f"was {shared_ratio:.2f}× faster with {identical:,} bit-identical MI scores.\n"
        "Measured analyze time excludes compilation, result export, and materialization.",
    )
    save(fig, output, "mi", png=True)


def plot_passes(passes, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.55), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.97, bottom=0.225, top=0.72, wspace=0.33)
    for ax, field, divisor, unit, limit in zip(
        axes,
        ("compile_s", "analyze_s", "sample_integrated_energy_wh"),
        (1, 60, 1),
        ("Compile (s)", "Analyze (min)", "GPU energy per pass (Wh)"),
        (72, 26.5, 132),
        strict=True,
    ):
        for idx, gpu in enumerate(COLORS):
            records = [r for r in passes if r["gpu"] == gpu]
            for offset, row in zip(
                (-0.15, -0.075, 0, 0.075, 0.15), records, strict=True
            ):
                if not row[field]:
                    continue
                shared = row["seed"] == "201"
                ax.scatter(
                    float(row[field]) / divisor,
                    idx + offset,
                    s=59 if shared else 42,
                    facecolors="white" if shared else COLORS[gpu],
                    edgecolors=COLORS[gpu],
                    linewidths=1.4,
                    zorder=3,
                )
        ax.set(xlim=(0, limit), ylim=(1.55, -0.55), xlabel=unit)
        style(ax)
    axes[0].set_yticks(range(len(DEVICES)), list(DEVICES.values()))
    frame(
        fig,
        "Pass-to-pass timings and sampled GPU energy",
        "One dot per pass · open dot marks shared seed 201 · each pass scores 2,657,450 candidates",
        "Energy is a GPU-only integration from approximately 1 Hz power telemetry inside analyze.\n"
        "A100 seed 201 supplied only three readings and is excluded from the energy panel.",
    )
    save(fig, output, "passes")


def plot_telemetry(telemetry, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharex=True)
    fig.subplots_adjust(
        left=0.095, right=0.977, bottom=0.155, top=0.755, wspace=0.31, hspace=0.36
    )
    panels = (
        ("power_w", "Board power (W)", 1),
        ("temp_c", "Temperature (°C)", 1),
        ("gpu_util_pct", "GPU utilization (%)", 1),
        ("sm_clock_mhz", "SM clock (MHz)", 1),
        ("mem_clock_mhz", "Memory clock (MHz)", 1),
        ("vram_used_mib", "Device VRAM in use (GiB)", 1024),
    )
    for gpu, seed in (("a100", "202"), ("blackwell", "301")):
        bins = defaultdict(list)
        for row in telemetry:
            if (row["gpu"], row["seed"], row["stage"]) == (gpu, seed, "analyze"):
                bins[int(float(row["elapsed_s"]) // 10)].append(row)
        time = [
            mean(float(row["elapsed_s"]) for row in bucket) / 60
            for bucket in bins.values()
        ]
        for ax, (field, label, divisor) in zip(axes.flat, panels, strict=True):
            values = [
                mean(float(row[field]) for row in bucket) / divisor
                for bucket in bins.values()
            ]
            ax.plot(time, values, color=COLORS[gpu], linewidth=1.7)
            ax.set_title(label, loc="left", weight="semibold", size=12, pad=9)
            style(ax, "y")
    axes[0, 2].set_ylim(0, 105)
    axes[1, 0].set_xticks(range(0, 25, 4))
    for ax in axes[-1]:
        ax.set_xlabel("Elapsed analyze time (min)")
    fig.legend(
        [Line2D([], [], color=color, linewidth=2) for color in COLORS.values()],
        ["A100 seed 202", "Blackwell seed 301"],
        loc="center left",
        bbox_to_anchor=(0.038, 0.823),
        frameon=False,
        ncols=2,
    )
    frame(
        fig,
        "GPU telemetry during MI discovery",
        "One size-matched pass per device · original approximately 1 Hz samples shown as 10-second means",
        "Elapsed time starts at the first sampled reading. Utilization is the reported GPU busy metric.\n"
        "Short power, temperature, and VRAM peaks are retained in the source tables.",
    )
    save(fig, output, "telemetry")


def plot_utility(utility, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), sharey=True)
    fig.subplots_adjust(left=0.265, right=0.965, top=0.735, bottom=0.19, wspace=0.27)
    for ax, (model, title, lo, hi, ticks) in zip(
        axes,
        (
            ("ridge", "Ridge", 2.227, 2.345, [2.23, 2.26, 2.29, 2.32]),
            (
                "hist_gbdt",
                "Histogram gradient boosting",
                2.030,
                2.081,
                [2.03, 2.045, 2.06, 2.075],
            ),
        ),
        strict=True,
    ):
        selected = [r for r in utility if r["model"] == model]
        for index, row in enumerate(selected):
            validation, test = (
                float(row[f"{split}_rmse"]) for split in ("val", "test")
            )
            ax.plot([validation, test], [index, index], color="#b7c2ce", linewidth=1.25)
            ax.scatter(
                validation, index, marker="o", s=49, color=COLORS["a100"], zorder=3
            )
            ax.scatter(
                test, index, marker="D", s=43, color=COLORS["blackwell"], zorder=3
            )
        ax.set(
            title=title,
            xlim=(lo, hi),
            xticks=ticks,
            ylim=(6.6, -0.6),
            xlabel="Holdout RMSE (°C) ↓",
        )
        ax.set_yticks(
            range(len(selected)), [FEATURES[r["feature_set"]] for r in selected]
        )
        style(ax, "y")
    fig.legend(
        [
            Line2D([], [], color=COLORS["a100"], marker="o", linestyle=""),
            Line2D([], [], color=COLORS["blackwell"], marker="D", linestyle=""),
        ],
        ["July 2019 validation", "August 2019 test"],
        loc="center left",
        bbox_to_anchor=(0.038, 0.815),
        frameon=False,
        ncols=2,
    )
    frame(
        fig,
        "Feature selection shapes predictive utility",
        "Shifts Weather temporal holdouts · measured model ablations",
        "Each panel has its own RMSE scale. The arity-selected pools are redundancy-aware.\n"
        "The residual feature set adds residual-MI features to the arities 2–5 pool.",
    )
    save(fig, output, "utility")


def plot_redundancy(arity, redundancy, retention, output):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.85), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    fig.subplots_adjust(left=0.082, right=0.957, top=0.69, bottom=0.22, wspace=0.38)
    left.set_title(
        "Top-1,000 discovery interactions",
        loc="left",
        weight="semibold",
        size=12,
        pad=10,
    )
    offset = 0
    for row, color in zip(
        arity, ("#173a65", "#2b64b4", "#4a7fb7", "#465a70"), strict=True
    ):
        value = int(row["count"])
        left.barh(0, value, left=offset, height=0.38, color=color)
        left.text(
            offset + value / 2,
            0,
            f"k={row['arity']}\n{value}",
            ha="center",
            va="center",
            color="white",
            size=10,
        )
        offset += value
    offset = 0
    for value, label, color in (
        (redundancy["n_clusters_abs_r_ge_095"], "cluster reps.", "#173a65"),
        (redundancy["n_redundant_variants_at_095"], "redundant variants", "#a35412"),
    ):
        left.barh(1, value, left=offset, height=0.38, color=color)
        left.text(
            offset + value / 2,
            1,
            f"{value} {label}",
            ha="center",
            va="center",
            color="white",
            size=9.5,
        )
        offset += value
    left.set(yticks=[], xlim=(0, 1000), ylim=(1.58, -0.6), xlabel="Interaction count")
    style(left)
    right.set_title(
        "Temporal holdout MI retention", loc="left", weight="semibold", size=12, pad=10
    )
    for index, row in enumerate(retention):
        bounds = [100 * float(row[f"{p}_retention_ratio"]) for p in ("p10", "p90")]
        point = 100 * float(row["median_retention_ratio"])
        right.plot(bounds, [index, index], color=COLORS["a100"], linewidth=2)
        right.scatter(point, index, s=53, color=COLORS["a100"], zorder=3)
    right.set(ylim=(1.58, -0.6), xlim=(45, 100), xlabel="Holdout MI / discovery MI (%)")
    right.set_yticks([0, 1], ["July 2019", "Aug. 2019"])
    style(right)
    frame(
        fig,
        "Redundancy and stability of high-ranked features",
        "Arity composition and correlation clusters on the A100 showcase · subsequent temporal holdouts",
        "Clusters use |Pearson r| ≥ 0.95. MI retention shows the median and 10th–90th percentiles across the measured interactions.",
    )
    save(fig, output, "redundancy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    campaigns = {r["gpu"]: r for r in read(args.data, "campaigns")}
    passes = read(args.data, "passes")
    plot_mi(campaigns, passes, read(args.data, "seed-parity")[0], args.output)
    plot_passes(passes, args.output)
    plot_telemetry(read(args.data, "telemetry"), args.output)
    plot_utility(read(args.data, "utility"), args.output)
    plot_redundancy(
        read(args.data, "top1000-arity"),
        {r["metric"]: int(r["count"]) for r in read(args.data, "redundancy")},
        read(args.data, "retention"),
        args.output,
    )


if __name__ == "__main__":
    main()
