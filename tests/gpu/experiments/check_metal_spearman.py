"""Assemble the isolated Metal rank experiment and optionally run it on macOS."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
SHADER = HERE.parents[2] / "src/metal/shader.metal"
HELPERS = HERE / "metal_spearman_block.metal"
HOST = HERE / "metal_spearman_block_test.mm"
NATIVE = "kernel void gafime_score_spearman("
TRIAL = "kernel void trial_score_spearman("
ACCUMULATORS = "    float l_srx ="
CACHED = "        if (use_cached_target_ranks_for_candidate) {"
TWICE = "        const uint rx_twice = less_x * 2 + eq_x - 1;\n"


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"review the production Spearman splice at {old!r}")
    return source.replace(old, new, 1)


def assemble(shader, helpers):
    """Keep the actual production signature, paired fallback and entire FP32 reduction."""
    if shader.count(NATIVE) != 1:
        raise ValueError("expected one production Spearman entry")
    start = shader.index(NATIVE)
    original = shader[start : shader.index("\n}\n", start) + 3]
    trial = replace_one(original, NATIVE, TRIAL)
    trial = replace_one(
        trial,
        ACCUMULATORS,
        """\
    threadgroup float sorted_keys[kTrialMaxRows];
    const bool sorted = trial_can_sort(info, arity, use_cached_target_ranks, lane_count);
    if (sorted) {
        trial_sort(sorted_keys, features + static_cast<ulong>(combo[0]) * info.rows,
                   static_cast<uint>(info.rows), lane);
    }

"""
        + ACCUMULATORS,
    )
    trial = replace_one(
        trial,
        CACHED,
        """\
        if (sorted) {
            trial_counts(sorted_keys, xi, static_cast<uint>(info.rows), less_x, eq_x);
        } else if (use_cached_target_ranks_for_candidate) {""",
    )
    if original.count(TWICE) != 1 or not trial.endswith(
        original[original.index(TWICE) :]
    ):
        raise ValueError("production doubled-rank conversion or reduction changed")

    # Only this diagnostic sibling gets an extra buffer. Row zero of each
    # candidate's trace records the route, the rest record its doubled ranks.
    trace = replace_one(trial, TRIAL, "kernel void trace_score_spearman(")
    lane_argument = "    uint candidate [[threadgroup_position_in_grid]],"
    trace = replace_one(
        trace, lane_argument, "    device uint* trace [[buffer(10)]],\n" + lane_argument
    )
    trace = replace_one(
        trace,
        ACCUMULATORS,
        """\
    const ulong base = static_cast<ulong>(candidate) * (info.rows + 1);
    if (lane == 0) trace[base] = sorted ? 1u : 0u;
"""
        + ACCUMULATORS,
    )
    trace = replace_one(
        trace, TWICE, TWICE + "        if (sorted) trace[base + 1 + i] = rx_twice;\n"
    )
    return "\n".join((shader, helpers, trial, trace))


def run(*args):
    subprocess.run(args, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="compile and compare on a Metal device"
    )
    args = parser.parse_args()
    combined = assemble(SHADER.read_text(), HELPERS.read_text()).encode()
    inputs = (SHADER, HELPERS, HOST, Path(__file__))
    for path, data in [(p.name, p.read_bytes()) for p in inputs] + [
        ("trial.metal", combined)
    ]:
        print(f"{path} sha256={hashlib.sha256(data).hexdigest()}", flush=True)
    if not args.run:
        print("Assembly only. No shader compilation or device execution.")
        return
    if sys.platform != "darwin":
        parser.error("--run requires macOS with Xcode and Metal")
    sdk = ("xcrun", "--sdk", "macosx")
    run("sw_vers")
    run("xcodebuild", "-version")
    run(*sdk, "--show-sdk-version")
    run(*sdk, "metal", "--version")
    with tempfile.TemporaryDirectory(prefix="metal-rank-") as path:
        work = Path(path)
        source, air = work / "trial.metal", work / "trial.air"
        library, test = work / "trial.metallib", work / "trial"
        source.write_bytes(combined)
        run(*sdk, "metal", "-fno-fast-math", "-c", source, "-o", air)
        run(*sdk, "metallib", air, "-o", library)
        run(
            *sdk,
            "clang++",
            "-std=c++20",
            "-mmacosx-version-min=14.0",
            "-O2",
            "-fobjc-arc",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            HOST,
            "-o",
            test,
        )
        for output in (library, test):
            print(
                f"{output.name} sha256={hashlib.sha256(output.read_bytes()).hexdigest()}",
                flush=True,
            )
        run(test, library)


if __name__ == "__main__":
    main()
