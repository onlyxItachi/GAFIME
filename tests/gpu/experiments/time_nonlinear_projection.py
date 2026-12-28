"""One installed Linux process per arm, block, backend, profile and shape.

Run with env/bin/python -I from an archived build containing env/, dist/ and
receipt (source, tree, wheel sha256sum, toolchain lines and extension SHA256).
Alternate control/change in odd blocks and change/control in even blocks.
Set GAFIME_CUDA_V1_LIB or GAFIME_ROCM_V1_LIB to the active payload file.
Use verify on two JSON records with the expected full source IDs and the
shared DSO SHA256 (hex, not a path). Rerun both arms for a new payload.
Preserve the build receipts and external device context.

Adapted from time_project_compaction.py at 6826c2bb. Time compile_discovery
and the first analyze() separately on each fresh artifact. First means process
first use after imports, authentication and input setup, without clearing OS
caches. Exclude checks, readback and close. Linux RSS peaks are cumulative,
including setup. Check fit and report on every call, exact resident bytes on
the final live artifact after sampling. No numbers emitted on disagreement.
"""

import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns, time_ns
import zipfile

import numpy as np


HERE = Path(__file__).resolve()
WIDTH = 48


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def installation(source, native):
    # Check the local build receipt against Git, then bind all installed
    # Python and native code to that wheel with bounded streaming reads.
    prefix = Path(sys.prefix).resolve()
    build = prefix.parent
    receipt = build / "receipt"
    commit, tree, wheel_line, *rest = receipt.read_text().splitlines()
    require(re.fullmatch("[a-f0-9]{40}", source) and source == commit, "wrong source")
    expected = subprocess.check_output(
        ["git", "-C", HERE.parents[3], "rev-parse", "--verify", source + "^{tree}"],
        text=True,
    ).strip()
    require(tree == expected, "wrong source tree")
    (wheel,) = (build / "dist").glob("*.whl")
    wheel_sha = file_hash(wheel)
    require(wheel_line.split() == [wheel_sha, "dist/" + wheel.name], "wrong wheel")
    root = native.parent
    require(root.name == "gafime" and root.is_relative_to(prefix), "foreign module")
    code = {
        p.relative_to(root.parent).as_posix(): p
        for p in root.rglob("*")
        if p.suffix in {".py", ".so"}
    }
    require(native in code.values(), "missing installed extension")
    with zipfile.ZipFile(wheel) as archive:
        names = [
            n
            for n in archive.namelist()
            if n.startswith("gafime/") and n.endswith((".py", ".so"))
        ]
        require(sorted(code) == sorted(names), "wheel code inventory mismatch")
        for name, path in code.items():
            require(path.resolve().is_relative_to(root), "foreign package file")
            with archive.open(name) as member:
                digest = hashlib.file_digest(member, "sha256").hexdigest()
            require(digest == file_hash(path), "installed code mismatch")
    native_sha = file_hash(native)
    require(
        [s for s in rest if re.fullmatch("[a-f0-9]{64}", s)] == [native_sha],
        "wrong extension",
    )
    return dict(
        source=commit,
        tree=tree,
        receipt=file_hash(receipt),
        wheel=wheel_sha,
        native=native_sha,
    )


def mapped(path):
    stat = path.stat()
    with open("/proc/self/maps") as maps:
        for line in maps:
            _, mode, _, device, inode, *_ = line.split(maxsplit=5)
            if "x" in mode and int(inode) == stat.st_ino:
                if os.makedev(*(int(x, 16) for x in device.split(":"))) == stat.st_dev:
                    return True
    return False


def fixture(rows, precision, keep):
    dtype = np.dtype("<f8" if precision == "fp64" else "<f4")
    x = np.arange(rows * WIDTH, dtype=dtype).reshape(rows, WIDTH)
    np.remainder(x, 127, out=x)
    x += 1
    for i in range(WIDTH):
        x[i, i] = -0.0 if i % 2 else 0.0
    # Odd height. Column zero survives and its paired integer sum is zero
    # even in binary32. Its square is the unique target up to scale.
    x[2::2, 0] = -x[1::2, 0]
    y = np.square(x[:, 0])
    y /= 16384
    accepted = tuple(i for i in range(WIDTH) if i * keep % WIDTH < keep)
    rejected = tuple((i, i) for i in range(WIDTH) if i not in accepted)
    require(len(accepted) == keep and accepted[0] == 0, "invalid selection")
    return x, y, accepted, rejected


def readback(x, indices, read):
    digest = hashlib.sha256()
    for i in indices:
        raw = read(i)
        require(raw == np.square(x[:, i]).tobytes(), f"wrong projected bytes for {i}")
        digest.update(raw)
    return digest.hexdigest()


def check_fit(result, family, accepted, rejected, args):
    require(result.projection_backend == args.backend, "wrong projector")
    require(
        result.declaration_indices == accepted and result.rejected == rejected,
        "wrong bindings",
    )
    for i, fit in zip(accepted, result.fitted, strict=True):
        mean = 0.0 if args.centered and i == 0 else None
        require(
            fit.recipe == family[i] and fit.precision == args.precision,
            "wrong fitted recipe",
        )
        require(fit.means == (mean,), "wrong fitted mean")
        if mean is not None:
            require(fit.means[0].hex() == mean.hex(), "wrong zero sign")
    return fingerprint([fit.to_json() for fit in result.fitted])


def report_hash(report, args, accepted):
    require(report.backend.selected_backend == args.backend, "wrong scoring backend")
    require(report.backend.effective_precision == args.precision, "wrong precision")
    require(
        tuple(report.feature_names) == tuple(f"recipe[{i}]" for i in accepted),
        "wrong features",
    )
    records = [
        (r.combo, r.candidate_id, r.metrics["pearson"].hex())
        for r in report.interactions
    ]
    require(
        sorted(c for c, _, _ in records) == [(j,) for j in range(args.keep)],
        "wrong candidates",
    )
    require(
        all(math.isfinite(float.fromhex(v)) for _, _, v in records), "nonfinite score"
    )
    require(
        len({identity for _, identity, _ in records}) == args.keep,
        "duplicate candidate",
    )
    require(report.interactions.top_k(1, "pearson")[0].combo == (0,), "wrong winner")
    return fingerprint(records)


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def timed(call):
    cpu = process_time_ns()
    start = perf_counter_ns()
    result = call()
    elapsed = perf_counter_ns() - start
    return result, dict(wall_ns=elapsed, cpu_ns=process_time_ns() - cpu)


def measure(args, device):
    from gafime import ComputeBudget, EngineConfig
    from gafime.recipes import (
        FeatureRecipe,
        FeatureTerm,
        FittedRecipe,
        compile_discovery,
    )

    x, y, accepted, rejected = fixture(args.rows, args.precision, args.keep)
    names = [f"x{i}" for i in range(WIDTH)]
    terms = [
        (name, "square" if i in accepted else "inverse", args.centered and i == 0)
        for i, name in enumerate(names)
    ]
    family = tuple(
        FeatureRecipe((FeatureTerm(name, op, center=center),))
        for name, op, center in terms
    )
    config = EngineConfig(
        backend=args.backend,
        precision=args.precision,
        random_seed=201,
        budget=ComputeBudget(max_comb_size=1),
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
    )

    def inputs():
        return [hashlib.sha256(data).hexdigest() for data in (x, y)]

    def compile_once():
        return compile_discovery(
            x,
            y,
            names,
            family,
            config=config,
            projection="backend",
            projection_bytes=x.nbytes,
        )

    def read(artifact, index):
        identity = FittedRecipe(
            FeatureRecipe((FeatureTerm(f"recipe[{index}]"),)),
            (None,),
            precision=args.precision,
        )
        return identity.apply_to_compiled(artifact)

    hashes = inputs()
    workload = fingerprint([hashes, terms, repr(config), x.nbytes, args.samples])
    rss = dict(setup=peak())
    trials = []
    for trial, phase in enumerate(["first", "warmup"] + ["sample"] * args.samples):
        result, compile_time = timed(compile_once)
        with result:
            if trial == 0:
                rss["first_compile"] = peak()
            report, analyze_time = timed(result.artifact.analyze)
            scores = report_hash(report, args, accepted)
            fitted = check_fit(result, family, accepted, rejected, args)
            if trial == 0:
                control = (scores, fitted)
                require(mapped(device), "configured payload is not mapped")
            require(control == (scores, fitted), "report or fit drift")
            trials.append(
                dict(
                    index=trial, phase=phase, compile=compile_time, analyze=analyze_time
                )
            )
            if trial == args.samples + 1:
                rss["pre_oracle"] = peak()
                projected = readback(x, accepted, partial(read, result.artifact))
        del result, report
    require(inputs() == hashes, "mutated inputs")
    return dict(
        width=WIDTH,
        projection_bytes=x.nbytes,
        accepted_bytes=args.rows * args.keep * x.itemsize,
        x=hashes[0],
        y=hashes[1],
        workload=workload,
        accepted=accepted,
        rejected=rejected,
        projected=projected,
        report=scores,
        fitted=fitted,
        trials=trials,
        peak_kib=rss,
    )


def block_order(block):
    return ("control", "change") if block % 2 else ("change", "control")


def verify_pair(control, change, control_source, change_source, payload_sha256):
    """Check two parsed receipts. No timing threshold or performance claim."""
    require(control["arm"] == "control" and change["arm"] == "change", "wrong arms")
    for key in (
        "block backend precision rows width keep centered samples projection_bytes accepted_bytes "
        "workload x y accepted rejected fitted projected report python numpy cpu rayon payload runner"
    ).split():
        require(control[key] == change[key], f"unmatched {key}")
    require(
        (control["source"], change["source"]) == (control_source, change_source),
        "wrong sources",
    )
    require(
        control["payload"] == payload_sha256 and control["runner"] == file_hash(HERE),
        "wrong payload or runner",
    )
    for key in ("source", "tree", "wheel", "native", "receipt"):
        require(control[key] != change[key], f"identical {key}")
    require(
        control["backend"] in ("cuda", "rocm") and type(control["centered"]) is bool,
        "invalid route",
    )
    require(
        control["block"] > 0 and control["samples"] in range(1, 8), "invalid schedule"
    )
    rows, keep = control["rows"], control["keep"]
    require(
        rows in (257, 131079) and control["width"] == WIDTH and keep in (48, 47, 4),
        "invalid shape",
    )
    indices = [i for i in range(WIDTH) if i * keep % WIDTH < keep]
    require(
        control["accepted"] == indices
        and control["rejected"] == [[i, i] for i in range(WIDTH) if i not in indices],
        "invalid partition",
    )
    column_bytes = rows * {"fp32": 4, "mixed": 4, "fp64": 8}[control["precision"]]
    require(
        control["projection_bytes"] == column_bytes * WIDTH
        and control["accepted_bytes"] == column_bytes * keep,
        "wrong projection bytes",
    )
    order = list(block_order(control["block"]))
    end = 0
    for pos, arm in enumerate(order, start=1):
        item = control if arm == "control" else change
        for key in "source tree wheel native receipt payload runner x y projected report fitted workload".split():
            length = 40 if key in ("source", "tree") else 64
            require(
                re.fullmatch("[0-9a-f]+", item[key]) and len(item[key]) == length,
                f"invalid {key} hash",
            )
        rss = item["peak_kib"]
        require(
            0
            < rss["setup"]
            <= rss["first_compile"]
            <= rss["pre_oracle"]
            <= rss["total"],
            "invalid RSS",
        )
        require(
            item["planned_order"] == order and item["position"] == pos, "wrong order"
        )
        require(end < item["start_unix_ns"] < item["end_unix_ns"], "out-of-order runs")
        end = item["end_unix_ns"]
        phases = ["first", "warmup"] + ["sample"] * item["samples"]
        for j, (phase, trial) in enumerate(zip(phases, item["trials"], strict=True)):
            require(trial["index"] == j and trial["phase"] == phase, "wrong phase")
            for part in ("compile", "analyze"):
                require(
                    type(trial[part]["wall_ns"]) is int
                    and type(trial[part]["cpu_ns"]) is int
                    and trial[part]["wall_ns"] > 0
                    and trial[part]["cpu_ns"] >= 0,
                    "invalid clock",
                )


def verify():
    parser = argparse.ArgumentParser(
        prog=HERE.name + " verify",
        description="Verify two one-cell JSON files against full commit IDs and a shared DSO SHA256.",
    )
    parser.add_argument("control", type=Path)
    parser.add_argument("change", type=Path)
    parser.add_argument("--control-source", required=True)
    parser.add_argument("--change-source", required=True)
    parser.add_argument("--payload-sha256", required=True)
    args = parser.parse_args(sys.argv[2:])
    verify_pair(
        json.loads(args.control.read_text()),
        json.loads(args.change.read_text()),
        args.control_source,
        args.change_source,
        args.payload_sha256,
    )
    print("PASS matched nonlinear projection pair")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "rocm"))
    parser.add_argument("--source", required=True)
    parser.add_argument("--arm", choices=("control", "change"), required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--precision", choices=("fp32", "mixed", "fp64"), required=True)
    parser.add_argument("--keep", type=int, choices=(48, 47, 4), required=True)
    parser.add_argument("--rows", type=int, choices=(257, 131079), default=131079)
    parser.add_argument("--centered", action="store_true")
    parser.add_argument("--samples", type=int, choices=range(1, 8), default=3)
    args = parser.parse_args()
    require(
        sys.platform == "linux" and sys.flags.isolated, "use isolated Linux python -I"
    )
    require(
        args.block > 0 and not os.getenv("GAFIME_V1_BOUNDARY_MODULE"),
        "invalid block or boundary",
    )
    import gafime.gafime_py as native

    device = Path(os.environ[f"GAFIME_{args.backend.upper()}_V1_LIB"]).resolve(
        strict=True
    )
    module = Path(native.__file__).resolve()
    require(mapped(module), "installed extension is not mapped")
    meta = installation(args.source, module)
    order = block_order(args.block)
    meta.update(
        runner=file_hash(HERE),
        payload=file_hash(device),
        python=platform.python_version(),
        numpy=np.__version__,
        cpu=sorted(os.sched_getaffinity(0)),
        rayon=os.getenv("RAYON_NUM_THREADS"),
        planned_order=order,
        position=order.index(args.arm) + 1,
        start_unix_ns=time_ns(),
    )
    result = measure(args, device)
    require(meta["payload"] == file_hash(device), "payload changed")
    result["peak_kib"]["total"] = peak()
    print(
        json.dumps(
            vars(args) | meta | result | {"end_unix_ns": time_ns()}, sort_keys=True
        )
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["verify"]:
        verify()
    else:
        main()
