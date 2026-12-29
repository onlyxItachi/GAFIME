"""Installed Linux Spearman maxT probe. Use one isolated process per backend.

Report public p-values for prefixes, then replay explicit targets with zero
permutations. The latter are independent calls, never internal draw scores.
An exact tie lost in the scores is a result. Inconsistent public and replay
decisions exit 2. Invocation, provenance and route errors fail separately.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import sys
import zipfile

N, SEED, DRAWS = 16, 201, 20
Y = set(range(4))
B, A = set(range(7)), {0, 2}
SHIFT = B - {2} | {7}
# (low rows of candidate 0, low rows of candidate 1). Keep ID 1 fixed
# on all three prefix sweeps. The controls perturb only the hidden column.
CASES = {
    "wide": (SHIFT, A),
    "miss": (SHIFT - {6} | {8}, A),
    "narrow": ({0, 9}, A),
    "pair": (B, A),
    "hidden": (B, {0, 9}),
}
ORDER_HASH = {
    "cuda": "609ee82e15d493d468ce9061c39d7431c13f913f2f9ca882cb15a374e3f167e7",
    "rust": "a97b1ed3f65cb54d5adfc7cbd23c585a98097ec64a78db37775103047532455c",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(stream):
    h = sha256()
    for block in iter(lambda: stream.read(1 << 18), b""):
        h.update(block)
    return h.hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return digest(f)


def wheel_record(wheel, binary, package):
    """Check the executable and package Python inventory against the wheel."""
    root = binary.parent
    check(
        root.name == package and root.is_relative_to(Path(sys.prefix).resolve()),
        "not installed",
    )
    binary_name = f"{package}/{binary.name}"
    files = {p.relative_to(root.parent).as_posix() for p in root.rglob("*.py")}
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        check(len(names) == len(set(names)), "duplicate wheel member")
        check(
            files
            == {n for n in names if n.startswith(package + "/") and n.endswith(".py")},
            "Python inventory mismatch",
        )
        for name in files | {binary_name}:
            with z.open(name) as stream:
                check(
                    digest(stream) == file_hash(root.parent / name),
                    "installed bytes mismatch",
                )
    return dict(
        wheel=wheel.name,
        wheel_sha256=file_hash(wheel),
        binary=binary_name,
        binary_sha256=file_hash(binary),
    )


def mapped(expected, lines):
    """Check the actual executable mappings, including device and inode."""
    seen = set()
    for line in lines:
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or "x" not in parts[1] or not parts[5].startswith("/"):
            continue
        name = Path(parts[5].removesuffix(" (deleted)"))
        if name not in expected and not name.name.startswith(
            (
                "gafime_py.",
                "libgafime_cuda",
                "libgafime_rocm",
                "gafime_cuda.",
                "gafime_rocm.",
            )
        ):
            continue
        check(name in expected and parts[5] == str(name), "unexpected GAFIME mapping")
        info = name.stat()
        device = tuple(int(part, 16) for part in parts[3].split(":"))
        check(
            device == (os.major(info.st_dev), os.minor(info.st_dev))
            and int(parts[4]) == info.st_ino,
            "replaced GAFIME mapping",
        )
        seen.add(name)
    check(seen == set(expected), "missing GAFIME mapping")
    for path, value in expected.items():
        check(file_hash(path) == value, "changed executable")


def orders(bank):
    mask, step = (1 << 64) - 1, 0x9E3779B97F4A7C15

    def mix(x):
        x &= mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    result = []
    for j in range(DRAWS):
        base = SEED ^ (j * 0xD1B54A32D192ED03)
        if bank == "cuda":
            base ^= 0xA5A5A5A59E3779B9
        else:
            base = mix((base ^ (0xA5A5A5A5 * step)) + step)
        perm = list(range(N))
        for k in range(N - 1, 0, -1):
            r = mix(base + (N - k) * step) % (k + 1)
            perm[k], perm[r] = perm[r], perm[k]
        result.append(perm)
    raw = b"".join(struct.pack("<16H", *row) for row in result)
    check(sha256(raw).hexdigest() == ORDER_HASH[bank], "shuffle hypothesis changed")
    return result


def metric_rows(report, backend, profile, count, draws):
    b = report.backend
    storage = "float32" if profile == "mixed" else "float64"
    check(
        b.selected_backend == backend
        and b.is_gpu == (backend != "core")
        and b.effective_precision == profile
        and b.storage_dtype == b.interaction_arithmetic == storage
        and b.reduction_dtype == b.result_dtype == "float64",
        "precision or backend",
    )
    cfg = report.config
    check(
        cfg.random_seed == SEED
        and cfg.significance_top_n == count
        and cfg.permutation_tests == draws
        and cfg.permutation_p_threshold == 0.05
        and not report.stability
        and len(report.permutations) == (count if draws else 0),
        "unexpected significance plan",
    )
    scores = [None, None]
    for row in report.interactions:
        idx = identity(row)
        check(
            scores[idx] is None
            and row.precision_diagnostics_available
            and not row.source_nonfinite
            and row.interaction_overflow_rows == 0
            and set(row.metrics) == {"spearman"},
            "invalid metric row",
        )
        value = float(row.metrics["spearman"])
        check(-1 <= value <= 1, "invalid Spearman score")
        scores[idx] = value.hex()
    check(None not in scores, "incomplete family")
    return scores


def identity(row):
    check(
        row.family == "interaction"
        and row.combo in ((0,), (1,))
        and row.candidate_id == f"interaction:{row.combo[0]}",
        "descriptor",
    )
    return row.combo[0]


def public(report, draws):
    selected, p, hits = [], [], []
    for item in report.permutations:
        idx = identity(item)
        check(
            idx not in selected and set(item.p_values) == {"spearman"},
            "invalid permutation row",
        )
        selected.append(idx)
        q = float(item.p_values["spearman"])
        c = round(q * (draws + 1)) - 1
        check(0 <= c <= draws and q == (1 + c) / (1 + draws), "invalid corrected count")
        p.append(q.hex())
        hits.append(c)
    return dict(
        selected=selected, p=p, hits=hits, signal=report.decision.signal_detected
    )


def compare(record):
    """Test public prefixes against independent compiled score replays."""
    obs = [abs(float.fromhex(v)) for v in record["observed"]]
    maxima = [max(abs(float.fromhex(v)) for v in row) for row in record["replay"]]
    hit_ids = [[j for j, m in enumerate(maxima) if m >= cutoff] for cutoff in obs]
    agreed = record["ordinary"] == record["restored"] == record["observed"]
    ranking = sorted(range(2), key=lambda i: -obs[i])
    for size, data in record["public"].items():
        n = int(size)
        selected = ranking[: len(data["selected"])]
        hits = [sum(j < n for j in hit_ids[i]) for i in selected]
        p = [(1 + c) / (1 + n) for c in hits]
        agreed &= (
            data["selected"] == selected
            and data["hits"] == hits
            and data["p"] == [q.hex() for q in p]
            and data["signal"] is (min(p) <= 0.05)
        )
    return dict(replay_hits=hit_ids, public_replay_agree=agreed)


def run_profile(api, np, backend, profile):
    caps = api.backend_capabilities(backend, probe=True, precision=profile)
    check(
        caps.probe_performed and caps.selected_backend == backend, "backend capability"
    )
    bank = "cuda" if backend == "cuda" else "rust"
    schedule = orders(bank)
    dtype = np.float32 if profile == "mixed" else np.float64
    y = np.asarray([i not in Y for i in range(N)], dtype=dtype)

    def engine(draws, count):
        return api.GafimeEngine(
            api.EngineConfig(
                backend=backend,
                precision=profile,
                metric_names=("spearman",),
                permutation_tests=draws,
                significance_top_n=count,
                random_seed=SEED,
                permutation_p_threshold=0.05,
                num_repeats=1,
                budget=api.ComputeBudget(
                    max_comb_size=1,
                    max_combinations_per_k=2,
                    top_features_for_higher_k=0,
                    keep_in_vram=False,
                ),
            )
        )

    def run_case(name, cols):
        x = np.asarray([[i not in col for col in cols] for i in range(N)], dtype=dtype)
        count = 2 if name == "pair" else 1
        prefixes = (
            range(1, DRAWS + 1) if name in ("wide", "narrow", "miss") else (DRAWS,)
        )
        results, obs = {}, None
        for n in prefixes:
            report = engine(n, count).analyze(x, y)
            scores = metric_rows(report, backend, profile, count, n)
            check(obs is None or obs == scores, "observation changed across prefixes")
            obs = scores
            results[str(n)] = public(report, n)
        flags = api.CompileFlags(graph=False, export=False)
        handle = engine(0, count).compile(x, y, flags=flags)
        try:
            check(handle.flags == flags, "compile flags")

            def current():
                return metric_rows(handle.analyze(), backend, profile, count, 0)

            ordinary = current()
            replay = []
            for order in schedule:
                handle.update_target(y[order])
                replay.append(current())
            handle.update_target(y)
            restored = current()
        finally:
            handle.close()
        row = dict(
            x_sha256=sha256(x).hexdigest(),
            observed=obs,
            public=results,
            ordinary=ordinary,
            replay=replay,
            restored=restored,
        )
        row.update(compare(row))
        return row

    return dict(
        profile=profile,
        device=caps.device.value,
        permutation=caps.permutation_significance.value,
        schedule_hypothesis=bank,
        orders_sha256=ORDER_HASH[bank],
        y_sha256=sha256(y).hexdigest(),
        cases={k: run_case(k, v) for k, v in CASES.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("core", "cuda", "rocm"))
    parser.add_argument(
        "--source", required=True, help="Caller-supplied source commit label"
    )
    parser.add_argument(
        "--wheel", required=True, type=Path, help="Installed Core wheel archive"
    )
    parser.add_argument(
        "--payload-wheel", type=Path, help="Installed GPU wheel archive"
    )
    parser.add_argument(
        "--profile", choices=("mixed", "fp64"), help="Default runs both"
    )
    args = parser.parse_args()
    check(
        sys.platform == "linux" and sys.flags.isolated and sys.byteorder == "little",
        "use python -IB on little-endian Linux",
    )
    check(re.fullmatch("[0-9a-f]{40}", args.source), "full source revision required")
    check(
        (args.backend == "core") == (args.payload_wheel is None),
        "GPU wheel requirement",
    )
    check(
        not any(f"GAFIME_{k}_V1_LIB" in os.environ for k in ("CUDA", "ROCM", "METAL"))
        and os.environ.get("GAFIME_V1_BOUNDARY_MODULE")
        in (None, "", "gafime.gafime_py"),
        "use ordinary installed discovery",
    )
    import numpy as np
    import gafime
    from gafime import gafime_py

    extension = Path(gafime_py.__file__).resolve(strict=True)
    check(
        extension.parent == Path(gafime.__file__).resolve(strict=True).parent
        and gafime_py is sys.modules.get("gafime.gafime_py"),
        "Core module",
    )
    core = wheel_record(args.wheel, extension, "gafime")
    expected = {extension: core["binary_sha256"]}
    profiles = (args.profile,) if args.profile else ("mixed", "fp64")
    cases = [run_profile(gafime, np, args.backend, profile) for profile in profiles]
    payload = None
    if args.payload_wheel:
        name = f"GAFIME_{args.backend.upper()}_V1_LIB"
        path = Path(os.environ[name]).resolve(strict=True)
        payload = wheel_record(args.payload_wheel, path, "gafime_" + args.backend)
        expected[path] = payload["binary_sha256"]
    mapped(expected, Path("/proc/self/maps").read_text().splitlines())
    receipt = dict(
        source_label=args.source,
        backend=args.backend,
        python=sys.version.split()[0],
        numpy=np.__version__,
        runner=file_hash(Path(__file__)),
        core=core,
        payload=payload,
        n=N,
        seed=SEED,
        draws=DRAWS,
        threshold=0.05,
        metric="spearman",
        profiles=cases,
    )
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return (
        0
        if all(c["public_replay_agree"] for r in cases for c in r["cases"].values())
        else 2
    )


if __name__ == "__main__":
    sys.exit(main())
