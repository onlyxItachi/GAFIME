"""Installed MI maxT check. One process per backend, no timing.

Reanalyze independently shuffled targets with permutations off. These are
public scores, never observations of the internal null kernels. A mathematical
tie rounded below the observed cutoff is a result. Public/replay disagreement
exits 2. A failed score control exits 3. Invalid input or provenance fails
separately. The oracle and replay subcommands use only the standard library.
"""

import argparse
import ctypes
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import zipfile

N, SEED, DRAWS = 2049, 7, 20
WEIGHTS, SHIFTS = [65, 1, 1, 3, 58], [0, 4, 8, 9]
PROFILES = ("fp32", "mixed", "fp64")
BANK = {"core": "rust", "cuda": "cuda", "rocm": "rust"}
ORDER_HASH = {
    "cuda": "06331002bcb1d5ad3e076bfb176245f693ec2e005588a25f3a8d6a817ee03328",
    "rust": "274f7e72b2b4fe37c470c69e6d437adccb956b451b648897cad909a2f23cbc71",
}
FIXTURE = dict(
    n=N,
    seed=SEED,
    draws=DRAWS,
    bins=16,
    weights=WEIGHTS,
    extra=[0, 0],
    shifts=SHIFTS,
    metric="mutual_info",
    top=1,
    threshold=0.05,
)


# The installed package and mapping checks follow check_hidden_spearman.py.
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
            files == {n for n in names if n.startswith(package + "/") and n.endswith(".py")},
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
            device == (os.major(info.st_dev), os.minor(info.st_dev)) and int(parts[4]) == info.st_ino,
            "replaced GAFIME mapping",
        )
        seen.add(name)
    check(seen == set(expected), "missing GAFIME mapping")
    for path, value in expected.items():
        check(file_hash(path) == value, "changed executable")


@lru_cache(None)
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
    raw = b"".join(struct.pack("<2049H", *row) for row in result)
    check(sha256(raw).hexdigest() == ORDER_HASH[bank], "shuffle hypothesis changed")
    return result


def fixture():
    table = [[0] * 16 for _ in range(16)]
    for i in range(16):
        for offset, count in enumerate(WEIGHTS):
            table[i][(i + offset) % 16] = count
    table[0][0] += 1
    a, y = zip(*[(i, j) for i in range(16) for j in range(16) for _ in range(table[i][j])])
    check(
        sha256(bytes(a) + bytes(y)).hexdigest()
        == "6c58a55b29e12362d588d681c8d7d72e684678a77885103e0ff1d24c07d35d41",
        "fixture",
    )
    return a, y, table


A, Y, BASE = fixture()


def hidden(schedule, shift):
    return tuple((A[i] - shift) % 16 for i in schedule[0])


def histogram(x, y):
    counts = [[0] * 16 for _ in range(16)]
    for i, j in zip(x, y, strict=True):
        counts[i][j] += 1
    return counts


def strength(table):
    # N, occupied axes, marginal multisets, correction and normalizer are
    # common. Before clamping, compare exp(N * MI) by its integer numerator.
    for axis in (table, zip(*table)):
        check(sorted(map(sum, axis)) == [128] * 15 + [129], "changed marginals")
    return math.prod(k**k for row in table for k in row if k)


@lru_cache(None)
def tables(bank, shift):
    schedule = orders(bank)
    b = hidden(schedule, shift)
    targets = [Y] + [tuple(Y[i] for i in p) for p in schedule]
    pairs = [(histogram(A, y), histogram(b, y)) for y in targets]
    check(pairs[0][0] == BASE and pairs[1][1] == BASE[shift:] + BASE[:shift], "row rotation")
    cutoff = strength(BASE)
    # ln 2 > 1/2, so the resulting MI strictly exceeds 225/(2*N).
    marginal = (128**128) ** 15 * 129**129
    check(N**N * cutoff > (marginal**2 << 225), "clamped cutoff")
    check(strength(pairs[0][1]) < cutoff, "B wins the observation")
    hits = [
        (d, i) for d, pair in enumerate(pairs[1:]) for i, t in enumerate(pair) if strength(t) >= cutoff
    ]
    check(hits == [(0, 1)] and strength(pairs[1][1]) == cutoff, "expected one hidden tie")
    return pairs


def f32(x):
    return ctypes.c_float(x).value


@lru_cache(None)
def host_log(single):
    fun = getattr(ctypes.CDLL("libm.so.6"), "logf" if single else "log")
    dtype = ctypes.c_float if single else ctypes.c_double
    fun.argtypes, fun.restype = [dtype], dtype
    return fun


@lru_cache(None)
def libm_hash():
    host_log(True)
    paths = {
        Path(line.split(maxsplit=5)[5])
        for line in Path("/proc/self/maps").read_text().splitlines()
        if line.endswith("/libm.so.6") and "x" in line.split()[1]
    }
    check(len(paths) == 1, "expected one Linux libm")
    return file_hash(paths.pop())


def host_score(table, single, fixed):
    # Scalar row order. Round at each binary32 boundary. The positive
    # operands and small counts here permit binary64 staging of divisions.
    f, ln = (f32 if single else float), host_log(single)
    x, y = list(map(sum, table)), list(map(sum, zip(*table)))
    total = f(sum(x))
    value = 0.0
    for i, row in enumerate(table):
        for j, k in enumerate(row):
            if k:
                p = f(k / total)
                product = f(f(x[i] / total) * f(y[j] / total))
                value = f(value + f(p * ln(f(p / product))))
    corrected = max(0.0, f(value - f(225 / (2 * total))))
    return f(corrected / ln(16)) if fixed else corrected


@lru_cache(None)
def oracle(bank, shift, single, fixed):
    return [[host_score(t, single, fixed).hex() for t in pair] for pair in tables(bank, shift)]


def word(x, single):
    return int.from_bytes(struct.pack(">f" if single else ">d", x), "big")


def analyze(rows, single):
    check(len(rows) == DRAWS + 1 and all(len(r) == 2 for r in rows), "missing scores")
    values = [[float.fromhex(x) for x in row] for row in rows]
    check(
        all(
            x.hex() == raw and 0 <= x <= 3 and (not single or x == f32(x))
            for row, pair in zip(values, rows)
            for x, raw in zip(row, pair)
        ),
        "invalid MI",
    )
    cutoff = values[0][0]
    hits = [[d for d, pair in enumerate(values[1:]) if pair[i] >= cutoff] for i in range(2)]
    full = sorted(set(hits[0] + hits[1]))
    return dict(
        delta_ulp=word(values[1][1], single) - word(cutoff, single),
        hit_draws=hits,
        maxT_draws=full,
        mathematical_hits=[0],
        missed_count=int(0 not in full),
        missed_hits=sorted({0} - set(full)),
        extra_hits=sorted(set(full) - {0}),
    )


def payload_hash(data, profile):
    fmt = "d" if profile == "fp64" else "f"
    return sha256(struct.pack(f"<{len(data)}{fmt}", *data)).hexdigest()


def summary(case, profile, backend, fixed, shift):
    single = profile == "fp32"
    f = f32 if single else float
    rows = [case["ordinary"]] + case["replay"]
    actual = analyze(rows, single)
    host = oracle(BANK[backend], shift, single, fixed)
    host_deltas = [
        abs(float.fromhex(a) - float.fromhex(b)) for row, ref in zip(rows, host) for a, b in zip(row, ref)
    ]
    # GPU reductions and logarithms may differ. This coarse check only guards
    # the measurement scale. Never apply a tolerance to a hit or a p-value.
    exact_words = rows == host
    control = exact_words if backend == "core" else max(host_deltas) < (5e-5 if single else 1e-12)
    control &= not actual["extra_hits"] and not actual["hit_draws"][0]
    control &= shift != 0 or actual["delta_ulp"] == 0
    agreed = case["ordinary"] == case["restored"]
    check(set(case["public"]) == {"1", str(DRAWS)}, "missing prefix")
    for prefix, data in case["public"].items():
        n = int(prefix)
        c = sum(d < n for d in actual["maxT_draws"])
        p = f((1 + c) / (1 + n))
        agreed &= (
            data["observed"] == case["ordinary"]
            and data["selected"] == 0
            and data["hits"] == c
            and data["p"] == p.hex()
            and data["signal"] is (p <= f(0.05))
        )
    return dict(
        **actual,
        host_delta_ulp=analyze(host, single)["delta_ulp"],
        host_words_sha256=sha256(json.dumps(host).encode()).hexdigest(),
        host_words_equal=exact_words,
        max_host_error=max(host_deltas).hex(),
        score_control=control,
        public_replay_agree=agreed,
    )


def identity(item):
    check(
        item.family == "interaction"
        and item.combo in ((0,), (1,))
        and item.candidate_id == f"interaction:{item.combo[0]}",
        "candidate identity",
    )
    return item.combo[0]


def scores(report, config):
    backend = report.backend
    storage = "float64" if config.precision == "fp64" else "float32"
    result = "float32" if config.precision == "fp32" else "float64"
    check(
        backend.selected_backend == config.backend
        and backend.is_gpu == (config.backend != "core")
        and backend.effective_precision == config.precision
        and backend.storage_dtype == backend.interaction_arithmetic == storage
        and backend.reduction_dtype == backend.result_dtype == result,
        "route",
    )
    cfg = report.config
    check(
        cfg.random_seed == SEED
        and cfg.significance_top_n == 1
        and cfg.permutation_tests == config.permutation_tests
        and cfg.mi_bins == 16
        and cfg.mi_approximate == config.mi_approximate
        and cfg.permutation_p_threshold == 0.05
        and cfg.num_repeats == 1
        and not report.stability
        and len(report.permutations) == int(bool(cfg.permutation_tests)),
        "unexpected configuration",
    )
    row = [None, None]
    for item in report.interactions:
        i = identity(item)
        check(
            row[i] is None
            and item.precision_diagnostics_available
            and not item.source_nonfinite
            and item.interaction_overflow_rows == 0
            and set(item.metrics) == {"mutual_info"},
            "invalid MI row",
        )
        row[i] = float(item.metrics["mutual_info"]).hex()
    check(None not in row, "incomplete family")
    return row


def run_route(api, np, backend, profile, fixed):
    caps = api.backend_capabilities(
        backend, probe=True, precision=profile, mi_bins=16, mi_approximate=fixed
    )
    estimator = "fixed_equal_width_adaptive_template" if fixed else "adaptive_quantile"
    check(
        caps.probe_performed
        and caps.selected_backend == backend
        and caps.mi_estimator.value == estimator,
        "probe",
    )
    schedule = orders(BANK[backend])
    dtype = np.float64 if profile == "fp64" else np.float32
    y = np.asarray(Y, dtype=dtype)
    budget = api.ComputeBudget(
        max_comb_size=1, max_combinations_per_k=2, top_features_for_higher_k=0, keep_in_vram=False
    )
    engines = {
        n: api.GafimeEngine(
            api.EngineConfig(
                backend=backend,
                precision=profile,
                metric_names=("mutual_info",),
                mi_bins=16,
                mi_approximate=fixed,
                random_seed=SEED,
                permutation_tests=n,
                significance_top_n=1,
                num_repeats=1,
                permutation_p_threshold=0.05,
                budget=budget,
            )
        )
        for n in (0, 1, DRAWS)
    }
    flags = api.CompileFlags(graph=False, export=False)
    result = {}
    for shift in SHIFTS:
        x = np.asarray(list(zip(A, hidden(schedule, shift))), dtype=dtype)
        case = dict(x_sha256=sha256(x).hexdigest(), public={})
        for n in (1, DRAWS):
            report = engines[n].analyze(x, y)
            observed = scores(report, engines[n].config)
            (item,) = report.permutations
            check(set(item.p_values) == {"mutual_info"}, "permutation metric")
            q = float(item.p_values["mutual_info"])
            case["public"][str(n)] = dict(
                observed=observed,
                selected=identity(item),
                p=q.hex(),
                hits=round(q * (n + 1)) - 1,
                signal=report.decision.signal_detected,
            )
        handle = engines[0].compile(x, y, flags=flags)
        try:
            check(handle.flags == flags, "compile flags")
            case["ordinary"] = scores(handle.analyze(), engines[0].config)
            case["replay"] = []
            for p in schedule:
                handle.update_target(y[p])
                case["replay"].append(scores(handle.analyze(), engines[0].config))
            handle.update_target(y)
            case["restored"] = scores(handle.analyze(), engines[0].config)
        finally:
            handle.close()
        check(sha256(x).hexdigest() == case["x_sha256"], "changed X")
        case["summary"] = summary(case, profile, backend, fixed, shift)
        result[str(shift)] = case
    return dict(
        profile=profile,
        fixed=fixed,
        device=caps.device.value,
        estimator=estimator,
        permutation=caps.permutation_significance.value,
        y_sha256=sha256(y).hexdigest(),
        cases=result,
    )


def routes(backend):
    return [(p, f) for p in PROFILES for f in ((False, True) if backend == "core" else (True,))]


def run(args):
    check((args.backend == "core") == (args.payload_wheel is None), "GPU wheel requirement")
    check(re.fullmatch("[0-9a-f]{40}", args.source), "full source revision required")
    check(
        not any(f"GAFIME_{k}_V1_LIB" in os.environ for k in ("CUDA", "ROCM", "METAL"))
        and os.environ.get("GAFIME_V1_BOUNDARY_MODULE") in (None, "", "gafime.gafime_py"),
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
    profiles = [run_route(gafime, np, args.backend, p, f) for p, f in routes(args.backend)]
    payload = None
    if args.payload_wheel:
        path = Path(os.environ[f"GAFIME_{args.backend.upper()}_V1_LIB"]).resolve(strict=True)
        payload = wheel_record(args.payload_wheel, path, "gafime_" + args.backend)
        expected[path] = payload["binary_sha256"]
    mapped(expected, Path("/proc/self/maps").read_text().splitlines())
    bank = BANK[args.backend]
    return dict(
        schema="mi-hidden-v1",
        source_label=args.source,
        backend=args.backend,
        python=sys.version.split()[0],
        numpy=np.__version__,
        machine=os.uname().machine,
        libm_sha256=libm_hash(),
        runner=file_hash(Path(__file__)),
        fixture=FIXTURE,
        core=core,
        payload=payload,
        schedule_hypothesis=bank,
        orders_sha256=ORDER_HASH[bank],
        profiles=profiles,
    )


def verify(data, source):
    backend = data["backend"]
    bank = BANK[backend]
    check(
        data["schema"] == "mi-hidden-v1"
        and data["fixture"] == FIXTURE
        and re.fullmatch("[0-9a-f]{40}", data["source_label"])
        and (source is None or data["source_label"] == source)
        and data["runner"] == file_hash(Path(__file__))
        and data["libm_sha256"] == libm_hash()
        and data["machine"] == os.uname().machine
        and data["schedule_hypothesis"] == bank
        and data["orders_sha256"] == ORDER_HASH[bank],
        "source, runner, libm, architecture or schedule mismatch",
    )
    check((backend == "core") == (data["payload"] is None), "payload mismatch")
    for wheel in [data["core"]] + ([] if backend == "core" else [data["payload"]]):
        check(
            wheel["wheel"].endswith(".whl")
            and wheel["binary"].endswith(".so")
            and all(re.fullmatch("[0-9a-f]{64}", wheel[k]) for k in ("wheel_sha256", "binary_sha256")),
            "missing artifact identities",
        )
    schedule = orders(bank)
    check([(r["profile"], r["fixed"]) for r in data["profiles"]] == routes(backend), "coverage")
    status = 0
    for route in data["profiles"]:
        p, fixed = route["profile"], route["fixed"]
        check(
            route["estimator"]
            == ("fixed_equal_width_adaptive_template" if fixed else "adaptive_quantile"),
            "estimator",
        )
        device, placement = route["device"], route["permutation"]
        if backend == "core":
            check(
                device is None and placement == {"placement": "gafime_cpu", "mode": "family_wise_maxT"},
                "CPU placement",
            )
        else:
            mode = "native_fixed_plan_abi_or_ranked_replay" if backend == "cuda" else "ranked_replay"
            check(
                device["name"]
                and device["device_id"] == 0
                and placement["placement"] == backend
                and placement["static_family"] == mode,
                "GPU capabilities",
            )
        check(
            route["y_sha256"] == payload_hash(Y, p) and set(route["cases"]) == set(map(str, SHIFTS)),
            "target or shifts",
        )
        for shift in SHIFTS:
            case = route["cases"][str(shift)]
            x = [v for row in zip(A, hidden(schedule, shift)) for v in row]
            check(case["x_sha256"] == payload_hash(x, p), "feature data")
            out = summary(case, p, backend, fixed, shift)
            check(out == case["summary"], "damaged summary")
            if not out["public_replay_agree"]:
                status = 2
            elif not out["score_control"] and not status:
                status = 3
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="backend", required=True)
    for backend in BANK:
        sub = modes.add_parser(backend)
        sub.add_argument("--source", required=True, help="build record's full source label")
        sub.add_argument("--wheel", required=True, type=Path, help="installed Core wheel archive")
        sub.add_argument("--payload-wheel", type=Path, help="installed GPU wheel archive")
    modes.add_parser("oracle")
    sub = modes.add_parser("replay")
    sub.add_argument("files", type=Path, nargs="+")
    sub.add_argument("--source", help="expected full build source label")
    args = parser.parse_args()
    check(
        sys.platform == "linux" and sys.flags.isolated and sys.byteorder == "little",
        "use python -IB on little-endian Linux",
    )
    status = 0
    if args.backend == "oracle":
        result = dict(libm_sha256=libm_hash(), fixture=FIXTURE, orders=ORDER_HASH, models=[])
        for bank in ORDER_HASH:
            for fixed in (False, True) if bank == "rust" else (True,):
                for single in (False, True):
                    for j in SHIFTS:
                        rows = oracle(bank, j, single, fixed)
                        result["models"].append(
                            dict(
                                bank=bank,
                                single=single,
                                fixed=fixed,
                                shift=j,
                                observed=rows[0],
                                draw_zero=rows[1],
                                **analyze(rows, single),
                            )
                        )
    elif args.backend == "replay":
        result = []
        for path in args.files:
            data = json.loads(path.read_bytes())
            code = verify(data, args.source)
            if code and (not status or code == 2):
                status = code
            result.append(
                dict(
                    sha256=file_hash(path),
                    backend=data["backend"],
                    source_label=data["source_label"],
                    status=code,
                    routes=[
                        dict(
                            profile=r["profile"],
                            fixed=r["fixed"],
                            delta_ulp=[r["cases"][str(s)]["summary"]["delta_ulp"] for s in SHIFTS],
                            missed=[s for s in SHIFTS if r["cases"][str(s)]["summary"]["missed_hits"]],
                        )
                        for r in data["profiles"]
                    ],
                )
            )
    else:
        result = run(args)
        status = verify(result, args.source)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return status


if __name__ == "__main__":
    sys.exit(main())
