"""Replay the packed MI96 records. No GAFIME install or GPU is needed."""
import argparse
from hashlib import sha256
import io
import json
import lzma
import math
from pathlib import Path
import runpy
import struct


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KIT = ROOT / "tests/gpu/experiments/rocm_mi96"


def need(condition, what):
    if not condition:
        raise ValueError(what)


def check_layout(receipt, data):
    graph = runpy.run_path(str(KIT / "packed_mi_dispatch.py"))["expected"]
    traces = data["dispatch"]
    direct = traces["direct"]
    need(sha256(("\n".join(direct) + "\n").encode()).hexdigest() ==
         receipt["dispatch_sha256"], "direct")
    need(len({x["exports"] for x in receipt["build"].values()}) == 1, "exports")
    for mask, item in receipt["comparisons"].items():
        need(mask in ("1", "3"), mask)
        need(item["before"]["n"] == item["off"]["n"] == 256 and item["on"]["n"] == 258,
             "kernel inventory")
        need(item["before"]["text"] == item["off"]["text"], "ordinary .text")
        for arm in ("on", "off"):
            need(item[arm]["changed"] == {}, "ordinary kernel changes")
            tag = mask + ("packed" if arm == "on" else "stock")
            expected = list(graph(tag[1:], direct))
            need(traces[tag] == expected and len(expected) == 401, tag)
            need(expected.count("HIT launch") == 39, "graph launches")
            for arity in (1, 2):
                need(expected.count(f"HIT packed.k{arity}") == (32 if arm == "on" else 0),
                     "packed dispatch")
            raw = dict(data["installed"], lib=item[arm]["dso"])
            need(sha256((encode(raw) + "\n").encode()).hexdigest() ==
                 receipt["python_stdout_sha256"][mask + arm], "installed stdout")
        device, *lines = receipt["metrics"][mask]
        need(device == "device,AMD Radeon 890M Graphics,gfx1150,8,32,71726434,71726434", device)
        for i, row in enumerate(lines[:4]):
            prefix, name, arity, lds, registers, local, blocks = row.split(",")
            need((prefix, name, int(arity)) ==
                 ("resource", ("dense", "packed")[i % 2], i // 2 + 1), "attribute order")
            kernel = item["on"]["kernels"][name + arity]
            need((int(lds), int(registers), int(local)) ==
                 (kernel["group"], kernel["vgpr"], kernel["private"]), "resource binding")
            need(kernel["wavefront"] == 32 and
                 kernel["vgpr_spill"] == kernel["sgpr_spill"] == int(local) == 0, row)
            need(int(blocks) == (6 if i % 2 else {"1": 2, "3": 3}[mask]), "occupancy model")
        tied = "3fefffd6f8e50687"
        for arity in (1, 2):
            need(lines[3 + arity] == f"tie,{arity},73744,{tied},{tied}", "tie")
        need(lines[6] == f"wave_first_host,3fefffd6f8e50688,{tied}", "alternate grouping")
        need(lines[-1] == "PASS", "direct comparison")
    need(receipt["metrics"]["1"][5:] == receipt["metrics"]["3"][5:], "cross-mask words")
    saved = receipt["ledger"]
    need(saved[0] == "DEVICE,gfx1150,32" and saved[-1] == "PASS,18,6", "count census")
    accepted = [row for row in saved if row.startswith("OK,")]
    need(len(accepted) == 18 and sum(int(s.split(",")[3]) for s in accepted) == 190771112,
         "retained rows")
    for arity in (1, 2):
        for case in ("max_keys,33554431,511,512", "both,131071,1,1", "split,131071,1,2"):
            need(f"OK,{arity},{case}" in saved, case)


def check_cases(data, regenerate):
    reader = runpy.run_path(str(KIT / "installed.py"))
    cases = data["cases"]
    need([tuple(c["config"]) for c in cases] == list(reader["grid"]()), "case inventory")
    refs = votes = estimates = 0
    errors = {}
    for c in cases:
        profile, n, pattern, cap, draws, repeats = c["config"]
        digit = "f" if profile == "fp32" else "d"
        tol = 3e-7 if digit == "f" else 2e-15
        if regenerate:
            import numpy as np

            x, *targets = reader["inputs"](n, pattern, np.float32 if profile != "fp64" else np.float64)
            need([sha256(a).hexdigest() for a in (x, *targets)] == c["inputs"], "input hashes")
        need(len(c["evidence"]) == 2, "targets")
        for j, e in enumerate(c["evidence"]):
            snapshot = e["snapshot"]
            combos = snapshot["combos"]
            need(len(e["reference"]) == len(combos) == 14, "census")
            need(len({tuple(sorted(p)) for p in combos}) == 14, "candidate identities")
            need(bool(snapshot["permutations"]) == bool(draws) and
                 bool(snapshot["stability"]) == (repeats > 1), "statistical controls")
            votes += len(snapshot["permutations"])
            estimates += len(snapshot["stability"])
            scores = struct.unpack("<28" + digit, bytes.fromhex(snapshot["values"]))[1::2]
            for combo, mi, ref in zip(combos, scores, e["reference"], strict=True):
                delta = abs(mi - ref["value"])
                need(math.isfinite(mi) and ref["delta"] == delta <= tol, "MI comparison")
                if regenerate:
                    signal = np.prod(x[:, combo], axis=1, dtype=x.dtype)
                    rebuilt = reader["independent"](signal, targets[j], cap)
                    need(all(rebuilt[k] == ref[k] for k in
                             ("counts", "axes", "largest", "nonzero", "bins")), "counts")
                    need(abs(mi - rebuilt["value"]) <= tol, "MI reference")
                refs += 1
                errors[profile] = max(errors.get(profile, 0), delta)
    need((refs, votes, estimates) == (672, 12, 6), "reference inventory")
    print("Per arm", len(cases), "cases,", refs, "scores, max differences", errors)


def encode(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", action="store_true", help="regenerate counts with NumPy")
    parser.add_argument("--sources", action="store_true", help="check the recorded source revision")
    args = parser.parse_args()
    raw = (HERE / "capture.json.xz").read_bytes()
    need(sha256(raw).hexdigest() == "5644f450c429ac3c25217d91e5c5f2ded1808c71d54c15b07edd092c2c775db3", "capture hash")
    linked = (HERE / "linked.json").read_bytes()
    need(sha256(linked).hexdigest() == "86e6d9a44358f9aff20bddf8e995ba879026fa31466143a518ba96989882d8af", "receipt hash")
    with lzma.LZMAFile(io.BytesIO(raw)) as z:
        payload = z.read(512 * 1024)
    need(len(payload) < 512 * 1024, "size")
    data, receipt = json.loads(payload), json.loads(linked)
    for name, h in receipt["inputs"].items():
        if args.sources or "/" not in name:
            path = ROOT / name if "/" in name else KIT / name
            need(sha256(path.read_bytes()).hexdigest() == h, name)
    need(data["installed"]["runner"] == receipt["inputs"]["installed.py"], "wheel driver")
    check_layout(receipt, data)
    check_cases(data["installed"], args.counts)
    print("Dispatch, linked reports and counts ledger verified")


if __name__ == "__main__":
    main()
