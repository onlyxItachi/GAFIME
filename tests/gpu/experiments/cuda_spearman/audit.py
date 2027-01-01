"""Offline verification of the compact CUDA Spearman records. No GPU required."""
import csv
from decimal import localcontext
from hashlib import sha256
from itertools import product
import json
import lzma
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3] / "docs/evidence/v1.1-cuda-spearman"
PINS = {
    "full": "92d9c398717f905a80043280ae24ca187b0d5693771bea6cd5df505f5cb1e6d3",
    "panel": "4ba2305a5c0b1f7b411396a23d82706b42ea15191f44ee4b4e865915dc2c682a",
    "smoke": "a8e849df8ada8a4004ab2410cbb2cec66b8ab4b0fb5be7acab8eacca30ea0c49",
    "runs": "2f358366f853daf56e1b727735329960cfd3ce0c2c99dbed6fc3873c1e1f23b0",
}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def digest(raw):
    return sha256(raw).hexdigest()


def recorded(name):
    ext = ".json.xz" if name == "runs" else ".csv.xz"
    data = (DATA / (name + ext)).read_bytes()
    require(digest(data) == PINS[name], name)
    return lzma.decompress(data)


def useful_digits(v, n, col, narrow):
    bits = 32 if narrow else 64
    sign = 1 << (bits - 1)
    common, union = 2 * sign - 1, 0
    for value in v["values"](n, col, narrow):
        word = v["word"](value, narrow) if value else 0
        key = (word ^ (2 * sign - 1)) if word & sign else word ^ sign
        union |= key
        common &= key
    return sum(bool((union ^ common) & (15 << i)) for i in range(0, bits, 4))


def scores(v, hashes):
    with localcontext() as ctx:
        ctx.prec = 70
        for mode in v["MODES"]:
            data = recorded(mode)
            hashes[mode] = digest(data)
            result = v["verify"](csv.reader(data.decode("ascii").splitlines(), strict=True))
            require(result["header"][2] == mode and result["checks_ok"], mode)
            if mode == "full":
                require(result["score_words"] == 42336, "score count")
                for p, r in result["profiles"].items():
                    print(p, "absolute order", r["absolute"], "sign events", r["events"])
    for narrow in (True, False):
        counts = {n: sum(useful_digits(v, n, j, narrow) for j in v["ORDER"]) for n in v["SIZES"]}
        padded = {n: max(512, 1 << (n-1).bit_length()) for n in counts}
        print("storage", 32 if narrow else 64, "digit passes per target",
              sum(counts.values()), "in complete buckets", sum(c for n, c in counts.items() if padded[n] == n),
              "padded item visits", sum(c * padded[n] for n, c in counts.items()))


def launch_table(build, mode):
    ledger = build["ledger"]
    expected = product((1, 2, 3), (2, 4, 8, 16), ("scan", "radix"))
    rows = list(csv.reader(build["cta"].splitlines()))
    require(rows[-1] == ["PASS"] and rows[0][2] == "resources" and len(ledger) == 48, mode)
    for (p, k, arm), row in zip(expected, rows[1:-1], strict=True):
        require(row[:4] == ["cta", str(p), arm, str(k * 256)], "bucket")
        regs, shared, local, blocks = map(int, row[4:])
        require(0 < blocks <= 6 and local == 0, (mode, row))
        for audit in (0, 1):
            values = ledger[f"{p}.{int(arm == 'radix')}.{k}.{audit}"]
            require(values[1] == values[3] == 0 and 0 < values[2] <= 32768, "launch budget")
            if audit == 0:
                require(values == [regs, 0, shared, local], "linked attributes")


def sanitized(receipts, hashes, extended):
    modes = ("smoke", "panel") if extended else ("smoke",)
    tests = product(modes, ("memcheck", "synccheck", "racecheck"))
    for (mode, tool), (case, flags, output, h) in zip(tests, receipts, strict=True):
        require((mode, hashes[mode]) == (case, h), "sanitizer inputs")
        args = ["--tool", tool, "--error-exitcode", "77", "--log-file", "sanitizer.log"]
        end = "ERROR SUMMARY: 0 errors"
        if tool == "racecheck":
            args += ["--racecheck-num-workers", "2", "--kernel-name", "kns=ELNS_3ArmE1ELj"]
            end = "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
        require(flags == args and output.splitlines() == ["========= COMPUTE-SANITIZER", "========= " + end], tool)


def counts(c, item, mode):
    same, radix = {}, []
    for group in ("instructions", "shared"):
        shared = group == "shared"
        metrics = [c["WARPS"], *(c["SHARED"] if shared else (c["THREADS"],))]
        require(len(item[group]) == (3 if mode == "base" else 1 + shared), (mode, group))
        for capture in item[group]:
            require(capture["metrics"] == metrics, group)
            for i, (cell, row) in enumerate(zip(c["cells"](), capture["data"], strict=True)):
                require(row[:3] == list(cell[:3]) and len(row) == 3 + len(metrics), cell)
                for m, x in zip(metrics, row[3:], strict=True):
                    require(type(x) is int and x >= 0, m)
                    if "wavefronts" not in m:
                        require(same.setdefault((i, m), x) == x, (mode, m, i))
    for row in item["shared"][0]["data"]:
        if row[2] == "radix":
            radix.append(row)
    print(mode, "radix totals (warp instructions, load and store conflicts)",
          [sum(row[j] for row in radix) for j in (3, 4, 5)], "mixed 4096", radix[-2][3:6])


def main():
    source = json.loads(recorded("runs"))
    ctx, runs = source["context"], source["runs"]
    require(ctx["source"] == "7de1fb7998be47b293eb717a0f56fc46b7976037"
            and ctx["tree"] == "8fd509e1800fc89a93a3d9ca1e92b72838d04656", "source")
    for name, h in ctx["driver"].items():
        require(Path(name).name == name and digest((HERE / name).read_bytes()) == h, name)
    v, c, layout = (runpy.run_path(str(HERE / name)) for name in ("verify.py", "counters.py", "layout.py"))
    require(set(runs) == {"base", *layout["FLAGS"]}, "arms")
    hashes = {}
    scores(v, hashes)
    base = (HERE / "device.cuh").read_bytes()
    for mode, item in runs.items():
        code = base if mode == "base" else layout["apply"](base, mode)
        binary = item["cuda"]
        require(digest(code) == binary["header"] and binary["words"] == hashes["full"], mode)
        launch_table(binary, mode)
        sanitized(item["sanitizer"], hashes, mode in ("joint", "base"))
        counts(c, item, mode)
    print("PASS retained records only")


if __name__ == "__main__":
    main()
