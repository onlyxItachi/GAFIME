"""Replay installed FP64 reduction choices in a bounded binary fixture.

The simulations here predict bit patterns for one execution configuration.
The separate rational reference asks which decisions the ideal statistic gives.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from fractions import Fraction

from permutation_pearson_oracle import order

try:
    from math import fma
except ImportError:  # Python 3.11 and 3.12, finite test fixtures only

    def fma(x, y, acc):
        return float(Fraction(x) * Fraction(y) + Fraction(acc))


def tree_dot(x, y, threads, multiply_add=fma):
    lanes = [0.0] * threads
    for i, (a, b) in enumerate(zip(x, y, strict=True)):
        j = i % threads
        lanes[j] = multiply_add(a, b, lanes[j])
    while threads > 1:
        threads //= 2
        for i in range(threads):
            lanes[i] += lanes[i + threads]
    return lanes[0]


def fold(lanes):
    while len(lanes) > 1:
        stride = len(lanes) // 2
        lanes = [lanes[i] + lanes[i + stride] for i in range(stride)]
    return lanes[0]


def core(x, y, width=8):
    """Two alternating vector accumulators, rounded products, row-order tail."""
    n = len(x)
    stop = n - n % width
    lanes = [0.0] * (2 * width)
    for i in range(stop):
        lanes[i % (2 * width)] += x[i] * y[i]
    if width == 8:
        result = fold(lanes)
    elif width == 4:
        result = 0.0
        for j in range(4):
            result += lanes[j] + lanes[4 + j]
    else:
        raise ValueError("unsupported width")
    for i in range(stop, n):
        result += x[i] * y[i]
    return result


def rocm(x, y, fused=True):
    # Typed ROCm scorer in the public host-driven permutation loop.
    op = fma if fused else lambda a, b, c: a * b + c
    return tree_dot(x, y, 1 if len(x) <= 256 else 256, op)


def cuda(x, y):
    return tree_dot(x, y, 256)


def predict(n, draws, backend, rotated=False):
    if (
        type(n) is not int
        or type(draws) is not int
        or not 6 <= n <= 2048
        or not 1 <= draws <= 25
    ):
        raise ValueError("unsupported fixture")
    dot = {"core": core, "cuda": cuda, "rocm": rocm}[backend]
    k = n // 3
    x = [float(i == 0) - 1 / n for i in range(n)]
    y = [float(i < k) - k / n for i in range(n)]
    if rotated:
        y = y[1:] + y[:1]
    xx = dot(x, x)
    yy = dot(y, y)
    threshold = dot(x, y) / math.sqrt(xx * yy)
    bits = []
    ideal = []
    for j in range(draws):
        indices = order(n, j, cuda_native=backend == "cuda")
        z = [y[i] for i in indices]
        norm = yy if backend == "cuda" else dot(z, z)
        score = abs(dot(x, z) / math.sqrt(xx * norm))
        # k < n/2. Only the rows where the hot feature aligns with a
        # positive label can equal the observed absolute correlation.
        ideal.append("1" if z[0] > 0 else "0")
        bits.append("1" if score >= threshold else "0")
    hits = bits.count("1")
    p = (hits + 1) / (draws + 1)
    return (
        dict(r=threshold.hex(), hits=hits, p=p.hex(), signal=p <= 0.05),
        "".join(bits),
        "".join(ideal),
    )


def verify(receipt, runner):
    data = json.loads(receipt.read_text())
    if data["runner"] != hashlib.sha256(runner.read_bytes()).hexdigest():
        raise ValueError("wrong collection script")
    if set(data) != {
        "source",
        "python",
        "numpy",
        "libraries",
        "backend",
        "runner",
        "records",
    } or not re.fullmatch("[a-f0-9]{40}", data["source"]):
        raise ValueError("invalid source identity")
    if not all(re.fullmatch(r"\d+\.\d+\.\d+", data[k]) for k in ("python", "numpy")):
        raise ValueError("missing interpreter or NumPy version")
    backend = data["backend"]
    names = set(data["libraries"])
    if backend not in ("cuda", "rocm", "core"):
        raise ValueError("unexpected route")
    if backend != "core":
        expected_lib = f"libgafime_{backend}.so"
        if expected_lib not in names:
            raise ValueError("missing backend library")
        names.remove(expected_lib)
    abi = "".join(data["python"].split(".")[:2])
    if (
        len(names) != 1
        or names.pop() != f"gafime_py.cpython-{abi}-x86_64-linux-gnu.so"
        or not all(re.fullmatch("[a-f0-9]{64}", v) for v in data["libraries"].values())
    ):
        raise ValueError("missing installed objects")
    shapes = (9, 15, 20, 255, 256, 257, 511, 512, 513, 517, 1023, 1024, 1025)
    expected = {(n, 15) for n in shapes} | {(n, 25) for n in (9, 20, 511, 517)}
    for result in data["records"]:
        n = result["rows"]
        draws = result["draws"]
        if (
            type(n) is not int
            or type(draws) is not int
            or (n, draws) not in expected
            or any(type(value) is not bool for value in result["graphs"])
        ):
            raise ValueError("malformed fixture")
        keys = {"rows", "draws", "graphs", "observed", "rotated"}
        if draws == 25:
            keys.add("prefix")
        if set(result) != keys:
            raise ValueError("missing or extra fields")
        expected.remove((n, draws))
        if result["graphs"] != ([False] if backend == "core" else [False, True]):
            raise ValueError("missing replay mode")
        for rotated, label in enumerate(("observed", "rotated")):
            measured = result[label]
            model, bits, ideal = predict(n, draws, backend, bool(rotated))
            if (
                type(measured["hits"]) is not int
                or type(measured["signal"]) is not bool
                or model != measured
            ):
                raise ValueError((backend, n, draws, label, model, measured))
            if draws == 25 and not rotated and result.get("prefix") != bits:
                raise ValueError(
                    (backend, n, draws, "prefix", bits, result.get("prefix"))
                )
            hits = ideal.count("1")
            print(
                backend,
                n,
                draws,
                label,
                model["r"],
                model["hits"],
                hits,
                bits,
                ideal,
                sep=",",
            )
    if expected:
        raise ValueError(f"missing measurements {expected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="+", type=Path)
    print("backend,rows,draws,target,r,modeled_hits,ideal_hits,modeled_bits,ideal_bits")
    for path in parser.parse_args().receipts:
        verify(path, Path(__file__).with_name("check_installed_pearson_ties.py"))
