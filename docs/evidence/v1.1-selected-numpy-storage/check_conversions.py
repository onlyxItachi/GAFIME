"""Run each installed wheel under env/bin/python -IB and compare complete stdout."""
from hashlib import blake2b, sha256
import json
from pathlib import Path
import sys

import numpy as np
from gafime import v1_adapter as api


def check(ok, context):
    if not ok:
        raise AssertionError(context)


def fixtures(dtype):
    # Each row is a name, an eight-element vector and its rejection class.
    # A 32-bit rejection is based on input range, even when rounding back to max.
    for width in (2, 4, 8):
        dt = np.dtype(f"<f{width}")
        m = np.finfo(dt).max
        v = np.array([0, -0.0, m, -m, 0, np.inf, -np.inf, np.nan], dtype=dt)
        u = v.view(f"<u{width}")
        u[4] = 1
        u[-1] |= u.dtype.type(17)
        reject = 32 if width == 8 else 0
        yield f"limits{width}", v, reject
        yield f"swap{width}", v.astype(dt.newbyteorder(">")), reject
        fraction = np.arange(8, dtype=dt) / dt.type(3)
        yield f"fraction{width}", fraction, 0
        yield f"reversed-swap{width}", fraction.astype(dt.newbyteorder(">"))[::-1], 0
    z = np.linspace(-1, 1, 16, dtype=dtype)
    yield "stride", z[::2], 0
    z.flags.writeable = False
    yield "readonly", z[::-2], 0
    yield "zero", np.broadcast_to(z[:1], (8,)), 0
    odd = np.ndarray((8,), dtype=dtype, buffer=bytearray(65), offset=1)
    odd[:] = z[1::2]
    yield "unaligned", odd, 0
    for tag in ("i1", "u2", "i4", "i8", "u8", ">i4"):
        info = np.iinfo(tag)
        yield tag, np.array([info.min, info.max, 0, 1] * 2, dtype=tag), 0
    yield "bool", np.arange(8) % 3 == 0, 0
    maximum = float(np.finfo(np.float32).max)
    for tag, bound, reject in (
        ("at32", maximum, 0),
        ("below32", np.nextafter(maximum, 0.0), 0),
        ("above32", np.nextafter(maximum, np.inf), 32),
    ):
        yield tag, np.array([bound, -bound, np.nan, np.inf] * 2, dtype="<f8"), reject
    extended = np.longdouble
    yield "extended", np.arange(8, dtype=extended) / extended(9), 0
    if np.finfo(extended).maxexp > np.finfo(np.float64).maxexp:
        huge = extended(np.finfo(np.float64).max) * extended(2)
        yield "above64", np.array([huge, -huge, 0, 1] * 2, dtype=extended), 64


def state(a):
    return a.dtype.str, a.shape, a.strides, a.flags.writeable, a.tobytes(order="C")


def exercise(precision, dtype, case, inputs, resident):
    explicit = resident is None
    key = (precision, case, "target" if explicit else "cache" if resident else "direct")
    before = [state(a) for _, a, _ in inputs]
    error = None
    for label, _, reject in inputs:
        if reject and precision != "fp64":
            error = f"{label} contains a value outside fp32 range."
        elif reject == 64:
            error = f"{label} contains a value outside fp64 range (selected storage for precision='fp64')."
        if error:
            break
    y = inputs[-1][1]
    try:
        if explicit:
            value = api._coerce_target_storage(y, precision=precision)
        else:
            value = api._coerce_row_major_f32_for_cache(
                inputs[0][1], y, None, precision=precision, include_digests=resident
            )
    except ValueError as exc:
        check(type(exc) is ValueError and str(exc) == error, (key, error, repr(exc)))
        record = [type(exc).__name__, str(exc)]
    else:
        check(error is None, (key, error))
        if explicit:
            parts = [(value, api._numeric_storage_to_le_bytes(value, precision), None, None)]
        else:
            check((value.rows, value.cols, value.precision) == (*inputs[0][1].shape, precision), key)
            parts = [
                (value.features, value.feature_bytes(), value.feature_snapshot, value.feature_digest),
                (value.target, value.target_bytes(), value.target_snapshot, value.target_digest),
            ]
        record = []
        for (label, a, _), (result, raw, snapshot, fingerprint) in zip(inputs, parts, strict=True):
            expected = a.astype(dtype, order="C", copy=True).tobytes()
            check(result.shape == a.shape and result.dtype == dtype and result.flags.c_contiguous,
                  (key, label, "typed layout"))
            check(type(raw) is bytes and raw == result.tobytes() == expected, (key, label, "bytes"))
            if resident:
                h = blake2b(digest_size=16)
                h.update(precision.encode("ascii") + b"\0" + a.size.to_bytes(8, "little") + expected)
                check(snapshot is raw and fingerprint == h.digest(), (key, label, "digest"))
                check(not result.flags.writeable and not np.shares_memory(a, result), (key, label, "owner"))
            else:
                check(snapshot is None and fingerprint is None, (key, label, "unexpected cache"))
            record.append(sha256(raw).hexdigest())
    check(before == [state(a) for _, a, _ in inputs], (key, "input mutation"))
    return json.dumps([*key, *record], separators=(",", ":"))


def main():
    check(sys.flags.isolated and sys.dont_write_bytecode, "use -IB")
    check(Path(api.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), "installed adapter")
    lines = []
    for precision in ("fp32", "mixed", "fp64"):
        dtype = np.dtype("<f8" if precision == "fp64" else "<f4")
        exact = np.arange(8, dtype=dtype)
        for name, vector, reject in fixtures(dtype):
            varied, selected = (vector, reject), (exact, 0)
            lines.append(exercise(precision, dtype, name, [("y", *varied)], None))
            for side, (col, rx), (y, ry) in (
                ("X", varied, selected), ("y", selected, varied),
                ("both", varied, varied), ("contig", varied, varied)
            ):
                # Preserve the feature stride (including zero), independently of y.
                x = np.broadcast_to(col[:, None], (8, 2))
                if side == "contig":
                    x = np.empty((8, 2), dtype=col.dtype)
                    x[:, 0], x[:, 1] = col, col[::-1]
                pair = [("X", x, rx), ("y", y, ry)]
                for resident in (False, True):
                    lines.append(exercise(precision, dtype, f"{name}.{side}", pair, resident))
    print(*lines, sep="\n")
    print(json.dumps({"numpy": np.__version__, "cases": len(lines),
                      "sha256": sha256(("\n".join(lines) + "\n").encode()).hexdigest()}, sort_keys=True))


if __name__ == "__main__":
    main()
