"""Apply independent negative controls to in-memory copies of the sealed data."""

from copy import deepcopy
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
R = runpy.run_path(str(ROOT / "replay.py"))


def reject(label, function, *args):
    try:
        function(*args)
    except ValueError as exc:
        if str(exc) != label:
            raise
        return 1
    raise AssertionError("accepted alteration for " + label)


def change(data, key, slots):
    lines = data.decode("ascii").splitlines()
    (index,) = [i for i, v in enumerate(lines) if v.startswith(key + " ")]
    parts = lines[index].split()
    for slot, value in slots.items():
        old = int(parts[4 + slot], 16)
        new = old ^ 1 if value is None else value
        if old == new:
            raise AssertionError("ineffective control")
        parts[4 + slot] = f"{new:x}"
    lines[index] = " ".join(parts)
    return ("\n".join(lines) + "\n").encode("ascii")


def main():
    pin, streams, header = R["read"]()
    R["verify"](pin, streams)
    packed = (ROOT / "records.xz").read_bytes()
    count = reject("single bounded XZ stream", R["unpack"], packed + packed)
    count += reject("single bounded XZ stream", R["unpack"], packed[:-1])
    count += reject("client source", R["verify_identity"], pin, streams, "0" * 64)

    for be in R["ARMS"]:
        raw = streams[be]["main"]
        other = deepcopy(pin)
        block = other["payloads"][be]
        block["arms"].reverse()
        count += reject("build order", R["verify_identity"], other, streams, header)
        block["arms"].reverse()
        block["arms"][1]["build_files"]["args"] = "0" * 64
        count += reject("original proof", R["verify_identity"], other, streams, header)
        copy = deepcopy(streams)
        copy[be]["SW1"] = raw[:-1]
        count += reject("raw digest", R["verify_identity"], pin, copy, header)
        # Bypass the outer checksum layer to exercise the numerical gates.
        count += reject("record count", R["check_raw"], be, raw.split(b"\n", 1)[1])
        count += reject(
            "order OBS 0 0 0", R["check_raw"], be, raw.replace(b"OBS", b"END", 1)
        )
        for key, slots, failure in (
            ("OBS 0 1 0", {1: 0x80000000}, "expected +0"),
            ("SOLO 0 0 0", {1: None}, "resident mismatch"),
            ("OBS 1 0 0", {3: None}, "MI slots"),
            ("OBS 1 6 0", {2: None}, "ABA"),
            ("BADLEN 1 2 0", {6: None}, "resident mismatch"),
            ("BADIDX 1 1 1", {0: 0}, "error output"),
            ("GATHER 1 0 3", {16: None}, "hidden winner"),
            ("END 2 5 0", {9: None}, "resident mismatch"),
            ("SHUFFLE 2 0 1", {4: 0x7FF0000000000000}, "nonfinite"),
            ("OBS 3 0 0", {2: 1 << 64}, "word range"),
            # Dropping the hidden tied winner would give 1/4 instead of 1/2.
            ("GE 1 0 3", {0: 0x3E800000}, "tails"),
            ("GG 1 0 3", {1: 0x3E800000}, "tails"),
            ("IG 1 0 2", {1: None}, "tails"),
            ("XE 2 3 3", {2: None}, "tails"),
            ("PIE 1 9 1", {3: None}, "tails"),
            ("PXG 3 9 7", {7: None}, "tails"),
        ):
            count += reject(
                failure + " " + key, R["check_raw"], be, change(raw, key, slots)
            )
        count += reject(
            "host oracle DOT 1 9 0 slot 0",
            R["check_raw"],
            be,
            change(raw, "DOT 1 9 0", {0: 0}),
        )
    # Substituting the actual typed final prefix changes five legacy tails.
    data = streams["cuda"]["main"]

    def final(profile):
        return next(
            line
            for line in data.splitlines()
            if line.startswith(b"PXG " + profile + b" 9 7 ")
        )

    wrong = data.replace(final(b"0"), final(b"1").replace(b"PXG 1 ", b"PXG 0 "))
    count += reject("tails PXG 0 9 7", R["check_raw"], "cuda", wrong)
    a, b = [R["check_raw"](be, streams[be]["main"])[1] for be in R["ARMS"]]
    b["IG", 1, 0, 1][0] ^= 1
    count += reject("typed p-values", R["compare"], a, b)
    print(count, "altered records or inputs rejected.")


if __name__ == "__main__":
    main()
