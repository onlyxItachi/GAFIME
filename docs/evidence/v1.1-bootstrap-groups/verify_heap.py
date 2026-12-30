"""Replay the recorded allocation events. Requires Python 3.11+ and its stdlib."""
from hashlib import sha256
import json
import lzma
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory


def require(ok, why):
    if not ok:
        raise ValueError(why)


def replay():
    root = Path(__file__).resolve().parent
    payload = (root / "heap.json.xz").read_bytes()
    require(sha256(payload).hexdigest() == "1df79cc171712bd071b2a78439619050da2d15532d720bd04e664a42834fcf4c", "heap archive")
    data = json.loads(lzma.decompress(payload))
    require(set(data) == {"A", "C"}, "allocation arms")
    for suffix, wanted in (
        ("py", "d038584b91bc92a0f575cf2b36c7e117e1c22528186f04c6537d9a16f3334f33"),
        ("rs", "ac753a96329d0bd4d6a5b544f131ba3bdb558e9bd379b75424954699f69f7f54"),
    ):
        source = (root / ("bytes82." + suffix)).read_bytes()
        require(sha256(source).hexdigest() == wanted, suffix)
    code = runpy.run_path(str(root / "bytes82.py"))
    with TemporaryDirectory() as scratch:
        base = Path(scratch)
        names = {"build82.json", *("trace82-" + p + ".json" for p in code["PROFILES"])}
        for arm in ("A", "C"):
            (base / arm).mkdir()
            require(set(data[arm]) == names, arm)
            for name in names:
                (base / arm / name).write_bytes(data[arm][name].encode("ascii"))
        summary = base / "summary.json"
        code["compare"](base / "A", base / "C", code["PROFILES"], summary)
        raw = summary.read_bytes()
        require(sha256(raw).hexdigest() == "b379ee4c90b351d47328a0eb913e23845a72490208f31d437941cb6c1061eeb2", "reconstructed summary")
        cells = json.loads(raw)["cells"]
        for field in ("peak", "requested"):
            differences = [pair["C"][field] - pair["A"][field]
                           for cases in cells.values() for pair in cases.values()]
            require(len(differences) == 66, field)
            print(field, "lower, equal, higher:", sum(d < 0 for d in differences),
                  differences.count(0), sum(d > 0 for d in differences))


if __name__ == "__main__":
    replay()
