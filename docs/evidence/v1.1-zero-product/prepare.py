"""Prepare a fresh worker directory with the two original wheel-binding checks."""

from hashlib import sha256
import os
from pathlib import Path
import sys
from zipfile import ZipFile


def installed(wheel):
    from gafime import gafime_py

    native = Path(gafime_py.__file__).resolve()
    if not sys.flags.isolated or not native.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("use python -I with an installed wheel")
    with ZipFile(wheel) as archive:
        if archive.read(f"gafime/{native.name}") != native.read_bytes():
            raise RuntimeError("extension differs from wheel")
        for name in archive.namelist():
            if name.startswith("gafime/") and name.endswith(".py"):
                if archive.read(name) != (native.parent.parent / name).read_bytes():
                    raise RuntimeError(f"installed {name} differs from wheel")
    return native


def check_mappings(native, payload):
    # Require the actual executable mappings, including file identity. A
    # library selected via another path cannot pass just by sharing a name.
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or "x" not in parts[1]:
            continue
        path = Path(parts[5])
        if path in (native, payload) or path.name.startswith(
            ("libgafime_", "gafime_py.")
        ):
            dev = os.makedev(*(int(part, 16) for part in parts[3].split(":")))
            mapped.add((path, dev, int(parts[4])))
    if mapped != {
        (p, p.stat().st_dev, p.stat().st_ino)
        for p in (native, payload)
        if p is not None
    }:
        raise RuntimeError("expected only the supplied payload and installed extension")


def sources(directory):
    # Adapt only the install helper. The captured worker imports these
    # functions with runpy. The two other helpers are in the repository.
    root = Path(__file__).resolve().parent
    worker = (root / "worker.py").read_bytes()
    protocol = (root / "protocol.py").read_bytes()
    binding = Path(__file__).read_bytes().split(b"def sources(", 1)[0]
    used = binding[binding.index(b"def installed(") :]
    expected = {
        "worker.py": (
            worker,
            "c152956ba1cf249a1ee0c17db96e01ff75dcf767b786f3344581e1424f47dc4e",
        ),
        "protocol.py": (
            protocol,
            "0fa453fae35db73b9c3bfb9e92b5bc03590c52bb701117028db879266e9cb0a5",
        ),
        "wheel checks": (
            used,
            "9d7b5b18cfb01f2dc296fb06dc3acdb2d6fe5fe816335cffad24c2a369d90fa4",
        ),
    }
    for name, (data, digest) in expected.items():
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected {name}")
    files = {"worker.py": worker, "helpers/binding.py": binding}
    for name in ("time_core_statistics.py", "time_draw_axes.py"):
        raw = (directory / name).read_bytes()
        if f'"{name}": "{sha256(raw).hexdigest()}"'.encode() not in protocol:
            raise ValueError(f"use the exact historical {name}")
        files["helpers/" + name] = raw
    old = b"4686de162c9a390e62fd179e10d369bd7bbd8a6eac2d69fba400bacd1b95398f"
    if protocol.count(old) != 1:
        raise ValueError("missing historical binding")
    files["protocol.py"] = protocol.replace(old, sha256(binding).hexdigest().encode())
    return files


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Supply a new worker directory outside the repository.")
    files = sources(Path(__file__).resolve().parents[3] / "tests/release_measure")
    dest = Path(sys.argv[1]).resolve()
    dest.mkdir(mode=0o700)
    (dest / "helpers").mkdir()
    for name, raw in files.items():
        with (dest / name).open("xb") as f:
            f.write(raw)
        print(sha256(raw).hexdigest(), name)
