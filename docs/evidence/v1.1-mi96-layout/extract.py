"""Optional static extraction from six existing builds. Never load a library."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CAPTURE = ROOT / "source/j30isa.py.txt"
PIN = "10c1326f4aee2c9cb31ae22c14f8406f22e34b90e597a77002a2de824174c9f0"


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def collect(work):
    if digest(CAPTURE) != PIN:
        raise ValueError("extractor identity")
    output = work / "fresh-isa.json"
    if output.exists():
        raise FileExistsError(output)
    hip = Path(os.environ["ROCM_PATH"]).resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=work) as temp:
        stage = Path(temp)
        (stage / "ops").mkdir()
        (stage / "ops/swctx29.path").write_text(str(stage) + "\n")
        for dev in ("cuda", "rocm"):
            for layout in ("linear", "xor", "mix"):
                target = stage / "run" / f"joint-{dev}-df27d2f966-off-{layout}"
                target.mkdir(parents=True)
                name = f"libgafime_{dev}_v1.so"
                source = work / f"{dev}-{layout}" / "payload" / name
                shutil.copyfile(source, target / name)
                if dev == "rocm":
                    subprocess.run(
                        [hip / "lib/llvm/bin/llvm-objdump", "--offloading", name],
                        cwd=target,
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                # The archive expects a directory label and a file digest list.
                # Deliberately leave source and tree unset in this new record.
                stamps = {p.name: digest(p) for p in target.iterdir()}
                (target / "build.json").write_text(
                    json.dumps({"files": stamps}, sort_keys=True)
                )
        subprocess.run(
            [sys.executable, "-IB", CAPTURE, "fresh"],
            cwd=stage,
            env={**os.environ, "h": str(hip)},
            check=True,
        )
        with output.open("xb") as fp:
            fp.write((stage / "run/fresh.json").read_bytes())
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    print(collect(ap.parse_args().work.resolve(strict=True)))
