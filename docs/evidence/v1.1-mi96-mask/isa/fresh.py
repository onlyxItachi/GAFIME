"""Use the archived extractor on six independently built CMake targets."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
extractor = here / "capture.py.txt"
if (
    hashlib.sha256(extractor.read_bytes()).hexdigest()
    != "3028bff6fde94707bf27f3a6b5fc42e25f888847e2024643114196e77374b253"
):
    raise ValueError("unexpected extractor")
work = Path(sys.argv[1]).resolve(strict=True)
dest = work / "fresh-isa.json"
if dest.exists():
    raise ValueError("choose a new build directory")
rocm = Path(os.environ["ROCM_PATH"]).resolve(strict=True)
with tempfile.TemporaryDirectory(dir=work) as directory:
    root = Path(directory)
    (root / "ops").mkdir()
    (root / "ops/swctx29.path").write_text(str(root) + "\n")
    for backend, prefix, arms in [
        ("cuda", "mi96", ("off", "on", "mask")),
        ("rocm", "hf96", ("off", "fold", "mask")),
    ]:
        for arm in arms:
            d = root / "run" / f"{prefix}-cd07508809-{arm}"
            d.mkdir(parents=True)
            lib = f"libgafime_{backend}_v1.so"
            shutil.copyfile(work / f"{backend}-{arm}" / lib, d / lib)
            if backend == "rocm":
                subprocess.run(
                    [rocm / "lib/llvm/bin/llvm-objdump", "--offloading", lib],
                    cwd=d,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            # Source identity is deliberately unset here. A fresh build has
            # to supply its own provenance outside this disassembly record.
            (d / "build.json").write_text(
                json.dumps(
                    {
                        "files": {
                            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in d.iterdir()
                        }
                    },
                    sort_keys=True,
                )
            )
    subprocess.run(
        [sys.executable, "-IB", extractor, "fresh"],
        cwd=root,
        env={**os.environ, "h": str(rocm)},
        check=True,
    )
    with dest.open("xb") as fp:
        fp.write((root / "run/fresh.json").read_bytes())
print(dest)
