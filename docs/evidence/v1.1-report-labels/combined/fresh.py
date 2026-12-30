"""Optional Linux repetition from a reviewed, extracted runner directory.

Run each --phase under an external resource guard. This is separate from
offline replay. Never re-label new output as the historical study.
"""

import argparse
import os
from pathlib import Path
import runpy
import subprocess
from time import time_ns

R = runpy.run_path(str(Path(__file__).with_name("replay.py")))
require = R["require"]
OUT = Path("fresh")


def setup():
    archived = R["read"]("runner.json.xz")
    for name, data in archived.items():
        require(Path(name).read_bytes() == data.encode(), "extracted source drift")
    require(
        Path("ops").resolve(strict=True) == Path("helpers").resolve(strict=True),
        "ops must point to helpers",
    )
    campaign = runpy.run_path(str(Path("campaign.py").resolve()))
    require(campaign["verify_files"](False) == R["SEAL"], "protocol")
    campaign["load_helpers"](False)
    return campaign


def launch(c, index):
    require(
        os.getpriority(os.PRIO_PROCESS, 0) >= 12 and 2 in os.sched_getaffinity(0),
        "low priority and CPU 2 required",
    )
    phase = c["PLAN"]["phases"][index]
    wheels, identity = c["bindings"]("fresh", R["SEAL"])
    if index == 0:
        OUT.mkdir(mode=0o700)
        (OUT / "rows").mkdir()
        c["save"](OUT / "binding.json", identity)
    else:
        require((OUT / f"phase-{index - 1:02d}.json").is_file(), "phase order")
    require(
        (OUT / "binding.json").read_bytes() == c["packed"](identity),
        "installation drift",
    )
    study = c["Study"](identity)
    env = c["worker_env"]()
    for name, lane, role in c["jobs"](phase):
        arm = c["SITES"][role]
        wheel = wheels[arm]
        cmd = c["command"](lane, phase["pair"], role, c["PINS"][arm][0], wheel)
        before = time_ns()
        blob = subprocess.check_output(
            cmd, cwd=wheel.parents[1], env=env, timeout=c["PLAN"]["worker_timeout"]
        )
        after = time_ns()
        row = dict(
            **c["decode"](blob),
            launcher=c["context"](identity, phase, lane, role),
            spawn_ns=before,
            finish_ns=after,
        )
        print(study.check(phase, name, lane, role, row), flush=True)
        c["save"](OUT / "rows" / name, row)
    c["crosscheck"](study.refs)
    require(c["verify_files"](False) == R["SEAL"], "protocol drift")
    c["save"](OUT / f"phase-{index:02d}.json", study.files)


def summarize(c, out):
    identity = c["read_binding"](out, "fresh", R["SEAL"])
    study = c["Study"](identity)
    samples, peaks = {}, {}
    plan = c["PLAN"]
    for phase in plan["phases"]:
        files = {}
        for name, lane, role in c["jobs"](phase):
            blob = (out / "rows" / name).read_bytes()
            files[name] = c["sha"](blob)
            row = c["decode"](blob)
            study.check(phase, name, lane, role, row)
            _, readings, rss, _ = R["worker"](
                row, phase, lane, role, identity, plan["ops"]
            )
            for key, value in readings.items():
                samples.setdefault(key, {})[role, phase["pair"]] = value
            for key, value in rss.items():
                peaks.setdefault((lane, key), {})[role, phase["pair"]] = value
        require(
            (out / f"phase-{phase['index']:02d}.json").read_bytes()
            == c["packed"](files),
            "phase digests",
        )
    c["crosscheck"](study.refs)
    R["crosscheck"](study.refs)
    require(
        {p.name for p in (out / "rows").iterdir()} == set(study.files), "record set"
    )
    result = dict(
        plan=plan,
        binding=identity,
        files=study.files,
        reference=study.refs,
        comparison=R["statistics"](samples, peaks),
    )
    c["save"](out / "comparison.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--phase", type=int, choices=range(12))
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(
        GIT_OPTIONAL_LOCKS="0",
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_NO_LAZY_FETCH="1",
        GIT_ALLOW_PROTOCOL="",
    )
    c = setup()
    if args.summarize:
        summarize(c, OUT)
    else:
        launch(c, args.phase)


if __name__ == "__main__":
    main()
