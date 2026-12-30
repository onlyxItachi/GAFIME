"""Inspect the sealed installed Core target-replacement studies offline.

The default is historical.json.xz. Use --study selected for selected.json.xz.
Verify the inventory, ledger and raw first-update records without executing
bundled code. Secondary statistics and pressure decisions are recorded results.
Only --export writes files, into a new private directory.
"""

import argparse
import base64
from contextlib import ExitStack
from hashlib import sha256
import json
import lzma
import os
from pathlib import Path
from statistics import median
import zlib


SELECTED_SHA256 = "a3230d0192c4dce61f5b3ad1b93eaf291653f72ac01f798c8811991eac6742ee"
STUDIES = {
    "historical": (
        "e7307369c91f3e57d1512f6c27217aeaeb094f5c0976068544ac38c6f445d396",
        "J46", "j46a1",
        "836986ba68af835010f78fb60511339494e79f6b374437da19e555e55601c3f5",
        "a86ed46c24ee822527f52d294a70c9660725c9c22267110010b28f1fd31e42f1",
    ),
    "selected": (
        SELECTED_SHA256, "U60", "j61a1",
        "3af24a59722c9a4700408ce9004a1a516360f77a51646cf906e5a613fc160bf3",
        "7c649193f8034d0b6a290cd515f65419366f78f69ca932bd157e6e478a92cfaa",
    ),
}
SOURCES = (
    "README.md", "analysis.py", "bundle.py", "hidden.py", "monitor.py",
    "plan.json", "protocol.py", "study.py", "worker.py", "helpers/fixture.py",
    "helpers/time_core_statistics.py", "helpers/time_draw_axes.py",
)
CONTROLS = (1, 6, 11, 16)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def inventory(tag, roles, events):
    # Build every output name locally. A preflight refusal consumes no launch.
    names = {"MANIFEST.sha256", *SOURCES, f"{tag}/arms.json", f"{tag}/summary.json"}
    i, attempt = 0, 1
    check(17 <= len(events) <= 64, "event count")
    for n, event in enumerate(events):
        check(i < 17 and attempt <= 3 and (event["index"], event["attempt"]) == (i, attempt),
              "out-of-order or excess attempt")
        names.update((f"{tag}/event-{n:07d}.json", f"{tag}/guard/{n:07d}.json.gz"))
        action = event["action"]
        if action == "preflight":
            continue
        prefix = f"{tag}/phase-{i:02d}-{attempt}"
        names.add(f"{prefix}/block.json")
        for role in ("XY" if i in CONTROLS else roles):
            names.add(f"{prefix}/{role}.json.gz")
        check(action in ("accept", "reject"), "terminal event")
        i, attempt = (i + 1, 1) if action == "accept" else (i, attempt + 1)
    check(i == 17, "incomplete panel")
    return sorted(names)


def read_packet(path, study):
    pin, design, tag, manifest_pin, arms_pin = STUDIES[study]
    check(len(pin) == 64, "study has no sealed packet pin")
    check(path.is_file() and not path.is_symlink(), "expected a regular packet")
    with path.open("rb") as f:
        compressed = f.read(5 << 20)
    check(len(compressed) < 5 << 20 and sha(compressed) == pin, "packet SHA-256")
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64 << 20)
    data = decoder.decompress(compressed, max_length=8 << 20)
    check(decoder.eof and not decoder.unused_data, "XZ stream or size")
    header = json.loads(data)
    files, digests = header.pop("files"), header.pop("hashes")
    summary = json.loads(files[f"{tag}/summary.json"])
    check(header == dict(format=design + "-update-1", tag=tag, manifest=manifest_pin,
                         arms=arms_pin, summary=digests[f"{tag}/summary.json"], ledger=summary["ledger"]),
          "study identity")
    names = inventory(tag, "ATD" if design == "J46" else "AD", summary["events"])
    check(sorted(files) == sorted(digests) == names, "inventory")
    items, streams = {}, {}
    total = 0
    for name in names:
        text = files[name]
        raw = base64.b64decode(text, validate=True) if name.endswith(".gz") else text.encode()
        check(len(raw) <= 1 << 19 and sha(raw) == digests[name], "member digest or size")
        items[name] = raw
        if name.endswith(".gz"):
            stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
            raw = stream.decompress(raw, 1 << 18)
            check(stream.eof and not stream.unused_data and not stream.unconsumed_tail,
                  "gzip stream or size")
            streams[name] = raw
        total += len(raw)
        check(total <= 12 << 20, "decoded total")
    manifest = "".join(f"{digests[n]}  {n}\n" for n in SOURCES).encode()
    check(manifest == items["MANIFEST.sha256"] and sha(manifest) == manifest_pin,
          "source manifest")
    plan = json.loads(items["plan.json"])
    arms = json.loads(items[f"{tag}/arms.json"])
    check(digests[f"{tag}/arms.json"] == summary["arms"] == arms_pin
          and arms["manifest"] == manifest_pin and arms["tag"] == tag and arms["plan"] == plan
          and arms["guard_policy"] == digests["monitor.py"]
          and summary["protocol"] == plan["protocol"] == design + "-update-v1"
          and summary["control_indices"] == list(CONTROLS), "sealed records")
    verify_chain(items, streams, header, summary, arms)
    return items, header, summary


def verify_chain(items, streams, header, summary, arms):
    tag, previous = header["tag"], header["arms"]
    first, accepted = [], []
    for number, event in enumerate(summary["events"]):
        row = items[f"{tag}/event-{number:07d}.json"]
        log = f"{tag}/guard/{number:07d}.json.gz"
        guard = json.loads(streams[log])
        check(json.loads(row) == event and event["previous"] == previous
              and sha(items[log]) == event["guard_log"] and guard["sequence"] == number
              and guard["policy"] == arms["guard_policy"] and event["arms"] == header["arms"]
              and all(guard[k] == header[k] for k in ("manifest", "tag"))
              and all(guard[k] == event[k] for k in ("action", "previous", "arms", "attempt", "index")),
              "event or pressure record")
        previous = sha(row)
        if event["action"] == "preflight":
            continue
        i, attempt = event["index"], event["attempt"]
        prefix = f"{tag}/phase-{i:02d}-{attempt}"
        raw = items[f"{prefix}/block.json"]
        block, stage = json.loads(raw), arms["phases"][i]
        check(sha(raw) == guard["block"] == event["block"] and block["stage"] == stage
              and block["attempt"] == attempt and block["previous"] == event["previous"]
              and [w["role"] for w in block["workers"]] == list(stage["order"]), "block binding")
        times, peaks = {}, {}
        for worker in block["workers"]:
            role = worker["role"]
            raw = streams[f"{prefix}/{role}.json.gz"]
            result = json.loads(raw)
            check(sha(raw) == worker["digest"] and result["manifest"] == header["manifest"]
                  and result["role"] == role and result["phase"] == i, "worker binding")
            peaks[role] = result["peak_kib"]
            if i:
                case, = (c for c in result["cases"] if c["name"] == "m73727")
                times[role], = case["ns"]["update"]
        if event["action"] == "accept":
            accepted.append(dict(index=i, attempt=attempt, block=event["block"], peak_kib=peaks))
            if i:
                first.append(dict(index=i, seed=stage["seed"], order=stage["order"],
                                  position=stage["cases"].index("m73727") + 1, update=times))
    check(previous == header["ledger"] and accepted == summary["accepted"]
          and first == summary["first_update"], "ledger or raw first updates")
    verify_primary(first, summary)


def verify_primary(first, summary):
    trials = [r for r in first if r["index"] not in CONTROLS]
    check([r["index"] for r in trials] == summary["trial_indices"] and len(trials) == 12,
          "trial panel")
    earlier = [r["order"].index("A") < r["order"].index("D") for r in trials]
    check(sum(earlier) == 6, "pair order")
    primary = summary["cases"]["m73727"]["AD"]["update"]
    for j, clock in enumerate(("wall", "cpu")):
        a, d = ([r["update"][k][j] for r in trials] for k in "AD")
        savings = [100 * (x - y) / x for x, y in zip(a, d)]
        strata = [median(p for p, flag in zip(savings, earlier) if flag == side)
                  for side in (True, False)]
        check(primary[clock] == dict(
            left_ns=median(a), right_ns=median(d), paired_ns=median(y - x for x, y in zip(a, d)),
            raw_pct=savings, saved_pct=median(savings), low_pct=min(savings), high_pct=max(savings),
            wins=sum(p > 0 for p in savings), losses=sum(p < 0 for p in savings),
            left_first_pct=strata[0], right_first_pct=strata[1]), "primary measurements")
    pairs = [[r["update"][k][0] for k in "XY"] for r in first if r["index"] in CONTROLS]
    spread = median(100 * (max(v) - min(v)) / min(v) for v in pairs)
    wall, cpu = primary["wall"], primary["cpu"]["saved_pct"]
    verdict = "inconclusive"
    for sign, count, label in ((1, "wins", "favorable"), (-1, "losses", "adverse")):
        if (sign * wall["saved_pct"] >= 5 and wall[count] >= 10
                and all(sign * p > 0 for p in (cpu, wall["left_first_pct"], wall["right_first_pct"]))):
            verdict = label
    expected = dict(case="m73727", contrast="AD", endpoint="update", result=verdict,
                    saved_pct=wall["saved_pct"], losses=wall["losses"], cpu_saved_pct=cpu,
                    paired_ns=wall["paired_ns"], baseline_spread_pct=spread,
                    above_twice_spread=abs(wall["saved_pct"]) > 2 * spread)
    check(all(summary["decision"][k] == v for k, v in expected.items()), "primary decision")


def describe(study, items, header, summary):
    print(study, header["tag"], "files", len(items), "SHA-256", STUDIES[study][0])
    for label in ("manifest", "arms", "summary", "ledger"):
        print(label, header[label])
    actions = [e["action"] for e in summary["events"]]
    print("Accepted blocks", actions.count("accept"), "including untimed smoke,",
          actions.count("reject"), "pressure rejections,", actions.count("preflight"),
          "preflight refusals")
    decision = summary["decision"]
    wall = summary["cases"]["m73727"]["AD"]["update"]["wall"]
    print("Primary m73727 first public update", decision["result"],
          f"wall {wall['saved_pct']:.2f}%, CPU {decision['cpu_saved_pct']:.2f}%,",
          wall["wins"], "wins,", wall["losses"], "losses in 12 pairs")
    print(f"Medians A {wall['left_ns']:.1f} ns, D {wall['right_ns']:.1f} ns,",
          f"paired D-A {wall['paired_ns']:.1f} ns, A/A spread {decision['baseline_spread_pct']:.2f}%")
    print("Recorded paired median wall savings in percent. Positive favors D over A.")
    print("case         warm   update     next   update+next")
    for case in json.loads(items["plan.json"])["timed"]:
        fields = summary["cases"][case]["AD"]
        print(f"{case:<9}", *(f"{fields[k]['wall']['saved_pct']:8.2f}"
                               for k in ("warm", "update", "next", "update_next")))
    for case, arm, field in decision["adverse"]:
        row = summary["cases"][case][arm][field]
        print("Adverse", case, arm, field, "losses", row["wall"]["losses"], "of 12,",
              f"wall saving {row['wall']['saved_pct']:.2f}%, CPU saving {row['cpu']['saved_pct']:.2f}%")
    print("Recorded endpoints with median wall loss of 10% or more across all contrasts",
          len(decision["losses_ge_10pct"]))


def export(items, dest):
    # Pin directories by descriptor. New files use exclusive creation without
    # execute permission. Refuse a pre-existing export root or a symlink.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        def directory(path, parent=None):
            fd = os.open(path, flags, dir_fd=parent)
            stack.callback(os.close, fd)
            return fd

        parent = directory(dest.parent)
        os.mkdir(dest.name, 0o700, dir_fd=parent)
        dirs = {Path("."): directory(dest.name, parent)}
        for name in items:  # Populated only from the local allowlist.
            path = Path(name)
            for part in reversed(path.parents):
                if part not in dirs:
                    base = dirs[part.parent]
                    os.mkdir(part.name, 0o700, dir_fd=base)
                    dirs[part] = directory(part.name, base)
            fd = os.open(path.name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                         0o600, dir_fd=dirs[path.parent])
            with os.fdopen(fd, "wb") as output:
                output.write(items[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, default="historical")
    parser.add_argument("packet", nargs="?", type=Path, help="override the selected study's file path")
    parser.add_argument("--export", type=Path, help="fresh directory under an existing POSIX parent")
    args = parser.parse_args()
    path = args.packet or Path(__file__).resolve().with_name(args.study + ".json.xz")
    try:
        items, header, summary = read_packet(path, args.study)
        describe(args.study, items, header, summary)
        if args.export is not None:
            if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
                parser.error("export needs POSIX directory descriptors")
            export(items, args.export)
            print("Exported", len(items), "files. Review the sources before offline replay.")
    except (OSError, ValueError, lzma.LZMAError, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
