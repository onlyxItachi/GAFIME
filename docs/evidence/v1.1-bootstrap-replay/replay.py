"""Verify two recorded installed Core studies without running their workers."""

import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ARCHIVE = "f0cec531a907ecf91e23a382a502dbef5fa4b9513c1a8d33bc4c1c5a5c4a4bee"
PINS = {
    "b109": dict(
        guard="141ae265ad099e23b077e43487e001d9c71d5bb85dd28efcb2fd6e9d1793e1ee",
        worker="99f5212f76a8900ef1845957a30c873edd88bb8ba6ef2042469bf0ed1329d6aa",
        plan="7c017a7df33ec8719ff05dd8840707704a857267d9f156322ec23b51dc02b70a",
        summary="0f335614e50950ab572aa3107fc2533f30a994c6adceb17a296f2b450fa9cc86",
    ),
    "or110": dict(
        guard="a5595ecac969eda6e622e19d9c945315ec72004b934f7d792fdfb9bc763b1fdf",
        worker="b056b5e835002f404d6ab88fe74737831d1bd37e32f52af61bb29101040eee82",
        plan="fe9f6da99b84a3a2af83c82e6350cdd8e337f33f52275c4036758b764b563e79",
        summary="cf204f239541c00f6dfc830d03a24101345ed6c4b5708fcc0658b07fa0af3d7b",
    ),
}
GIB = 1 << 30


def require(ok, label):
    if not ok:
        raise ValueError(label)


def line(value, *, sort=False):
    return (json.dumps(value, sort_keys=sort, allow_nan=False) + "\n").encode()


def digest(value):
    return sha256(line(value)).hexdigest()


def limited(name, limit=32768):
    with (HERE / name).open("rb") as f:
        raw = f.read(limit + 1)
    require(len(raw) <= limit, name)
    return raw


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate key")
    return obj


def archive():
    stream = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=16 << 20)
    blob = limited("ordered.json.xz", 256 << 10)
    require(sha256(blob).hexdigest() == ARCHIVE, "archive digest")
    raw = stream.decompress(blob, 2 << 20)
    require(stream.eof and not stream.unused_data, "archive bounds")
    data = json.loads(raw, object_pairs_hook=unique)
    require(data.keys() == PINS.keys(), "study inventory")
    return data


def setup(study, controls):
    pins = PINS[study]
    worker = limited(study + "worker.py").replace(b"\r\n", b"\n")
    require(sha256(worker).hexdigest() == pins["worker"], "worker source")
    plans = json.loads(limited("protocols.json"), object_pairs_hook=unique)
    require(plans.keys() == {s + "plan.md" for s in PINS}, "plan inventory")
    plan = plans[study + "plan.md"]
    require(sha256(plan.encode()).hexdigest() == pins["plan"], "plan digest")
    panel = re.findall(r"\b[ABCD]{2,5}[fr]\b", plan)
    labels = "AB" if study == "b109" else "ABCD"
    require(len(panel) == 24 and list(controls) == list(labels), "design")
    for control in controls.values():
        receipt = control["receipt"]
        require(
            control["mode"] == "check"
            and control["direction"] == "forward"
            and control["processor"] == 2
            and receipt["rayon_request"] == 1
            and receipt["runner"] == pins["worker"]
            and receipt["environment"] == controls["A"]["receipt"]["environment"]
            and control["results"] == controls["A"]["results"]
            and len(control["results"]) == (11 if study == "b109" else 12),
            "installed controls",
        )
    return panel, {k: digest(c) for k, c in controls.items()}


def validate(raw, control, direction, arm):
    require(
        digest(raw) == arm["sha"]
        and raw["processor"] == 2
        and raw["receipt"] == control["receipt"]
        and raw["direction"] == direction
        and raw["mode"] == "warm"
        and raw["rss_kib"] > 0,
        "worker identity",
    )
    order = list(control["results"])
    if direction == "reverse":
        order.reverse()
    require(list(raw["results"]) == order, "case order")
    wall = cpu = 0
    for key, case in raw["results"].items():
        require(dict(case, readings=[]) == control["results"][key], "case mismatch")
        clocks = case["readings"]
        require(
            len(clocks) == 8
            and all(
                len(c) == 2 and all(type(t) is int and t > 0 for t in c) for c in clocks
            ),
            "clocks",
        )
        wall += sum(c[0] for c in clocks)
        cpu += sum(c[1] for c in clocks)
    points = arm["points"]
    require(wall <= 1.01 * (points[-1]["t"] - points[0]["t"]), "wall span")
    require(cpu <= 1e9 * arm["usage"]["seconds"], "worker CPU span")


def reasons(point):
    # The exporter checked owner and distinct, stable lock identities before
    # redaction. Only waiter counts can be independently checked here.
    locks = point["locks"]
    require(
        set(locks) == {"private", "shared"}
        and all(lock["waiting"] >= 0 for lock in locks.values()),
        "locks",
    )
    reserve = max(40 * GIB, (15 * point["capacity"] + 99) // 100)
    limits = {
        "ssd": point["disk"] < reserve + 9 * GIB,
        "tmp": point["tmp"] < (474 * GIB + 99) // 100,
        "waiters": locks["shared"]["waiting"] > 1,
        "ram": point["ram"] < 7.5 * GIB,
        "power": point["ac"] != 1 or point["governor"] != "performance",
        "topology": point["siblings"] != "2,14",
        "temperature": not 0 < point["temp_mC"] <= 87000,
        "load": point["load100"] > 650,
    }
    return {name for name, failed in limits.items() if failed}


def pressure(a, b):
    delta = [b["psi"][k] - a["psi"][k] for k in ("some", "full")]
    swap = [b[k] - a[k] for k in ("pswpin", "pswpout")]
    require(min(delta + swap) >= 0, "counter drift")
    return {
        name
        for name, val in zip(
            ("pagein", "pageout", "memory-stall", "oom"),
            (*swap, max(delta), b["oom_kill"] - a["oom_kill"]),
            strict=True,
        )
        if val
    }


def busy(a, b, cpu):
    ticks = [v - u for u, v in zip(a["cpu"][cpu], b["cpu"][cpu], strict=True)]
    active = ticks[:3] + ticks[5:]
    require(len(ticks) == 8 and min(active) >= 0, "busy ticks")
    return sum(active)


def screen(points, usage=None):
    a, b = points[0], points[-1]
    dt = (b["t"] - a["t"]) / 1e9
    hz = a["ticks"]
    slack = 0.10 * dt * hz + 3
    own, sibling = (busy(a, b, k) for k in ("cpu2", "cpu14"))
    issues = pressure(a, b)
    for pt in points:
        issues.update(reasons(pt))
    if usage is None:
        require(dt >= 3, "preflight length")
        if own + sibling > slack:
            issues.add("pre-load")
    else:
        if usage["major"]:
            issues.add("worker-major-faults")
        if usage["seconds"] < 0.80 * dt:
            issues.add("cpu-fraction")
        if sibling > slack:
            issues.add("sibling")
        if abs(own - usage["seconds"] * hz) > slack:
            issues.add("own-core")
    return issues


def admission(study, record):
    a, b = record["pre"]
    final = record["final"]
    issues = screen([a, b])
    if study == "or110":
        start, end = record["clients"]
        for counts in (start, end):
            require(
                len(counts) == 2 and all(type(x) is int and x >= 0 for x in counts),
                "accelerator counts",
            )
        if any(start):
            issues.add("accelerator")
        clients = any(end)
    else:
        # B109 recorded an issue flag only, without client counts.
        clients = "accelerator" in record["issues"]
    points = [a, b]
    for arm in record["arms"]:
        require(not issues and len(arm["points"]) >= 2, "launch after refusal")
        issues.update(screen(arm["points"], arm["usage"]))
        points.extend(arm["points"])
    points.append(final)
    for prev, pt in zip(points, points[1:]):
        require(
            prev["t"] < pt["t"]
            and prev["utc"] < pt["utc"]
            and pt["ticks"] == a["ticks"]
            and pt["capacity"] == a["capacity"],
            "timeline",
        )
        pressure(a, pt)
        for cpu in ("cpu2", "cpu14"):
            busy(a, pt, cpu)
    if pressure(a, final):
        issues.add("pressure")
    if clients:
        issues.add("accelerator")
    issues.update(reasons(final))
    return sorted(issues), points


def blocks(study, data):
    controls = data["controls"]
    panel, pins = setup(study, controls)
    attempts = iter(data["attempts"])
    accepted, samples, drops, hashes = [], [], [], {}
    previous = previous_utc = -1
    overlap = []
    for i, schedule in enumerate(panel):
        seq = schedule[:-1]
        direction = "forward" if schedule[-1] == "f" else "reverse"
        launched = refused = 0
        for suffix in "abcdefgh":
            require(launched < 3 and refused < 5, "retry budget")
            tag = f"{study}t{i:02d}{suffix}"
            attempt = next(attempts, None)
            require(attempt is not None, f"missing {tag}")
            p, host, raw = attempt["record"], attempt["host"], attempt["raw"]
            require(
                p["tag"] == host["tag"] == tag
                and p["number"] == i
                and p["worker"] == PINS[study]["worker"]
                and p["guard"] == PINS[study]["guard"]
                and p["controls"] == pins
                and p["sequence"] == seq
                and p["direction"] == direction
                and len(p["arms"]) == len(raw) <= len(seq),
                f"{tag} identity",
            )
            issues, points = admission(study, p)
            require(
                points[0]["t"] > previous and points[0]["utc"] > previous_utc, "overlap"
            )
            previous, previous_utc = points[-1]["t"], points[-1]["utc"]
            require(
                p["issues"] == host["issues"] == issues
                and p["ok"] is host["ok"] is (not issues)
                and host["started"] is bool(raw),
                f"{tag} disposition",
            )
            # Controller-status reads, 2027-01-01 14:53:10 through 14:53:16 UTC.
            # Conservatively include the entire final second and preflight.
            if (
                points[0]["utc"] < 1798815197 * 10**9
                and previous_utc >= 1798815190 * 10**9
            ):
                require(issues, "controller activity in accepted block")
                overlap.append(tag)
            hashes[f"{tag}/host.json"] = digest(host)
            # Original, pre-redaction digest from the host receipt.
            hashes[f"{tag}/guard.json.gz"] = host["guard_sha256"]
            for j, worker in enumerate(raw):
                arm = p["arms"][j]
                require(arm["id"] == seq[j], f"{tag} order")
                validate(worker, controls[seq[j]], direction, arm)
                hashes[f"{tag}/{j}/raw.json"] = arm["sha"]
            if not issues:
                require(len(raw) == len(seq), "partial acceptance")
                samples.extend(points)
                accepted.append((i // 12, schedule, raw))
                break
            drops.append([tag, len(raw), issues])
            if raw:
                launched += 1
            else:
                refused += 1
    require(len(accepted) == 24 and next(attempts, None) is None, "attempt inventory")
    require(overlap == (["or110t04a"] if study == "or110" else []), "controller window")
    common = dict(
        hashes=hashes,
        drops=drops,
        max_temp=max(p["temp_mC"] for p in samples),
        min_available=min(p["ram"] for p in samples),
        min_disk=min(p["disk"] for p in samples),
    )
    return accepted, common


def direction(panels, wins, losses, minimum):
    bound = 2 * max(p["drift"] for p in panels)
    for sign, count in ((1, wins), (-1, losses)):
        if count >= minimum and all(
            p["wall"] ** sign > 1.05
            and abs(p["wall"] - 1) > bound
            and all(sign * (v - 1) > 0 for k, v in p.items() if k != "drift")
            for p in panels
        ):
            return sign
    return 0


def summarize(accepted, key, ordered):
    # AA/BB and duplicate leaders contribute to drift only. The remaining
    # observations are one wall and one CPU median per worker, calls 4 to 8.
    rows, comparisons = [], []
    self_ratios = {}
    for panel, schedule, workers in accepted:
        seq = schedule[:-1]
        clocks = [worker["results"][key]["readings"][3:] for worker in workers]
        wall, cpu = (
            [median(c[field] for c in run) for run in clocks] for field in (0, 1)
        )
        if seq[0] == seq[1]:
            departure = abs(wall[0] / wall[1] - 1)
            self_ratios.setdefault((panel, seq[0]), []).append(departure)
        if ordered:
            require(seq[0] == seq[1] and set(seq[1:]) == set("ABCD"), "leader")
            row = dict(
                panel=panel,
                sequence=seq[1:],
                direction=schedule[-1],
                lead=seq[0],
                drift=departure,
                wall=dict(zip(seq[1:], wall[1:], strict=True)),
                cpu=dict(zip(seq[1:], cpu[1:], strict=True)),
            )
            rows.append(row)
            comparisons.append(row)
        else:
            a, b = (1, 0) if seq == "BA" else (0, 1)
            rows.append(
                [panel, seq, wall[a], wall[b], wall[a] / wall[b], cpu[a] / cpu[b]]
            )
            if seq[0] != seq[1]:
                comparisons.append(
                    dict(
                        panel=panel,
                        sequence=seq,
                        wall=dict(zip(seq, wall, strict=True)),
                        cpu=dict(zip(seq, cpu, strict=True)),
                    )
                )

    def drift(panel, arm):
        values = self_ratios[panel, arm]
        require(len(values) == (3 if ordered else 2), "self count")
        return median(values)

    def contrast(x, y):
        panels = []
        for j in range(2):
            block = [r for r in comparisons if r["panel"] == j]
            require(len(block) == (12 if ordered else 8), "comparison count")

            def ratio(field, condition=None):
                values = [
                    r[field][x] / r[field][y]
                    for r in block
                    if condition is None or condition(r)
                ]
                require(
                    len(values)
                    == (len(block) if condition is None else len(block) // 2),
                    "stratum",
                )
                return median(values)

            stats = dict(
                wall=ratio("wall"),
                cpu=ratio("cpu"),
                lead_x=ratio(
                    "wall", lambda r: r["sequence"].index(x) < r["sequence"].index(y)
                ),
                lead_y=ratio(
                    "wall", lambda r: r["sequence"].index(x) > r["sequence"].index(y)
                ),
                drift=max(drift(j, x), drift(j, y)),
            )
            if ordered:
                stats.update(
                    forward=ratio("wall", lambda r: r["direction"] == "f"),
                    reverse=ratio("wall", lambda r: r["direction"] == "r"),
                )
            panels.append(stats)
        a, b = ([r["wall"][k] for r in comparisons] for k in (x, y))
        ratios = [u / v for u, v in zip(a, b, strict=True)]
        wins, losses = sum(v > 1 for v in ratios), sum(v < 1 for v in ratios)
        common = dict(
            paired=median(ratios),
            faster=wins,
            slower=losses,
            direction=direction(panels, wins, losses, 21 if ordered else 14),
        )
        if ordered:
            return dict(
                **common,
                first=median(a),
                second=median(b),
                delta=median(u - v for u, v in zip(a, b, strict=True)),
                panel=panels,
                bound=2 * max(p["drift"] for p in panels),
            )
        return dict(
            **common,
            a_ns=median(a),
            b_ns=median(b),
            wall=[p["wall"] for p in panels],
            cpu=[p["cpu"] for p in panels],
            order=[p[k] for p in panels for k in ("lead_x", "lead_y")],
            controls=[drift(j, k) for j in range(2) for k in "AB"],
            rows=rows,
        )

    if ordered:
        return dict(
            rows=rows,
            contrasts={k: contrast(*k) for k in ("AB", "BC", "BD", "AD", "CD", "AC")},
        )
    return contrast("A", "B")


def replay(study, data):
    accepted, summary = blocks(study, data)
    cases = {
        key: summarize(accepted, key, study == "or110")
        for key in data["controls"]["A"]["results"]
    }
    if study == "or110":
        for case in cases.values():
            for name, stats in case["contrasts"].items():
                veto = cases["control"]["contrasts"][name]["direction"]
                stats["result"] = 0 if veto else stats["direction"]
    else:
        summary["control_clear"] = not cases["control"]["direction"]
    summary["cases"] = cases
    # Rebuild the entire original reader output, including every manifest
    # entry and every per-block statistic. No recorded summary is an input.
    require(
        sha256(line(summary, sort=True)).hexdigest() == PINS[study]["summary"],
        f"{study} reconstructed summary",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", choices=PINS, help="emit the study's full reconstructed summary"
    )
    args = parser.parse_args()
    data = archive()
    results = {name: replay(name, data[name]) for name in PINS}
    if args.json:
        sys.stdout.buffer.write(line(results[args.json], sort=True))
        return
    for name, summary in results.items():
        print(name, "24 accepted blocks, rejected attempts", summary["drops"])
        for key, case in summary["cases"].items():
            if name == "b109":
                contrasts = {
                    "AB": dict(
                        case,
                        result=case["direction"] if summary["control_clear"] else 0,
                    )
                }
            else:
                contrasts = case["contrasts"]
            print(
                f"{key:12s}",
                *(
                    f"{pair}={s['paired']:.4f}{'*' if s['result'] else ' '}"
                    for pair, s in contrasts.items()
                ),
            )
    print("Median paired wall ratios. * met the study's directional screen.")
    print("Controller window overlaps only rejected or110t04a.")


if __name__ == "__main__":
    main()
