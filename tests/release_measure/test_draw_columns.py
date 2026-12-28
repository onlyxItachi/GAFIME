"""Offline launch, identity and counterchecks for installed Core column reuse."""

from hashlib import sha256
import json
from pathlib import Path
import random
import runpy
from statistics import median

import pytest

DATA = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-draw-columns"
REPLAY = runpy.run_path(str(DATA / "replay.py"))
load, recover = REPLAY["load"], REPLAY["recover"]


def test_launch_plans():
    meta, *_ = load()
    orders = {
        "columns": "signals eager tiny repeat off one some none flex mask all components",
        "columns-follow": "fixedonly f64b narrow par high",
        "columns-gap": "gap49054 gap49055 gap56488 gap56489",
    }
    commands = iter(REPLAY["schedule"](meta))
    for stage, groups in orders.items():
        spec = meta["stages"][stage]
        shuffled = groups.split()
        rng = random.Random(spec["seed"])
        plan = []
        arms = ["SX", "XS", "XS", "SX"]
        if stage == "columns-follow":
            arms.extend(["SX", "XS"])
        for n, order in enumerate(arms, 1):
            rng.shuffle(shuffled)
            for group in shuffled:
                runner = "draw-col-four" if group == "par" else "draw-columns"
                for arm in order:
                    tag, name, flags = next(commands)
                    assert tag == stage and name == f"{group}-{n}{arm}"
                    plan.append(
                        f"column-{name} cpu {' '.join(spec['resources'])} bash ops/{runner}.sh "
                        f"{group} {n} {arm} {meta['arms'][arm]['source']} {flags}\n"
                    )
        assert (
            sha256("".join(plan).encode()).hexdigest()
            == meta["local_script_sha256"][stage + ".plan"]
        )
    assert next(commands, None) is None


def test_coverage_and_paired_clocks():
    data = load()
    files, clocks, logs, budget, report = recover(*data)
    assert len(budget.splitlines()) == 2 * 188 + len(data[0]["guard_samples"])
    assert len(files) == len(clocks) == len(logs) == 188
    assert len(report) == 79 and len(data[2]) == 78 and len(data[-1]) == 660
    assert len(set(data[0]["arms"][a]["wheel"] for a in "SX")) == 2
    rows = {}
    for key, raw in files.items():
        group, position = key.split("-")
        records = list(map(json.loads, raw.splitlines()))
        assert len(logs[key].splitlines()) == 7 and clocks[key] in logs[key]
        assert b"$CHECKOUT/tests/release_measure/time_draw_axes.py: OK" in logs[key]
        for item in records:
            identity = data[0]["arms"][position[-1]]
            assert all(item[k] == identity[k] for k in ("source", "wheel", "extension"))
            assert item["reverse"] is (int(position[0]) % 2 == 0)
            assert item["cpu"] == ([2, 3, 4, 5] if group == "par" else [2, 3])
            assert int(item["rayon"]) == len(item["cpu"])
            rows[group, position, tuple(item["case"])] = item
    assert len(rows) == 660
    assert sum(x["case"][4] for x in rows.values()) == 8380
    proofs = [x["oracle"] for x in rows.values() if x["oracle"]]
    assert sum(x["checked"] for x in proofs) == 11544
    assert sum(x.get("bootstrap", {}).get("checked", 0) for x in proofs) == 6912
    sequence = list(files)
    gap = sequence[sequence.index("high-6X") + 1 : sequence.index("high-6S")]
    assert len(gap) == 32 and all(name.startswith("gap") for name in gap)
    for arm in "SX":
        for i in range(1, 5):
            group = rows[
                "components", f"{i}{arm}", ("mixed", "fixed", "fixed-mi", 16391, 15, 1)
            ]
            isolated = rows["fixedonly", f"{i}{arm}", tuple(group["case"])]
            assert len(group["ns"]) == 3 and len(isolated["ns"]) == 7
            assert (
                group["pid"] != isolated["pid"]
                and group["output"] == isolated["output"]
            )
    readme = (DATA / "README.md").read_text(encoding="utf-8").splitlines()
    for r in report:
        group, case = r["group"], r["case"]
        assert REPLAY["table_row"](r) in readme
        n = 6 if group in ("par", "high", "fixedonly", "f64b", "narrow") else 4
        assert ("resident_ns" in r) == (group in ("signals", "repeat"))
        assert ("peak_kib" in r) == (
            group
            not in ("off", "one", "signals", "components", "tiny", "repeat", "f64b")
        )
        pairs = []
        for i in range(1, n + 1):
            left, right = (rows[group, str(i) + arm, tuple(case)] for arm in "SX")
            for k in ("output", "replaced", "oracle", "metrics", "inputs", "family"):
                assert left[k] == right[k]
            pairs.append((median(left["ns"]), median(right["ns"])))
        a, b = zip(*pairs)
        warm = r["warm_ns"]
        assert warm["ratio"] == median(a) / median(b)
        assert warm["paired_median"] == median(x / y for x, y in pairs)
        assert warm["wins"] == sum(x > y for x, y in pairs)
        for i, omitted in enumerate(warm["omit_round"]):
            assert omitted == median(a[:i] + a[i + 1 :]) / median(b[:i] + b[i + 1 :])


def test_mask_and_limit_controls():
    *_, report = recover(*load())
    assert (REPLAY["OWNER"], REPLAY["SLOT"]) == (24, 80)
    columns = {r["group"]: r["usable_columns"] for r in report}
    for n, slots, delta in [
        (49054, 6, 244),
        (49055, 6, -98),
        (56488, 1, 176),
        (56489, 1, -121),
    ]:
        assert 2**24 - 24 - 9 * n * 32 - slots * (9 * n + 80) == delta
    assert all(r["target_eligible"] for r in report if r["group"] in ("none", "one"))
    assert all(
        r["window_slots"] == 24 and not r["target_eligible"]
        for r in report
        if r["group"] == "flex"
    )
    for g, n in (
        ("gap49054", 6),
        ("gap49055", 5),
        ("gap56488", 1),
        ("gap56489", 0),
        ("some", 3),
        ("none", 0),
        ("flex", 0),
        ("high", 0),
        ("one", 0),
    ):
        assert columns[g] == list(range(n))
    assert columns["mask"] == [0, 2, 4]
    for r in report:
        if r["case"][1] == "missing" or r["case"][2] in ("fixed-mi", "pearson"):
            assert not r["usable_columns"]


def test_corruption():
    meta, prev, cells, workers, samples = load()

    def replay(**changed):
        return recover(
            meta,
            prev,
            cells,
            changed.get("workers", workers),
            changed.get("samples", samples),
        )

    with pytest.raises(ValueError, match="schedule"):
        replay(workers=workers[::-1])
    with pytest.raises(ValueError, match="guard"):
        replay(workers=[dict(workers[0], rc="1"), *workers[1:]])
    with pytest.raises(ValueError, match="SHA-256"):
        replay(samples=[dict(samples[0], ns="1 2 3"), *samples[1:]])
    tie = next(c for c in cells if c["case"][:3] == ["fp64", "ties", "joint"])
    tie["replaced"][0] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch for tiny-"):
        replay()
    tie["oracle"]["counts"][0][0] = 8
    with pytest.raises(ValueError, match="maxT counts"):
        REPLAY["check"](tie)
    missing = next(c for c in cells if c["case"][:3] == ["fp32", "missing", "rank"])
    flat = next(
        c for c in cells if c["case"][:4] == ["fp32", "fixed", "fixed-mi", 65537]
    )
    flat["oracle"]["counts"][0][0] = 14
    with pytest.raises(ValueError, match="degenerate MI"):
        REPLAY["check"](flat)
    missing["eligible"] = True
    with pytest.raises(ValueError, match="target flag"):
        REPLAY["check"](missing)


def test_wrapper_restoration(tmp_path):
    files = {"case-1S": b"{}\n"}
    clocks = {"case-1S": b"1 0 1 2 3 4\n"}
    log = b"guard start\n$CHECKOUT/tests/release_measure/time_draw_axes.py: OK\n"
    portable = {"case-1S": log}
    exact = {"case-1S": log.replace(b"$CHECKOUT", b"local-copy")}
    meta = {
        "sha256": {
            "logs": sha256(exact["case-1S"]).hexdigest(),
            "portable": sha256(log).hexdigest(),
        }
    }
    for name, contents in REPLAY["streams"](files, clocks, exact):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(contents)
    for expected in (exact, portable):
        REPLAY["compare"](tmp_path, meta, files, clocks, expected)
    (tmp_path / "column-case-1S.log").write_bytes(log.replace(b"$CHECKOUT", b"other"))
    with pytest.raises(ValueError, match="guard log digest"):
        REPLAY["compare"](tmp_path, meta, files, clocks, portable)
