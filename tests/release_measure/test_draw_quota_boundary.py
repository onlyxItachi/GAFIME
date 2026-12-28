"""No installed payload, allocations or clocks for the quota cases."""

from pathlib import Path
import runpy

import pytest

api = runpy.run_path(str(Path(__file__).with_name("draw_quota.py")))
quota = api["quota"]
args = [
    "run",
    api["BUILDS"]["R"][0],
    "dist/test.whl",
    "--rows",
    "186407",
    "--metrics",
    "joint",
    "--workers",
    "2",
    "--round",
    "1",
]


def test_capacity_boundaries():
    assert quota(186407, "joint", 2, "R") == dict(
        columns=6, targets=4, retained_bytes=2**24 - 82
    )
    assert quota(186408, "joint", 2, "R") == dict(
        columns=5, targets=5, retained_bytes=2**24 - 72
    )
    for n in api["ROWS"]:
        for label in api["METRICS"]:
            for workers in (1, 2):
                old = quota(n, label, workers, "X")
                plan = quota(n, label, workers, "R")
                assert old["columns"] == 0
                assert (
                    old["retained_bytes"] <= 2**24 and plan["retained_bytes"] <= 2**24
                )
                assert plan["targets"] >= 2 * workers
                expected = 5 if label == "joint" and n >= 186408 and workers == 2 else 6
                if n == 350115:
                    expected = 5 - 2 * workers
                assert plan["columns"] == expected


def test_cli_rejects_unplanned_cases_before_import():
    parse = api["parse"]
    a = parse(args)
    assert (a.draws, a.bootstrap, a.repeats, a.resident, a.reverse) == (
        25,
        1,
        3,
        False,
        False,
    )
    for flags in (
        "--workers 3",
        "--rows 186409",
        "--rows 186301 --metrics rank",
        "--precision mixed",
        "--resident",
        "--metrics mi",
        "--draws 26",
        "--round 0",
    ):
        with pytest.raises(SystemExit):
            parse(args + flags.split())


def record(arm, index):
    source, wheel, extension = api["BUILDS"][arm]
    warm = 200 if arm == "X" else 100
    i = index // 2 + 1
    return dict(
        **api["SCRIPTS"],
        source=source,
        wheel=wheel,
        extension=extension,
        case=["mixed", "fixed", "joint", 186407, 25, 1],
        pid=index + 1,
        reverse=i % 2 == 0,
        rayon="2",
        cache_size="1",
        cpu=[2, 3],
        family=6,
        counters=[150, 6, 6],
        metrics=["spearman", "mutual_info"],
        axis_bytes=186407 * 9,
        eligible=False,
        inputs=["a" * 64] * 2,
        output=["b" * 64] * 3,
        replaced=["c" * 64] * 3,
        oracle=dict(maxima="d" * 64, checked=12, counts=[[2, 4]] * 6),
        ns=[warm + 1, warm, warm - 1],
        warm_median_ns=warm,
        peak_kib=1500,
        compile_ns=40,
        first_ns=40,
        eager_ns=40,
        replace_ns=10,
        after_replace_ns=40,
        scale=dict(
            launcher=api["digest"](api["HERE"]),
            verifier=api["VERIFIER"],
            round=i,
            start=2000 * index + 1,
            stop=2000 * index + 1900,
            quota=quota(186407, "joint", 2, arm),
        ),
    )


def test_comparison():
    compare = api["compare"]
    for trial in ("R", "I"):
        order = "RXXRXRRX".replace("R", trial)
        rows = [record(a, i) for i, a in enumerate(order)]
        assert compare(rows)["paired_warm"] == [2] * 4
        for edit in (
            lambda r: r.reverse(),
            lambda r: r.pop(),
            lambda r: r[1].update(pid=1),
            lambda r: r[2]["scale"].update(start=51),
            lambda r: r[0]["oracle"].update(checked=6),
            lambda r: r[0]["oracle"].update(maxima="3" * 64),
            lambda r: r[1].update(counters=[149, 6, 6]),
            lambda r: r[1]["scale"]["quota"].update(columns=1),
        ):
            bad = [record(a, i) for i, a in enumerate(order)]
            edit(bad)
            with pytest.raises(ValueError):
                compare(bad)
