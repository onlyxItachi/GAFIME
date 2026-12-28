"""Synthetic four-worker comparisons with no engine or timing dependency."""

import json
from pathlib import Path
import runpy

import pytest

HELPER = runpy.run_path(str(Path(__file__).with_name("compare_draw_axes.py")))
compare = HELPER["compare"]
ROUNDS = [1, 2, 3, 4]


def streams(shapes=("signal-fixed",)):
    result = []
    for number, order in enumerate(("ABDC", "BCAD", "CDBA", "DACB"), 1):
        for arm in order:
            reverse = number % 2 == 0
            speed = dict(A=100, B=60, C=99, D=50)[arm]
            lines = []
            for shape in reversed(shapes) if reverse else shapes:
                case = ["mixed", shape, "default", 1025, 25, 3]
                output = ["a" * 64] * 3
                ns = [speed + 10, speed, speed - 5]
                family = 6 if shape == "signal-fixed" else 12
                record = dict(
                    **HELPER["SCRIPTS"],
                    source=HELPER["HEADS"][arm],
                    wheel=arm.lower() * 64,
                    extension=str("ABCD".index(arm)) * 64,
                    reverse=reverse,
                    pid=1 + len(result),
                    cpu=[2, 3],
                    rayon="2",
                    cache_size=None,
                    python="3.15",
                    numpy="2.4",
                    case=case,
                    ns=ns,
                    warm_median_ns=speed,
                    output=output,
                    inputs=["b" * 64] * 2,
                    replaced=["c" * 64] * 3,
                    counters=[family * 25, family, family],
                    family=family,
                    eligible=True,
                    metrics=["pearson", "spearman", "mutual_info", "r2"],
                    pre_oracle_kib=121,
                    peak_kib=131,
                    **{k: 120 for k in HELPER["CLOCKS"]},
                    signal=dict(
                        metric_ids=[1, 2, 3, 4],
                        anchor="interaction:0",
                        detected=False,
                        p_values=[1 / 26] * 4,
                        p_limit=0.05,
                        std_limit=0.1,
                    ),
                    oracle=dict(
                        checked=family * 4,
                        bootstrap=dict(checked=family * 12, samples="b" * 64),
                    ),
                    resident=dict(
                        ns=ns,
                        first_ns=120,
                        after_mutation_ns=122,
                        case=case,
                        output=output,
                    ),
                )
                lines.append(json.dumps(record))
            result.append("\n".join(lines))
    return result


def test_balanced_order_ratios_and_single_case_memory():
    workers = streams()
    [cell] = compare(workers, ROUNDS)["results"]
    assert cell["warm_ns"] == [100, 60, 99, 50]
    assert cell["resident_comparisons"]["B/D"] == [1.2, 4]
    assert cell["warm_comparisons"]["A/D"] == [2.0, 4]
    assert cell["pre_oracle_kib"] == [121] * 4
    assert not cell["signal"]["detected"]
    workers = streams(("signal-fixed", "signal-screen"))
    rows = compare(workers, ROUNDS)["results"]
    assert [row["family"] for row in rows] == [6, 12]
    assert all("peak_kib" not in row for row in rows)
    assert compare(workers[4:8], [2])["results"][0]["warm_comparisons"]["A/D"] == [
        2.0,
        1,
    ]
    workers[4] = "\n".join(reversed(workers[4].splitlines()))
    with pytest.raises(ValueError, match="coverage"):
        compare(workers, ROUNDS)


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("pid", 1, "repeated worker"),
        ("reverse", False, "wrong worker"),
        ("wheel", "0" * 64, "identity"),
        ("runner", "0" * 64, "runner"),
        ("warm_median_ns", 1, "median"),
        ("cpu", [4, 5], "cpu"),
        ("replaced", ["1" * 64] * 3, "replaced"),
        ("counters", [0, 0, 0], "counters"),
        ("oracle", dict(checked=24, bootstrap=dict(checked=71)), "bootstrap"),
        (
            "oracle",
            dict(checked=24, bootstrap=dict(checked=72, samples="1" * 64)),
            "oracle",
        ),
        ("signal", dict(detected=True), "signal"),
    ],
)
def test_rejects_worker_drift(key, value, error):
    workers = streams()
    record = json.loads(workers[-1])
    record[key] = value
    workers[-1] = json.dumps(record)
    with pytest.raises(ValueError, match=error):
        compare(workers, ROUNDS)
