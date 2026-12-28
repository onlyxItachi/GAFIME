"""Small host-only checks. No GAFIME import, GPU or timing."""

import numpy as np
import pytest

import time_device_extrema as study


def test_matched_inputs_and_known_permutations():
    for profile in ("fp32", "mixed", "fp64"):
        x, y, z = study.inputs("all", profile)
        control = study.inputs("single", profile)
        assert all(a.tobytes() == b.tobytes() for a, b in zip((x, y, z), control))
    target = np.arange(8)
    assert study.shuffled(target, 0).tolist() == [2, 3, 4, 5, 6, 7, 0, 1]
    assert study.shuffled(target, 4).tolist() == [1, 7, 6, 5, 2, 4, 0, 3]


@pytest.mark.parametrize("scalar", [np.float32, np.float64])
def test_signed_tie_order_exceedances_and_typed_division(scalar):
    ids = [("interaction:10", (0,)), ("interaction:2", (1,))]
    scores = np.array([[-0.75, 0.5], [0.75, np.nan]], dtype=scalar)
    metrics = ("spearman", "mutual_info")
    maxima = [
        study.extreme(np.array([[v, 0.25], [np.inf, 0.0]], dtype=scalar), metrics).max(
            axis=0
        )
        for v in (-0.75, -0.5, 0.125, 0.25, 0.5)
    ]
    tested, signal = study.expected(ids, scores, maxima, metrics, 0.2)
    tied, floor = (float(scalar(i) / scalar(6)) for i in (2, 1))
    assert tested == [(ids[1], [tied, 1.0]), (ids[0], [tied, floor])]
    assert signal


def receipts(single_only=False):
    records = []
    for i, arm in enumerate(("off", "on", "on", "off", "off", "on", "on", "off")):
        pair = 1 + i // 2
        w = pair if arm == "off" else 2
        cases = {}
        for name in ("single",) if single_only else study.CASES:
            ns = {phase: [[w, 1]] for phase in study.PHASES}
            ns["warm"] = [[1, 1], [w, 1], [200, 1]] * (5 if single_only else 1)
            cases[name] = dict(proof=name, ns=ns)
        records.append(
            dict(
                start_ns=i * 2 + 1,
                end_ns=i * 2 + 2,
                pid=20 + i,
                pair=pair,
                arm=arm,
                artifact=dict(source=arm, wheel=arm, native=arm),
                common=dict(payload="same", single_only=single_only),
                cases=cases,
            )
        )
    return records


def test_process_medians_follow_actual_pair_order_and_keep_regressions():
    ratios = study.compare(receipts()[::-1])["off_over_on_wall"]
    assert ratios["all"]["warm"] == dict(pairs=[0.5, 1, 1.5, 2], median=1.25)


def test_single_metric_requires_all_fifteen_replays():
    records = receipts(single_only=True)
    ratios = study.compare(records)["off_over_on_wall"]
    assert list(ratios) == ["single"]
    assert ratios["single"]["warm"] == dict(pairs=[0.5, 1, 1.5, 2], median=1.25)
    records[-1]["cases"]["single"]["ns"]["warm"] = [[1, 1]] * 3
    with pytest.raises(ValueError, match="timings"):
        study.compare(records)


@pytest.mark.parametrize("row,value", [(0, None), (1, True), (2, 0)])
def test_invalid_or_changed_mode(row, value):
    records = receipts()
    records[row]["common"]["single_only"] = value
    with pytest.raises(ValueError):
        study.compare(records)


@pytest.mark.parametrize(
    "change", ["pid", "order", "overlap", "payload", "native", "sample", "proof"]
)
def test_bad_pair_fails_closed(change):
    records = receipts()
    if change == "pid":
        records[1]["pid"] = records[0]["pid"]
    elif change == "order":
        records[1]["pair"] = 2
    elif change == "overlap":
        records[1]["start_ns"] = records[0]["end_ns"]
    elif change == "payload":
        records[2]["common"]["payload"] = "other"
    elif change == "native":
        for record in records:
            record["artifact"]["native"] = "same"
    elif change == "sample":
        records[3]["cases"]["all"]["ns"]["warm"].pop()
    else:
        records[2]["cases"]["single"]["proof"] = "changed"
    with pytest.raises(ValueError):
        study.compare(records)
