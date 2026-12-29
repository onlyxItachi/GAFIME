"""Replay the installed selected-membership evidence without importing GAFIME."""

from copy import deepcopy
from pathlib import Path
import runpy
from statistics import median
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-selected-membership"
R = runpy.run_path(str(ROOT / "replay.py"))


class SelectedMembershipStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = R["load"]()
        cls.report = R["verify"](cls.data)

    def test_complete_capture_and_controls(self):
        runs = [r for g in self.data["groups"] for r in g["runs"]]
        self.assertEqual(len(runs), 208)
        self.assertEqual(sum(len(r["row"]["warm"]) for r in runs), 1456)
        self.assertEqual(
            sum((r["row"]["oracle"] or {}).get("checked", 0) for r in runs), 28800
        )
        self.assertEqual(
            [self.report[k]["family"] for k in ("sample", "leaf", "quatern")],
            [70, 74, 75],
        )
        self.assertEqual(self.report["small"]["wall"]["warm"]["B_wins"], 1)
        self.assertEqual(self.report["awake"]["wall"]["warm"]["B_wins"], 3)
        self.assertEqual(self.report["below"]["rss_B_minus_A_KiB"], 4156)
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for row in R["table"](self.report):
            self.assertIn(row, text)

    def test_pair_matched_warm_aggregation(self):
        rows = {
            r["slot"]: r["row"]
            for g in self.data["groups"]
            if g["label"] == "nodraw"
            for r in g["runs"]
        }
        for lane, key in enumerate(("wall", "cpu")):

            def values(arm):
                return [
                    sorted(t[lane] for t in rows[f"{i}{arm}"]["warm"])[3]
                    for i in range(8)
                ]

            a, b = values("A"), values("B")
            ratio = median(x / y for x, y in zip(a, b, strict=True))
            m = self.report["nodraw"][key]["warm"]
            self.assertEqual(m["A_ns"], median(a))
            self.assertEqual(m["B_ns"], median(b))
            self.assertEqual(m["paired_A_over_B"], ratio)
            self.assertNotEqual(m["paired_A_over_B"], median(a) / median(b))

    def test_archive_rejects_appended_data(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "records.json.xz"
            p.write_bytes((ROOT / p.name).read_bytes() + b"\x00" * 4)
            with self.assertRaisesRegex(ValueError, "archive digest"):
                R["load"](p)

    def test_schedule_and_provenance_mutations(self):
        for reason, alter in [
            ("phase order", lambda d: d["groups"].pop()),
            ("pair order", lambda d: d["groups"][0]["runs"].reverse()),
            ("process order", lambda d: d["groups"][0]["runs"][0].update(end_ns=0)),
            ("guard failure", lambda d: d["groups"][0]["guard"]["finish"].update(rc=1)),
            (
                "provenance",
                lambda d: d["provenance"]["arms"]["B"].update(tree="0" * 40),
            ),
        ]:
            with self.subTest(reason=reason):
                data = deepcopy(self.data)
                alter(data)
                with self.assertRaisesRegex(ValueError, reason):
                    R["verify"](data)

    def test_case_and_measurement_mutations(self):
        for reason, alter in [
            ("environment", lambda row: row.update(wheel="0" * 64)),
            ("random_seed", lambda row: row["config"].update(random_seed=7)),
            ("family or counters", lambda row: row["counters"].clear()),
            ("selection", lambda row: row["changed"].update(id_is_index=49)),
            ("oracle coverage", lambda row: row["oracle"].update(checked=149)),
            ("cross-arm", lambda row: row["oracle"].update(samples="0" * 64)),
            ("cross-arm", lambda row: row["changed"].update(decision="0" * 64)),
            ("warm count", lambda row: row["warm"].pop()),
            ("clock", lambda row: row.update(update=[True, 1])),
            ("capture digest", lambda row: row["warm"][0].__setitem__(0, 1)),
        ]:
            with self.subTest(reason=reason):
                data = deepcopy(self.data)
                alter(data["groups"][0]["runs"][1]["row"])
                with self.assertRaisesRegex(ValueError, reason):
                    R["verify"](data)
