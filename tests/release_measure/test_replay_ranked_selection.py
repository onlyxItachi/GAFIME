"""Host-only checks on the historical installed selector campaigns."""

import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


REPLAY = runpy.run_path(str(Path(__file__).with_name("replay_ranked_selection.py")))


class RankedSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.raw = REPLAY["replay"](REPLAY["read"](), details=True)

    def test_exact_recovery_and_reversal(self):
        self.assertEqual(
            (len(self.raw), sum(map(len, self.raw.values()))), (108, 1488011)
        )
        for r, expected in (
            (1, ("fp32", "pairs", None, 1, "public_ns")),
            (2, ("fp64", "increasing", "pearson", 12880, "native_ns")),
        ):
            rows = list(
                map(json.loads, self.raw[f"cmp{r}-cb44002f.jsonl"].splitlines())
            )
            self.assertEqual(len(rows), 9)
            row = rows[0]
            q = row["selection"][0]
            self.assertEqual(
                (row["precision"], row["shape"], q["metric"], q["k"], list(q)[-2]),
                expected,
            )
        self.assertEqual(
            self.report["cmp"]["resources"]["cb44002f"]["rss_kib"],
            [80256, 82246, 83888],
        )

    def test_regressions_repeat(self):
        losses = {
            f"{p}/{name}"
            for p in ("fp32", "mixed", "fp64")
            for name in (
                "increasing/default-desc/65",
                "increasing/pearson-asc/6440",
                "increasing/pearson-asc/12879",
                "ties/default-desc/12879",
                "ties/pearson-asc/12879",
            )
        }
        for campaign in self.report.values():
            cmp = campaign["comparisons"]["b16ec65a/e51cf24c"]
            for clock in ("public_ns", "native_ns"):
                cells = cmp[clock]["by_cell"]
                self.assertEqual(
                    {k for k, v in cells.items() if v["ratio"] < 1}, losses
                )

    def test_round_losses_survive_aggregation(self):
        cmp = self.report["cmp"]["comparisons"]["b16ec65a/cb44002f"]
        for clock, wins in (("public_ns", 858), ("native_ns", 861)):
            s = cmp[clock]
            self.assertEqual(
                (s["wins"], s["paired_median_wins"], s["cells"]), (144, 144, 144)
            )
            self.assertEqual(
                (s["round_wins"], s["round_ties"], s["rounds"]), (wins, 0, 864)
            )
        self.assertEqual(
            cmp["public_ns"]["by_cell"]["fp64/increasing/default-desc/63"]["paired"][5],
            991530 / 1486610,
        )
        self.assertEqual(cmp["analyze_ns"]["wins"], 3)

    def test_packet_hashes(self):
        original = Path.read_bytes
        for filename in ("manifest.json", "workers.jsonl", "samples.jsonl"):
            with (
                self.subTest(filename=filename),
                patch.object(
                    Path,
                    "read_bytes",
                    lambda path: (
                        original(path) + (b" " if path.name == filename else b"")
                    ),
                ),
                self.assertRaisesRegex(ValueError, "digest"),
            ):
                REPLAY["read"]()

    def test_record_guards_after_unpacking(self):
        for field, edit, reason in (
            ("workers.jsonl", lambda a: a.reverse(), "schedule"),
            ("workers.jsonl", lambda a: a[0].update(exit=1), "interval"),
            ("workers.jsonl", lambda a: a[0].update(meta=""), "meta digest"),
            ("workers.jsonl", lambda a: a[0].update(time=""), "time digest"),
            ("samples.jsonl", lambda a: a.pop(), "sample count"),
            (
                "samples.jsonl",
                lambda a: a[0].update(name="r2-b16ec65a"),
                "sample owner",
            ),
            (
                "samples.jsonl",
                lambda a: a[0].update(case="fp64/ties"),
                "workload order",
            ),
            ("samples.jsonl", lambda a: a[0]["ns"].pop(), "clock stream"),
            ("samples.jsonl", lambda a: a[0]["ns"].reverse(), "jsonl digest"),
            ("common", lambda a: a.update(cpu=[0]), "jsonl digest"),
            ("builds", lambda a: a["b16ec65a"].update(wheel="wrong"), "jsonl digest"),
            ("cases", lambda a: a["fp32/pairs"].update(inputs="wrong"), "jsonl digest"),
            ("cases", lambda a: a["fp32/pairs"]["indices"].reverse(), "jsonl digest"),
            ("cases", lambda a: a["fp32/ties"].update(scores="wrong"), "tied score"),
            (
                "cases",
                lambda a: a["mixed/increasing"]["indices"].reverse(),
                "ordered prefix",
            ),
        ):
            with self.subTest(field=field, reason=reason):
                data = REPLAY["read"]()
                edit(data[field])
                with self.assertRaisesRegex(ValueError, reason):
                    REPLAY["replay"](data)


if __name__ == "__main__":
    unittest.main()
