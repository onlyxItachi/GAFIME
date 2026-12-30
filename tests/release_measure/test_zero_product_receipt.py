"""Check the Z32D archive and its offline reconstruction with the standard library."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import runpy
from statistics import median
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-zero-product"
R = runpy.run_path(str(ROOT / "replay.py"))


class ZeroProductReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = R["load"]()
        cls.report = R["verify"](cls.data)

    def test_summary_and_coverage(self):
        self.assertEqual(
            R["stamp"](self.report),
            "cc886cc6d12f25eb6c44217ef67f430b8175e07b000ed2f2c87c0d75ca36dfa3",
        )
        cases = list(self.report["proof"].values())
        self.assertEqual(len(cases), 24)
        self.assertEqual(sum(i["oracle"]["checked"] for i in cases), 931)
        self.assertEqual(sum(i["oracle"]["draws"] for i in cases), 253)
        self.assertEqual(sum(not i["proof"]["changed"]["decision"] for i in cases), 14)
        rows = self.data["rows"]
        self.assertEqual(len(rows), 24)
        self.assertEqual(
            sum(
                len(i["ns"].get("warm", ())) for r in rows.values() for i in r["cases"]
            ),
            480,
        )
        for name, row in rows.items():
            self.assertEqual(
                sha256(R["wire"](row)).hexdigest(), self.report["files"][name]
            )
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for line in R["table"](self.report):
            self.assertIn(line, readme)

    def test_precision_and_last_draw_tie(self):
        self.assertEqual(
            [R["decimal_sign"](p) for p in ["fp32", "mixed", "fp64"]], [-1, 0, 1]
        )
        winners, directions = R["seed_witness"]()
        self.assertEqual(winners, [[32, [0, 1]]])
        self.assertEqual(len(directions), 33)
        self.assertEqual({tuple(k) for k in directions}, {(1, 0, 5), (3, 2, 4)})
        for profile in ("fp32", "mixed", "fp64"):
            name = "seed-" + profile
            spec = self.report["plan"]["specs"][name]
            row = self.report["proof"][name]
            hits = row["oracle"]["hits"][0][0]
            self.assertEqual(hits, len(winners))
            self.assertEqual((hits + 1) / (spec["draws"] + 1), spec["p_limit"])
            self.assertTrue(row["proof"]["original"]["decision"])

    def test_matched_process_medians_and_noisy_control(self):
        def sample(i, role, name):
            rows = self.data["rows"][f"{i:02d}-{role}.json"]["cases"]
            return median(
                w for row in rows if row["name"] == name for w, _ in row["ns"]["warm"]
            )

        pairs = [
            (sample(i, "A", "raw-mixed"), sample(i, "B", "raw-mixed"))
            for i in (2, 3, 5, 6, 7, 8, 10, 11)
        ]
        r = self.report["comparison"]["AB"]["all"]["raw-mixed"]["wall"]["warm"]
        self.assertEqual(r["paired"], median(a / b for a, b in pairs))
        self.assertNotEqual(
            r["paired"], median(a for a, _ in pairs) / median(b for _, b in pairs)
        )
        self.assertEqual(r["right_faster"], 8)
        aa = self.report["comparison"]["XY"]["all"]["rank-fp32"]["wall"]["warm"]
        self.assertEqual(
            aa["ratios"][1], sample(9, "X", "rank-fp32") / sample(9, "Y", "rank-fp32")
        )
        self.assertLess(aa["ratios"][1], 0.72)
        self.assertEqual(
            self.report["comparison"]["AB"]["all"]["tiny"]["wall"]["warm"][
                "right_faster"
            ],
            3,
        )

    def test_appended_archive_bytes(self):
        raw = (ROOT / "records.json.xz").read_bytes() + bytes(4)
        path = SimpleNamespace(open=lambda mode: BytesIO(raw))
        with self.assertRaisesRegex(ValueError, "archive digest"):
            R["load"](path)

    def test_receipt_mutations(self):
        for reason, alter in [
            ("arm provenance", lambda d: d["spec"]["sources"]["B"].reverse()),
            ("phase inventory", lambda d: d["rows"].pop("09-Y.json")),
            ("guard outcome", lambda d: d["guards"][4].update(rc=1)),
            ("arm assignment", lambda d: d["rows"]["02-A.json"].update(role="B")),
            (
                "worker identity",
                lambda d: d["rows"]["04-X.json"]["identity"].update(wheel="0" * 64),
            ),
            ("process order", lambda d: d["rows"]["03-B.json"].update(finish_ns=1)),
            ("swap-out", lambda d: d["rows"]["10-A.json"].update(swap_end=0)),
            ("case order", lambda d: d["rows"]["05-A.json"]["cases"].reverse()),
        ]:
            with self.subTest(reason=reason):
                data = deepcopy(self.data)
                alter(data)
                with self.assertRaisesRegex(ValueError, reason):
                    R["verify"](data)

    def test_semantics_and_sample_mutations(self):
        # Row digests are regenerated by verify, so these exercise deeper checks.
        for reason, filename, index, alter in [
            ("descriptor extent", "00-A", 0, lambda c: c["oracle"]["combos"].clear()),
            (
                "zero-product maxT",
                "00-A",
                0,
                lambda c: c["oracle"]["hits"][5].__setitem__(0, 8),
            ),
            (
                "directed membership",
                "01-B",
                6,
                lambda c: c["oracle"]["directed"][0].__setitem__(0, 0),
            ),
            ("seed witness", "01-B", 10, lambda c: c["oracle"]["winners"].clear()),
            ("decimal rank", "01-B", 15, lambda c: c["oracle"].update(decimal=0)),
            (
                "cross-arm proof",
                "00-B",
                4,
                lambda c: c["proof"]["changed"].update(p="0" * 64),
            ),
            ("logical work", "02-B", 3, lambda c: c["proof"]["counters"].clear()),
            (
                "timed report",
                "02-B",
                0,
                lambda c: c["proof"]["original"].update(scores="stale"),
            ),
            ("sample count", "02-B", 1, lambda c: c["ns"]["warm"].pop()),
            (
                "clock value",
                "02-B",
                0,
                lambda c: c["ns"]["warm"][0].__setitem__(0, True),
            ),
            (
                "sealed summary digest",
                "02-B",
                0,
                # Lower the minimum wall time without altering either median.
                lambda c: min(c["ns"]["warm"]).__setitem__(0, 1),
            ),
        ]:
            with self.subTest(reason=reason):
                data = deepcopy(self.data)
                alter(data["rows"][filename + ".json"]["cases"][index])
                with self.assertRaisesRegex(ValueError, reason):
                    R["verify"](data)
