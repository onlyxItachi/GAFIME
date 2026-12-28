"""Offline checks for the ordered compact rank study. Never runs the probe."""

from pathlib import Path
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[2]
STUDY = runpy.run_path(str(ROOT / "docs/evidence/v1.1-midrank-pairs/replay.py"))


class MidrankPairs(unittest.TestCase):
    def setUp(self):
        self.data = STUDY["load"]()

    def test_decisions_and_calibration(self):
        report = STUDY["replay"](self.data)
        self.assertEqual((report["scores"], report["different"]), (443, 97))
        for name, result in report["decisions"].items():
            scalar = name == "scalar"
            self.assertEqual(result["hits"], [] if scalar else [0])
            self.assertEqual(result["p"], (1 if scalar else 2) / 21)
            self.assertEqual(result["nominal_signal"], scalar)
            self.assertEqual(result["top"], int(not scalar))
        rows = report["calibration"]
        self.assertEqual(len(rows), 9)
        self.assertEqual([r["wins"] for r in rows], [[0, 4, 4]] * 2 + [[4, 4, 4]] * 7)
        self.assertEqual(rows[4]["n"], 300080)
        self.assertAlmostEqual(rows[4]["median_us"][3], 44.626, places=3)

    def test_reject_source_or_receipt_changes(self):
        for field, pattern in (
            ("ordered.rs", "ordered.rs"),
            ("process1.csv", "wrapper digest"),
        ):
            data = STUDY["load"]()
            data["files"][field] += " "
            with self.assertRaisesRegex(ValueError, pattern):
                STUDY["replay"](data)
        self.data["guards"][1]["rc"] = 1
        with self.assertRaisesRegex(ValueError, "guard"):
            STUDY["replay"](self.data)

    def test_control_checks_without_hashes(self):
        raw = self.data["files"]["processcheck.csv"]
        with self.assertRaisesRegex(ValueError, "decision"):
            STUDY["controls"](raw.replace("decision,0,0,0,1", "decision,0,0,1,2"))
        with self.assertRaisesRegex(ValueError, "short regrouping"):
            STUDY["controls"](
                raw.replace(
                    "score,1,pairs,0000000000000000",
                    "score,1,pairs,3ff0000000000000",
                    1,
                )
            )
        with self.assertRaisesRegex(ValueError, "draw-zero maximum"):
            STUDY["controls"](
                raw.replace("W-0,3fefffffffffd000", "W-0,0000000000000000")
            )

    def test_trial_checks_without_hashes(self):
        files = self.data["files"]
        bits, _ = STUDY["controls"](files["processcheck.csv"])
        line, rest = files["process1.csv"].split("\n", 1)
        for j, value, pattern in (
            (7, "1", "trial order"),
            (-3, "0", "clock or calls"),
            (-2, "511", "clock or calls"),
            (-1, "0000000000000000", "exact pair"),
        ):
            fields = line.split(",")
            fields[j] = value
            files["process1.csv"] = ",".join(fields) + "\n" + rest
            with self.assertRaisesRegex(ValueError, pattern):
                STUDY["calibrate"](files, self.data["guards"], bits)


if __name__ == "__main__":
    unittest.main()
