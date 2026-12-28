"""Replay the two-candidate Spearman counterexample without building a native probe."""

import math
from pathlib import Path
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[2]
STUDY = runpy.run_path(str(ROOT / "docs/evidence/v1.1-opposed-rank/replay.py"))


class OpposedRank(unittest.TestCase):
    def setUp(self):
        self.data = STUDY["load"]()
        self.raw = self.data["files"]["raw.csv"]

    def test_strict_and_tied_decisions(self):
        records = STUDY["replay"](self.data)
        self.assertEqual(len(records), 6)
        hits = {(50, "avx2"), (50, "avx512"), (0, "avx512")}
        for row in records:
            key = row["swap"], row["rung"]
            with self.subTest(key=key):
                observed = float.fromhex(row["cutoff"])
                draw = float.fromhex(row["typed"][0])
                self.assertEqual(
                    row["typed"][1:],
                    [[0], 2 / 21, 0] if key in hits else [[], 1 / 21, 1],
                )
                self.assertEqual(row["injected"][1:], [[], 1 / 21, 1])
                self.assertLess(float.fromhex(row["injected"][0]), observed)
                if key == (0, "avx512"):
                    self.assertEqual(draw, observed)
                elif key == (0, "avx2"):
                    self.assertEqual(math.nextafter(draw, math.inf), observed)
                elif key in hits:
                    self.assertGreater(draw, observed)
                else:
                    self.assertLess(draw, observed)

    def test_provenance(self):
        for path, why in [
            ("experiment.rs", "experiment.rs|probe.rs"),
            ("raw.csv", "raw digest"),
        ]:
            with self.subTest(path=path):
                data = STUDY["load"]()
                data["files"][path] += " "
                with self.assertRaisesRegex(ValueError, why):
                    STUDY["replay"](data)
        self.data["guard"]["rc"] = 1
        with self.assertRaisesRegex(ValueError, "guard receipt"):
            STUDY["replay"](self.data)

    def test_reject_damage_independently_of_hashes(self):
        for before, after, why in [
            ("6dcd50c7f3edc106,0,", "6dcd50c7f3edc106,1,", "draw order"),
            ("6dcd50c7f3edc106,0,", "6dcd50c7f3edc107,0,", "seed"),
            ("48039220663015670", "48039220663015671", "geometry"),
            ("3fefffffffff38ae", "3fefffffffff38af", "finalizer"),
            (",-,-,-,-", ",0,-,-,-", "fault outside"),
            ("decision,0,avx512,1,", "decision,0,avx512,0,", "native decision"),
        ]:
            with self.subTest(why=why):
                self.assertIn(before, self.raw)
                with self.assertRaisesRegex(ValueError, why):
                    STUDY["controls"](self.raw.replace(before, after, 1))


if __name__ == "__main__":
    unittest.main()
