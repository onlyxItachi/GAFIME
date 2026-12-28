"""Offline provenance, numerical and aggregation checks for adaptive MI term reuse."""

from collections import Counter
from itertools import pairwise, permutations
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[2]
STUDY = runpy.run_path(str(ROOT / "docs/evidence/v1.1-mi-terms/replay.py"))


class AdaptiveTerms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = STUDY["load"]()
        cls.files = STUDY["verify"](cls.data)
        cls.guards = cls.data["guards"]
        cls.fixtures, _ = STUDY["tables"](cls.files)

    def test_process_comparisons_and_negative_controls(self):
        report = STUDY["replay"](self.data, cells=True)
        self.assertEqual(
            [report[k] for k in ("tables", "jobs", "paired_rounds", "durations")],
            [87, 348, 8352, 50112],
        )
        all_cases = report["groups"]["all"]
        dense = report["groups"]["dense16"]
        for mode, ratio, losses, wins in (
            ("joint32", 2.24282, 9, 576),
            ("joint64", 3.17356, 9, 576),
            ("labels32", 1.45966, 11, 575),
            ("labels64", 1.84022, 10, 576),
        ):
            self.assertEqual(all_cases[mode]["u_losses"], losses)
            self.assertEqual(dense[mode]["cases"], 24)
            self.assertEqual(dense[mode]["beat_controls"], {"T": 24, "U": 24, "S": 24})
            self.assertEqual(dense[mode]["u_wins"], wins)
            self.assertAlmostEqual(dense[mode]["medians"]["AU"], ratio, places=5)
        shape = report["groups"]["shape16"]
        self.assertEqual(sum(g["cases"] for g in shape.values()), 188)
        self.assertEqual(sum(g["beat_controls"]["U"] for g in shape.values()), 173)
        self.assertEqual(sum(g["u_losses"] for g in shape.values()), 3)
        self.assertEqual(sum(c["skip"] and c["U_all"] > 1 for c in report["cells"]), 69)
        cells = {(c["id"], c["mode"]): c for c in report["cells"]}
        reference = cells[73, "labels64"]
        self.assertAlmostEqual(reference["A_us"], 77.421, places=3)
        self.assertAlmostEqual(reference["U_us"], 37.687, places=3)
        self.assertAlmostEqual(reference["by_process"]["AU"][0], 2.138898, places=6)
        self.assertAlmostEqual(cells[35, "joint64"]["PU"], 0.85173, places=5)
        self.assertAlmostEqual(cells[2, "joint64"]["AU"], 0.5833, places=4)

    def test_hits_and_unusable_populations(self):
        collision, large = self.fixtures[35], self.fixtures[85]
        self.assertEqual(
            tuple(collision[k] for k in ("occupied", "rx", "cy", "keys", "th", "uh")),
            (256, 1, 1, 16, 15, 0),
        )
        self.assertEqual((large["occupied"], large["th"], large["uh"]), (9216, 0, 8819))
        rare = [r for r in self.fixtures if r["pattern"] == "rare"]
        self.assertEqual(len(rare), 5)
        for row in rare:
            self.assertEqual((row["rx"], row["cy"], row["th"], row["uh"]), (5, 1, 0, 0))
        self.assertEqual(sum(r["pairs"] <= 9 for r in self.fixtures), 75)
        self.assertEqual(sum(max(r["rx"], r["cy"]) <= 3 for r in self.fixtures), 68)
        self.assertEqual(sum(r["rx"] == r["cy"] == 1 for r in self.fixtures), 39)

    def test_orders_balance_slots_and_adjacencies(self):
        orders, arms = STUDY["ORDERS"], STUDY["ARMS"]
        for column in zip(*orders, strict=True):
            self.assertCountEqual(column, arms)
        edges = Counter(edge for order in orders for edge in pairwise(order))
        self.assertEqual(edges, Counter(permutations(arms, 2)))

    def test_source_and_receipts(self):
        original = self.data["files"]
        for name, error in (
            ("required", "build manifest"),
            ("reviewed", "review manifest"),
            ("pin_precision.rs", "source identity"),
            ("control.rs", "duplicate inputs"),
            ("terms.rs", "receipt terms.rs"),
            ("grid.csv", "receipt grid.csv"),
            ("process3.csv", "receipt process3.csv"),
            ("summary.csv", "receipt summary.csv"),
            ("unknown", "file inventory"),
        ):
            files = {**original, name: original.get(name, "") + " "}
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, error):
                STUDY["verify"]({**self.data, "files": files})
        joint = self.data["joints"].copy()
        joint[-1] += 1
        with self.assertRaisesRegex(ValueError, "receipt joints.bin"):
            STUDY["verify"]({**self.data, "joints": joint})

    def test_guards_and_stack(self):
        for key, value in (
            ("rc", 1),
            ("reason", "budget"),
            ("elapsed", 14.0),
            ("step", "4"),
            ("start", self.guards[0]["start"]),
            ("output", "0" * 64),
        ):
            guards = self.guards.copy()
            guards[2] = {**guards[2], key: value}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "guard"):
                STUDY["verify"]({**self.data, "guards": guards})
        frames = self.data["frames"].copy()
        self.assertEqual(frames["32/u32/T"]["frame"], 2920)
        self.assertEqual(frames["64/u32/U"]["frame"], 7832)
        self.assertEqual(frames["64/u64/U"]["frame"], 10152)
        frames["64/u32/U"] = {**frames["64/u32/U"], "sub": [3688]}
        with self.assertRaisesRegex(ValueError, "frame arithmetic"):
            STUDY["verify"]({**self.data, "frames": frames})

    def test_tables_without_digest_checks(self):
        for name, value, why in (
            ("check.log", "", "preflight"),
            ("joints.bin", self.files["joints.bin"][:-1], "truncated table"),
            ("joints.bin", self.files["joints.bin"] + b"x", "table count"),
            (
                "joints.bin",
                b"\0" * 64 + self.files["joints.bin"][64:],
                "joint partition",
            ),
        ):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                STUDY["tables"]({**self.files, name: value})
        for field, value, why in (
            ("pattern", "balanced", "fixture"),
            ("nx", "5", "dimensions"),
            ("th", "10", "reuse census"),
            ("uh", "10", "reuse census"),
            ("bits32", str(2**32), "result sign"),
            ("bits64", str(0x7FF0000000000000), "finite"),
        ):
            lines = self.files["grid.csv"].splitlines()
            parts = lines[1].split(",")
            parts[STUDY["GRID"].index(field)] = value
            lines[1] = ",".join(parts)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, why):
                STUDY["tables"]({**self.files, "grid.csv": "\n".join(lines)})

    def test_clocks_without_digest_checks(self):
        path = "process1.csv"
        for column, value, why in (
            (1, "1", "case order"),
            (4, "0", "fingerprint"),
            (5, "0", "score bits"),
            (6, "4", "batch schedule"),
            (7, "1", "batch schedule"),
            (8, "APQTUS", "batch schedule"),
            (12, "0", "positive durations"),
            (14, "1500000000", "guard clock"),
        ):
            lines = self.files[path].splitlines()
            parts = lines[1].split(",")
            parts[column] = value
            lines[1] = ",".join(parts)
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, why):
                STUDY["trials"](
                    {**self.files, path: "\n".join(lines)}, self.guards, self.fixtures
                )
        with self.assertRaisesRegex(ValueError, "clock grid"):
            STUDY["trials"]({**self.files, path: ""}, self.guards, self.fixtures)
        samples = STUDY["trials"](self.files, self.guards, self.fixtures)
        samples[0, 0][0] = [(1,) * 6] * 6
        with self.assertRaisesRegex(ValueError, "derived measurements"):
            STUDY["result_rows"](self.files, self.fixtures, samples)

    def test_source_recovery_is_exclusive(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "record"
            STUDY["replay"](self.data, extract=directory)
            self.assertEqual({f.name for f in directory.iterdir()}, self.files.keys())
            for name, value in self.files.items():
                expected = value if isinstance(value, bytes) else value.encode()
                self.assertEqual((directory / name).read_bytes(), expected)
            with self.assertRaises(FileExistsError):
                STUDY["replay"](self.data, extract=directory)


if __name__ == "__main__":
    unittest.main()
