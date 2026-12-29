"""Offline replay of planner timings and independent descriptor streams."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-planner-delivery"
R = runpy.run_path(str(ROOT / "replay.py"))


class PlannerDelivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("subprocess.check_output", side_effect=AssertionError):
            cls.packet = R["load"]()
            cls.runs = R["replay"](cls.packet)
            cls.raw = cls.packet["raw"]

    def test_complete_rounds_and_matching_ordinary_images(self):
        self.assertEqual(list(self.runs), ["ABC", "BCD", "ACD", "ADE", "EFG", "AFG"])
        images = {}
        for name, run in self.runs.items():
            expected = {"ACD": 66, "AFG": 78, "EFG": 62}.get(name, 52)
            self.assertEqual(
                self.raw[name]["host"],
                ["AMD Ryzen AI 9 HX 370 w/ Radeon 890M", "7.0.0-56-generic", "3.14.3"],
            )
            self.assertIn("LLVM version: 23.1.5", self.raw[name]["compiler"])
            self.assertEqual(len(run["times"]), expected)
            stage = name in R["STAGED"]
            self.assertEqual(len(run["usage"]), 0 if stage else expected)
            self.assertTrue(
                all(
                    len(values) == 6
                    for series in run["times"].values()
                    for values in series.values()
                )
            )
            for label, source in self.raw[name]["sources"].items():
                plan = source["artifacts"]["plan"]
                self.assertEqual(images.setdefault((stage, label), plan), plan)
        self.assertEqual({k for stage, k in images if not stage}, set("ABCDEFG"))
        self.assertEqual({k for stage, k in images if stage}, set("ACDFG"))
        self.assertEqual(sum(len(r["workers"]) for r in self.raw.values()), 6516)

    def test_new_shapes_preserve_existing_cases(self):
        for early, late in [
            ("ABC", "BCD"),
            ("BCD", "ADE"),
            ("ADE", "EFG"),
            ("ACD", "AFG"),
        ]:
            for key, old in self.raw[early]["cases"].items():
                new = self.raw[late]["cases"][key]
                for field in ("raw_input", "shape", "calls"):
                    self.assertEqual(old[field], new[field])
                for arm in set(early).intersection(late):
                    if early in R["STAGED"]:
                        self.assertEqual(old["oracle"], new["oracle"])
                    else:
                        self.assertEqual(old["oracle"][arm], new["oracle"][arm])
        record = deepcopy(self.raw["EFG"])
        record["sources"]["G"]["image"]["text"] += 1
        with self.assertRaisesRegex(ValueError, "image size"):
            R["instruments"]("EFG", record, self.packet["tools"])

    def test_documented_sizes_and_negative_results(self):
        doc = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        for run in ("EFG", "AFG"):
            for arm, row in self.raw[run]["sources"].items():
                image = row["image"]
                self.assertIn(
                    f"| `{run}` | {arm} | {image['bytes']} | {image['text']} |", doc
                )
        stats = []
        for run in ("BCD", "ACD"):
            values = [
                list(R["comparisons"](series))
                for series in self.runs[run]["times"].values()
            ]
            stats.append(
                tuple(sum(measures[i][1] > 1 for measures in values) for i in (1, 2))
            )
        self.assertEqual(stats, [(41, 28), (53, 43)])
        for phase in ("combined", "higher", "synthetic"):
            series = self.runs["ACD"]["times"]["triples", phase]
            self.assertEqual(list(R["comparisons"](series))[1][2], 0)

    def test_full_scope_and_shared_vector_allocation_model(self):
        workers = [w for r in self.raw.values() for w in r["workers"]]
        self.assertEqual(sum(len(w["block_ns"]) for w in workers), 58644)
        self.assertEqual(sum(w["involuntary"] for w in workers), 9577)
        self.assertEqual(max(w["hwm_kib"] for w in workers), 14512)
        changed = 0
        for (case, phase), data in self.runs["EFG"]["usage"].items():
            h = self.raw["EFG"]["cases"][case]["oracle"]["E"]["header"].split()
            delta = 0
            if h[0] == "OK" and (
                phase == "cold_materialize"
                or (phase in ("build", "combined") and h[4] == "0")
            ):
                changed += 1
                # Host-specific gross request difference. Inline reference
                # counts cancel, 24 bytes of vector metadata replace a
                # second copy of the words padded up to eight bytes.
                delta = 24 - 8 * ((4 * int(h[2]) + 7) // 8)
            calls, total = data["E"]
            self.assertEqual(data["F"], (calls, total + delta))
            self.assertEqual(data["F"], data["G"])
        self.assertEqual(changed, 26)
        combined = [
            series
            for (_, phase), series in self.runs["AFG"]["times"].items()
            if phase == "combined"
        ]
        self.assertEqual(len(combined), 13)
        for series in combined:
            self.assertGreater(list(R["comparisons"](series))[1][1], 1.0)

    def test_generated_storage_and_extreme_prefix_gate(self):
        cases = self.raw["ADE"]["cases"]
        for key, end in [
            ("lazy_pair_no_unary", "2 1 1025"),
            ("eager_pair_no_unary", "2 0 0"),
            ("lazy_pair_explicit", "2 1 2050"),
            ("lazy_pair_equal", "2 1 1025"),
            ("lazy_unary", "1 1 0"),
            ("unranked_large", "2 0 0"),
        ]:
            self.assertTrue(cases[key]["oracle"]["E"]["header"].endswith(" " + end))
        self.assertEqual(
            [
                (run, a)
                for run, r in self.raw.items()
                for a, s in r["sources"].items()
                if "prefixes" in s
            ],
            [("ABC", "C")],
        )
        self.assertEqual(
            self.raw["ABC"]["sources"]["C"]["prefixes"][-1], list(range(21, 28))
        )

    def test_reject_corrupt_sources_and_measurements(self):
        run = "ABC"
        for keys, bad, why in [
            (("sources", "A", "commit"), "0" * 40, "commit identity"),
            (("sources", "C", "prefixes", 1, 0), 99, "extreme prefix"),
            (("cases", "wide", "oracle", "C", "header"), "ok", "descriptor stream"),
            (
                ("cases", "wide", "allocation", "build", "C", 0),
                991,
                "allocation balance",
            ),
            (("workers", 1, "index"), 3, "worker order"),
            (("workers", 1, "block_ns", 3), 0, "timing blocks"),
            (("workers", 1, "start_ns"), 0, "worker bounds"),
            (("workers", 1, "block_ns", 3), 1, "receipt integrity"),
        ]:
            with self.subTest(keys=keys, bad=bad):
                record = deepcopy(self.raw[run])
                obj = record
                for field in keys[:-1]:
                    obj = obj[field]
                obj[keys[-1]] = bad
                broken = {**self.packet, "raw": {**self.raw, run: record}}
                with self.assertRaisesRegex(ValueError, why):
                    R["replay"](broken)
        staged = deepcopy(self.raw["ACD"])
        staged["cases"]["tiny"]["oracle"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "split oracle"):
            R["controls"]("ACD", staged)

    def test_documented_results(self):
        seen = set()
        for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
            fields = line.split(" | ")
            if fields[0][2:] not in self.runs:
                continue
            name, cell = fields[0][2:], tuple(fields[1:3])
            data = self.runs[name]
            if fields[3].startswith("alloc"):
                values = [f"{n}/{b}" for n, b in data["usage"][cell].values()]
                expected = [name, *cell, "alloc", *values]
                kind = "alloc"
            else:
                expected = R["fields"](name, cell, data["times"][cell])
                kind = "time"
            self.assertEqual(line, "| " + " | ".join(expected) + " |")
            seen.add((name, *cell, kind))
        self.assertEqual({name for name, *_ in seen}, set(self.runs))
        for key in [
            ("ABC", "pairs_explicit", "build", "time"),
            ("BCD", "pairs_explicit", "build", "time"),
            ("ACD", "pairs1024", "synthetic", "time"),
            ("ADE", "wide", "build", "alloc"),
            ("ADE", "all_6", "build", "time"),
            ("AFG", "triples", "combined", "time"),
            ("EFG", "quintets", "build", "time"),
        ]:
            self.assertIn(key, seen)

    def test_extract_is_fresh_and_offline(self):
        with TemporaryDirectory() as d:
            root = Path(d) / "new"
            with patch("subprocess.run", side_effect=AssertionError):
                R["extract"](self.packet, root)
                with self.assertRaises(FileExistsError):
                    R["extract"](self.packet, root)
            for name, record in self.raw.items():
                path = (root if name == "ABC" else root / "followup") / name
                for file in ("plan.rs", "driver.py"):
                    self.assertEqual(
                        sha256((path / file).read_bytes()).hexdigest(),
                        record["tools"][file],
                    )
                self.assertEqual(
                    sha256((path / "recorded.json").read_bytes()).hexdigest(),
                    R["PINS"][name],
                )
                self.assertFalse((path / "fresh.json").exists())


if __name__ == "__main__":
    unittest.main()
