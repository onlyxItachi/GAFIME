"""Portable, engine-free regression checks for the guarded FP32 MI experiment."""

from copy import deepcopy
from pathlib import Path
import runpy
from statistics import median
import unittest


ROOT = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-mi-partial-bank"
R = runpy.run_path(str(ROOT / "replay.py"))


class PartialBankStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = R["load"]()
        cls.report = R["verify"](cls.data)

    def test_scopes_and_repeated_labels(self):
        a, b = (self.report["pilots"][s] for s in ("A", "B1"))
        self.assertEqual([len(x["grid"]) for x in (a, b)], [87, 113])
        self.assertEqual(
            [sum(t["dense"] for t in b["grid"]), sum(t["uniform"] for t in b["grid"])],
            [33, 51],
        )
        labels = "labels32"
        self.assertAlmostEqual(
            a["ratios"][labels][80]["JB"]["ratio"], 0.87315, places=5
        )
        self.assertAlmostEqual(
            b["ratios"][labels][80]["JB"]["ratio"], 1.01899, places=5
        )
        self.assertEqual(b["grid"][104]["joint"], b["grid"][38]["joint"])
        self.assertNotEqual(b["grid"][104]["stamp"], b["grid"][38]["stamp"])
        for mode, expected, wins, losses in [
            ("labels32", 1.05702, 222, []),
            ("labels64", 1.03568, 220, [23, 56, 74, 102, 104, 105, 106]),
        ]:
            rows = [v["JG"] for v in b["ratios"][mode]]
            dense = [
                v
                for v, t in zip(rows, b["grid"])
                if t["pattern"] in ("wide", "tall", "fresh")
            ]
            self.assertEqual(len(dense), 10)
            self.assertAlmostEqual(
                median(v["ratio"] for v in dense), expected, places=5
            )
            self.assertEqual(sum(v["wins"] for v in dense), wins)
            self.assertEqual(
                [i for i, v in enumerate(rows) if max(v["process"]) < 1 / 1.02], losses
            )

    def test_installed_scope_and_controls(self):
        gate, *phases = self.data["installed"]["windows"]
        self.assertEqual(len(gate["events"]), 128)
        rows = [r for phase in phases for r in phase["events"]]
        self.assertEqual(len(rows), 384)
        self.assertEqual(sum(len(r["clocks"]["warm"]) for r in rows), 3392)
        self.assertEqual(sum(len(v) for r in rows for v in r["clocks"].values()), 5312)
        checks = self.report["checks"]
        self.assertEqual(len(checks), 64)
        for case, seen, null in (
            ("rank96", 14, 168),
            ("cat96", 14, 168),
            ("cat64", 20, 168),
            ("plus1", 0, 0),
            ("fp64", 0, 0),
            ("trap64", 12, 0),
            ("gap64", 0, 0),
        ):
            group = [v[0] for k, v in checks.items() if k.startswith(case + "-")]
            self.assertEqual(
                (sum(t["observed"] for t in group), sum(t["null"] for t in group)),
                (seen, null),
            )
        for seed in R["SEEDS"]:
            before, after = checks[f"tie16-{seed}"]
            self.assertEqual(
                [before[k][0] for k in ("strict", "tied", "inclusive")], [0, 1, 1]
            )
            self.assertEqual(after["inclusive"][1], 0)

    def test_decision_and_variation(self):
        clocks = self.report["clocks"]
        self.assertEqual(len(clocks), 19)
        self.assertEqual(
            [
                sum(v["wall"][name]["wins"] for v in clocks.values())
                for name in ("warm", "first", "eager")
            ],
            [66, 49, 49],
        )
        diag = self.report["diagnostics"]
        self.assertFalse(diag["dense_criterion"])
        self.assertEqual(
            diag["median_losses"], ["mixed", "fixed", "layers64", "trap64", "rounded"]
        )
        self.assertEqual(diag["adverse_both_starts"], [])
        self.assertTrue(all(not diag[k]["passed"] for k in R["DENSE"]))
        self.assertAlmostEqual(diag["cat96"]["wall"][1], 2.38087, places=5)
        self.assertAlmostEqual(
            clocks["fp64"]["wall"]["warm"]["saved"], 2.61588, places=5
        )
        rounded = clocks["rounded"]["wall"]["warm"]["quartets"]
        self.assertLess(min(rounded), -33)
        self.assertGreater(max(rounded), 22)
        # Exercise the predeclared strict threshold and the two-case rule.
        fake = deepcopy(clocks)
        for name in ("cat96", "cat64"):
            fake[name]["wall"]["warm"]["quartets"] = [2.0] * 8
        self.assertFalse(R["decision"](fake)["dense_criterion"])
        fake["cat96"]["wall"]["warm"]["quartets"] = [2.01] * 8
        self.assertFalse(R["decision"](fake)["dense_criterion"])
        fake["cat64"]["wall"]["warm"]["quartets"] = [2.01] * 8
        self.assertTrue(R["decision"](fake)["dense_criterion"])

    def test_seals_and_pilot_schedule(self):
        with self.assertRaisesRegex(ValueError, "archive digest"):
            R["load"](b"bad")
        files = R["pilot_files"](self.data, "A")
        files["process1.csv"] = files["process1.csv"].replace("PXJBAE", "XPJBAE", 1)
        with self.assertRaisesRegex(ValueError, "pilot schedule"):
            R["pilot_times"](
                "AJPXBE",
                files,
                self.report["pilots"]["A"]["grid"],
                self.data["pilots"]["A"]["guards"],
            )
        pilots = self.data["pilots"].copy()
        pilots["A"] = deepcopy(pilots["A"])
        pilots["A"]["files"]["probe.rs"] += "\n"
        with self.assertRaisesRegex(ValueError, "pilot receipt"):
            R["pilot_files"](dict(self.data, pilots=pilots), "A")

    def test_report_rejections(self):
        key, seed = "tie16", 7207
        original = self.data["installed"]["refs"][f"{key}-{seed}"]
        spec = self.data["provenance"]["cases"][key]
        for path, value, why in [
            (("result", "initial", "decision"), True, "inclusive maxT"),
            (("result", "initial", "p", 0), "0000003e", "inclusive maxT"),
            (("audit", 0, "draws", 0, "maximum"), "00000000", "family maximum"),
            (("audit", 0, "draws", 0, "target"), "0" * 64, "hidden tie"),
            (("audit", 0, "tables", 0, "eligible"), False, "shortcut model"),
            (("audit", 0, "tables", 0, "samples", 0), 6, "sample occupancy"),
            (("audit", 0, "tables", 0, "raw"), "00000000", "correction"),
        ]:
            with self.subTest(path=path):
                record = node = deepcopy(original)
                for k in path[:-1]:
                    node = node[k]
                node[path[-1]] = value
                with self.assertRaisesRegex(ValueError, why):
                    R["audit_case"](key, record, spec, seed)

    def test_capture_rejections(self):
        p, raw = self.data["provenance"], self.data["installed"]
        windows = deepcopy(raw["windows"])
        data = dict(raw, windows=windows)
        rows = windows[1]["events"]
        record = rows[0]
        for obj, field, value, why in [
            (record, "ordinal", 3_000, "worker order"),
            (record, "original", "0" * 64, "worker guard receipts"),
            (record["clocks"], "warm", [], "sample count"),
            (record["clocks"]["warm"][0], 0, 10**13, "clock duration"),
            (record["clocks"]["warm"][0], 0, 1, "worker result binding"),
            (windows[1], "events", rows[:-1], "installed window"),
        ]:
            with self.subTest(field=field):
                old, obj[field] = obj[field], value
                try:
                    with self.assertRaisesRegex(ValueError, why):
                        R["installed"](p, data)
                finally:
                    obj[field] = old


if __name__ == "__main__":
    unittest.main()
