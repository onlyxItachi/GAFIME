"""Offline integrity and arithmetic checks for the installed adaptive MI panels."""

from pathlib import Path
import runpy
from statistics import median
import unittest


STUDY = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-mi-terms-installed"
R = runpy.run_path(str(STUDY / "replay.py"))
BLOB = (STUDY / "records.json.xz").read_bytes()


class InstalledTerms(unittest.TestCase):
    def setUp(self):
        self.data = R["load"](BLOB)
        self.windows = self.data["windows"]

    def reject(self, why):
        with self.assertRaisesRegex(ValueError, why):
            R["verify"](self.data)

    def test_scope_and_results(self):
        panels = R["verify"](self.data)
        for label, count, rounds, wins in (
            ("initial", 26, 4, [71, 57, 55, 65, 65]),
            ("followup", 6, 8, [31, 29, 29, 32, 32]),
        ):
            cases = panels[label]
            self.assertEqual(len(cases), count)
            self.assertTrue(all(len(v) == rounds for v in cases.values()))
            records = [R["summary"](v) for v in cases.values()]
            metrics = ("warm", "first", "compile_first", "next", "eager")
            self.assertEqual(
                [sum(t["wall"][m]["wins"] for t in records) for m in metrics], wins
            )
        rows = [r["worker"] for w in self.windows for r in w["records"]]
        self.assertEqual(len(rows), 400)
        self.assertEqual(sum(len(r["clocks"]["warm"]) for r in rows), 2576)
        self.assertEqual(sum(len(c) for r in rows for c in r["clocks"].values()), 4576)

    def test_orders_and_noise(self):
        panels = R["verify"](self.data)
        initial = R["summary"](panels["initial"]["rounded"])
        self.assertEqual(initial["eligible"], [[0, 0], [0, 0]])
        w = initial["wall"]["warm"]
        self.assertAlmostEqual(w["saved_pct"], -28.887, places=3)
        self.assertLess(w["starts_pct"]["J3"], -78)
        w = R["summary"](panels["followup"]["rounded"])["wall"]["warm"]
        self.assertAlmostEqual(w["saved_pct"], -0.382, places=3)
        self.assertLess(w["rounds"][1], -55)
        self.assertGreater(abs(w["J3twins"][1]), 50)
        mixed = R["summary"](panels["followup"]["mixed"])
        for k in ("J2", "J3", "J2t", "J3t"):
            self.assertEqual(
                sorted(order.index(k) for order in mixed["orders"]),
                [0, 0, 1, 1, 2, 2, 3, 3],
            )
        w = mixed["wall"]["warm"]
        self.assertEqual(w["wins"], 8)
        self.assertEqual(sum(d > 0 for d in w["reverse"]), 7)
        self.assertAlmostEqual(median(w["primary"]), 10.02, places=2)
        self.assertAlmostEqual(median(map(abs, w["J3twins"])), 0.85, places=2)

    def test_controls_and_decisions(self):
        cases = R["verify"](self.data)["initial"]
        for key, coverage in (
            ("n2047", [0, 0]),
            ("n2048", [6, 6]),
            ("holes16", [1, 1]),
            ("thirdy", [0, 6]),
            ("thirdx", [0, 0]),
            ("rect", [6, 6]),
        ):
            self.assertEqual(R["summary"](cases[key])["eligible"], [coverage] * 2)
        joint = cases["joint"][2]["J3"]["result"]
        self.assertTrue(joint["changed"]["decision"])
        self.assertEqual(joint["oracles"][1]["checked"], 12)
        self.assertEqual(cases["fixed"][0]["J2"]["result"]["witnesses"], [[], []])

    def test_pins_and_guard(self):
        with self.assertRaisesRegex(ValueError, "archive digest"):
            R["load"](BLOB[:-1])
        self.windows[0]["guard"]["rc"] = 1
        self.reject("guard digest")
        self.data["provenance"]["builds"]["J3"]["wheel"] = "0" * 64
        self.reject("provenance digest")

    def test_receipts_order_and_content(self):
        rows = self.windows[0]["records"]
        rows[0]["original"] = "0" * 64
        self.reject("guard receipts")
        rows[0]["worker"]["started"] += 5
        self.reject("worker digest")
        rows.reverse()
        self.reject("schedule")
        rows.pop()
        self.reject("worker count")

    def test_rehashed_worker(self):
        entry = self.windows[0]["records"][1]
        row = entry["worker"]
        result = row["result"]
        rec = result["witnesses"][0][0]
        for obj, key, value, why in [
            (row["identity"], "cpu", [2], "worker identity"),
            (row["identity"], "extension", "0" * 64, "worker identity"),
            (row, "started", 1, "process order"),
            (row["clocks"], "warm", [], "sample count"),
            (row["clocks"]["warm"][0], 0, 10**13, "clock bounds"),
            (result["changed"], "report", "0" * 64, "replicate disagreement"),
            (result["initial"]["words"][0], 0, "0" * 16, "score bytes"),
            (rec, "eligible", True, "adaptive gate"),
            (rec, "n", 2048, "paired rows"),
            (rec, "absolute_delta", -1, "MI diagnostic"),
        ]:
            with self.subTest(key=key):
                old, obj[key] = obj[key], value
                entry["public"] = R["pin"](row)
                self.reject(why)
                obj[key] = old

    def test_rehashed_maxima(self):
        entry = self.windows[1]["records"][0]
        row = entry["worker"]
        row["result"]["oracles"][0]["counts"][0][0] = 8
        entry["public"] = R["pin"](row)
        self.reject("maxT counts")
        row["result"]["oracles"][0]["counts"][0][0] = 7
        entry["public"] = R["pin"](row)
        self.reject("inclusive maxT")


if __name__ == "__main__":
    unittest.main()
