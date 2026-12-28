"""Offline regression and tamper checks for the recorded joint-count study."""

from pathlib import Path
import runpy
import unittest


STUDY = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-joint-installed"
R = runpy.run_path(str(STUDY / "replay.py"))
BLOB = (STUDY / "workers.json.xz").read_bytes()


class JointInstalled(unittest.TestCase):
    def setUp(self):
        self.data = R["load"](BLOB)
        self.windows = self.data["windows"]

    def reject(self, why):
        with self.assertRaisesRegex(ValueError, why):
            R["verify"](self.data)

    def test_inventory_and_rounds(self):
        panels = R["verify"](self.data)
        for tag, wins in (("jc1", 60), ("jc2", 73), ("jidx1", 21)):
            cases = panels[tag]
            self.assertEqual(len(cases), 6 if tag == "jidx1" else 22)
            self.assertTrue(all(len(pairs) == 4 for pairs in cases.values()))
            self.assertEqual(
                sum(R["summary"](p)["warm_ns"]["lower"] for p in cases.values()), wins
            )
        joint = R["summary"](panels["jidx1"]["fixed-joint-2"])
        self.assertEqual(
            [round(n, 1) for n in joint["warm_ns"]["rounds"]], [0.3, 1.7, -9.6, 1.5]
        )
        self.assertEqual(joint["cpu_ns"]["lower"], 3)
        self.assertLess(
            R["summary"](panels["jc2"]["m511"])["compile_first_ns"]["change"], -50
        )

    def test_archive_and_build(self):
        with self.assertRaisesRegex(ValueError, "archive digest"):
            R["load"](BLOB[:-1])
        self.data["provenance"]["builds"][R["J2"]]["source_archive_sha256"] = "0" * 64
        self.reject("provenance digest")

    def test_static_witness(self):
        record = self.data["provenance"]["assembly"][2]
        loop = record["loops"][0]
        loop["instructions"] = [
            s.replace("minps", "minss") for s in loop["instructions"]
        ]
        self.reject("paired bounds")

    def test_driver(self):
        self.data["provenance"]["scripts"]["joint-inspect/study.py"] += "# changed\n"
        self.reject("provenance digest")

    def test_coverage_and_guard(self):
        window = self.windows["jc1"]
        pair = window["pairs"][0]
        pair["guard"]["finish"]["rc"] = 1
        self.reject("guard or arms")
        pair["guard"]["finish"]["rc"] = 0
        pair["arms"].reverse()
        self.reject("worker identity")
        window["pairs"].pop()
        self.reject("schedule")

    def test_log_and_timer(self):
        entry = self.windows["jc1"]["pairs"][0]["arms"][0]
        entry["original_sha256"] = "0" * 64
        self.reject("log binding")
        entry["timer"] += " "
        self.reject("worker digest")

    def test_rehashed_primary(self):
        pairs = self.windows["jc1"]["pairs"]
        entry = next(
            p["arms"][1]
            for p in pairs
            if p["guard"]["start"]["name"] == "joint-jc1-multi-1"
        )
        w = entry["worker"]
        r = w["result"]
        for obj, key, value, why in [
            (w, "tree", "0" * 40, "primary"),
            (w["identity"], "wheel", "0" * 64, "worker identity"),
            (w, "first", 0, "process order"),
            (r, "warm_median_ns", 1, "clock series"),
            (r, "first_ns", 10**14, "clock bounds"),
            (r, "peak_kib", 10**9, "clock bounds"),
            (r["replaced"], 0, "0" * 64, "semantic mismatch"),
            (r["inputs"], 1, "0" * 64, "input change"),
            (r["oracle"]["counts"][0], 0, 8, "maxT"),
            (r["oracle"], "maxima", "0" * 64, "semantic mismatch"),
        ]:
            with self.subTest(key=key):
                old, obj[key] = obj[key], value
                entry["public_sha256"] = R["pin"](w)
                self.reject(why)
                obj[key] = old

    def test_secondary_clocks(self):
        entry = self.windows["jidx1"]["pairs"][0]["arms"][1]
        entry["worker"]["result"]["cpu_ns"].pop()
        entry["public_sha256"] = R["pin"](entry["worker"])
        self.reject("clock series")


if __name__ == "__main__":
    unittest.main()
