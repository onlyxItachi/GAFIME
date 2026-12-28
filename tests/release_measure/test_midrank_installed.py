"""Offline checks for the installed P/PH Core trial."""

import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "docs/evidence/v1.1-midrank-installed"
R = runpy.run_path(str(BASE / "replay.py"))
SCOPE = R["helpers"](ROOT)
BLOB = (BASE / "workers.json.xz").read_bytes()


class MidrankInstalled(unittest.TestCase):
    def setUp(self):
        self.data = R["load"](BLOB)

    def check(self):
        return R["verify"](self.data, SCOPE)

    def test_example_and_controls(self):
        report = R["summarize"](SCOPE, self.check())
        self.assertEqual(len(report), 7)
        self.assertEqual(sum(c["warm_ns"][3] for c in report.values()), 22)
        self.assertEqual(sum(c["eager_ns"][3] for c in report.values()), 12)
        self.assertEqual(report["ties12"]["warm_ns"][:2], [11922652.5, 10716624.5])
        self.assertAlmostEqual(report["ties12"]["warm_ns"][2], 1.1305, places=4)
        self.assertEqual(report["lane32"]["warm_ns"][3], 2)
        self.assertLess(report["short"]["warm_ns"][2], 1)
        self.assertLess(report["float"]["warm_by_first"]["P"], 1)

    def test_corruption(self):
        with self.assertRaisesRegex(ValueError, "archive digest"):
            R["load"](BLOB[:-1])
        entry = self.data["pairs"]["center2-h1-joint-1"]["workers"]["PH"]
        entry["timer"] += " "
        with self.assertRaisesRegex(ValueError, "worker digests"):
            self.check()

    def test_guard_and_build(self):
        self.data["pairs"]["center2-h1-joint-1"]["guard"]["finish"]["rc"] = 1
        with self.assertRaisesRegex(ValueError, "guard status"):
            self.check()
        self.data["builds"]["P"]["receipt"] = (
            "0" + self.data["builds"]["P"]["receipt"][1:]
        )
        with self.assertRaisesRegex(ValueError, "wheel identity"):
            self.check()

    def test_even_with_rehashed_projection(self):
        for path, value, message in [
            (("tree",), "0" * 40, "installed bytes"),
            (("threads", "OMP_NUM_THREADS"), "2", "runtime"),
            (("record", "warm_median_ns"), 1, "wrong median"),
            (("record", "eager_ns"), 10**12, "component clocks"),
            (("record", "replaced", 0), "0" * 64, "changed inputs"),
            (("record", "oracle", "counts", 0, 0), 0, "changed inputs"),
        ]:
            with self.subTest(path=path):
                self.data = R["load"](BLOB)
                entry = self.data["pairs"]["center2-h1-joint-1"]["workers"]["P"]
                obj = json.loads(entry["worker"])
                item = obj
                for key in path[:-1]:
                    item = item[key]
                item[path[-1]] = value
                entry["worker"] = json.dumps(obj)
                entry["public_sha256"] = R["sha"](entry["worker"])
                with self.assertRaisesRegex(ValueError, message):
                    self.check()


if __name__ == "__main__":
    unittest.main()
