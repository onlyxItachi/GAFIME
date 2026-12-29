"""Offline mutation checks for the paired installed Core packet."""

import json
from pathlib import Path
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "docs/evidence/v1.1-compact-installed"
R = runpy.run_path(str(STUDY / "replay.py"))
SCOPE = R["helpers"](ROOT)
BLOB = (STUDY / "workers.json.xz").read_bytes()


class CompactInstalled(unittest.TestCase):
    def setUp(self):
        self.data = R["load"](BLOB)

    def verify(self):
        return R["verify"](self.data, SCOPE)

    def test_direct_source_archive(self):
        self.data["builds"]["E"]["source_archive_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "direct source archive"):
            self.verify()

    def test_full_pairs(self):
        report = self.verify()
        self.assertEqual(report["workers"], 240 if R["DIRECT"] else 144)
        panels = report["cases"]
        self.assertEqual(set(panels["PH-D"]), {"prefix", "tail"})
        for panel, cases in panels.items():
            if panel in ("PH-C", "PH-E"):
                self.assertEqual(set(cases), set(R["KEYS"]))
            for case in cases.values():
                self.assertEqual(len(case["warm_pairs"]), 4)
                self.assertEqual(
                    case["warm_ns"][3], sum(v > 1 for v in case["warm_pairs"])
                )

    def test_receipts(self):
        with self.assertRaisesRegex(ValueError, "archive digest"):
            R["load"](BLOB[:-1])
        pair = self.data["sweeps"]["PH-C"]["pairs"]["spill-phc1-seed-in-1"]
        pair["guard"]["finish"]["rc"] = 1
        with self.assertRaisesRegex(ValueError, "guard or arms"):
            self.verify()
        pair["guard"]["finish"]["rc"] = 0
        pair["workers"]["C"]["timer"] += " "
        with self.assertRaisesRegex(ValueError, "worker digests"):
            self.verify()

    def test_changed_driver(self):
        self.data["scripts"]["compact-public"]["worker.py"] += " "
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.verify()

    def test_rehashed_worker(self):
        pair = self.data["sweeps"]["PH-C"]["pairs"]["spill-phc1-seed-in-1"]
        entry = pair["workers"]["PH"]
        raw = entry["worker"]
        for path, value, err in [
            (("tree",), "0" * 40, "installed bytes"),
            (("record", "source"), R["D"], "installed bytes"),
            (("record", "eager_ns"), 10**14, "component clocks"),
            (("record", "inputs", 0), "0" * 64, "changed inputs"),
            (("record", "replaced", 0), "0" * 64, "changed inputs"),
            (("record", "oracle", "counts", 0, 0), -1, "changed inputs"),
        ]:
            with self.subTest(path=path):
                obj = json.loads(raw)
                target = obj
                for name in path[:-1]:
                    target = target[name]
                target[path[-1]] = value
                entry["worker"] = json.dumps(obj)
                entry["public_sha256"] = R["sha"](entry["worker"])
                with self.assertRaisesRegex(ValueError, err):
                    self.verify()

    def test_sparse_projection(self):
        pair = self.data["sweeps"]["PH-D"]["pairs"]["spill-spare-d3a-tail-1"]
        entry = pair["workers"]["D"]
        obj = json.loads(entry["worker"])
        obj["record"]["selection"]["active"][0] = 0
        entry["worker"] = json.dumps(obj)
        entry["public_sha256"] = R["sha"](entry["worker"])
        with self.assertRaisesRegex(ValueError, "selection"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
