"""Offline checks for the installed sparse unary order comparison."""

import json
from pathlib import Path
import runpy
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "docs/evidence/v1.1-indexed-installed"
R = runpy.run_path(str(STUDY / "replay.py"))
SCOPE = R["helpers"](ROOT)
BLOB = (STUDY / "workers.json.xz").read_bytes()


class IndexedInstalled(unittest.TestCase):
    def setUp(self):
        self.packet = R["load"](BLOB)

    def replay(self):
        return R["verify"](self.packet, SCOPE)

    def entry(self, key, rd, arm):
        tag = "indexed-gap" if "-" in key else "indexed-i2"
        job = f"spill-{tag}-{key}-{rd}"
        return self.packet["pairs"][job]["workers"][arm]

    @staticmethod
    def change(entry, path, value):
        obj = json.loads(entry["worker"])
        target = obj
        for token in path[:-1]:
            target = target[token]
        target[path[-1]] = value
        entry["worker"] = json.dumps(obj)
        entry["public_sha256"] = R["sha"](entry["worker"])

    def test_recompute_paired_medians(self):
        report = self.replay()
        self.assertEqual(report["workers"], 64)
        self.assertEqual(set(report["cases"]), set(R["ROWS"]))
        self.assertEqual(report["source_archives"], R["TARS"])
        for key, case in report["cases"].items():
            by_arm = {}
            for arm in "EI":
                rows = [
                    json.loads(self.entry(key, rd, arm)["worker"])["record"]
                    for rd in range(1, 5)
                ]
                by_arm[arm] = [median(r["ns"]) for r in rows]
                self.assertEqual(
                    case["eager_ns"]["EI".index(arm)],
                    median(r["eager_ns"] for r in rows),
                )
            e, i = by_arm["E"], by_arm["I"]
            ratios = [a / b for a, b in zip(e, i, strict=True)]
            self.assertEqual(
                case["warm_ns"],
                [median(e), median(i), median(ratios), sum(x > 1 for x in ratios)],
            )
            self.assertEqual(case["warm_pairs"], ratios)
            self.assertEqual(
                case["warm_by_first"],
                {"E": median(ratios[1:3]), "I": median(ratios[::3])},
            )

    def test_indexed_capacity_and_controls(self):
        cases = self.replay()["cases"]
        for key, ids in (("prefix", [0, 1, 2, 3]), ("tail", [7, 8, 9, 11])):
            model = cases[key]["predicted"]
            e, i = model["E"], model["I"]
            self.assertEqual(
                (e["active_compact"], e["source"], e["leases"], e["charged_bytes"]),
                (4, False, 2, 16384984),
            )
            self.assertEqual(
                (
                    i["slot_ids"],
                    i["index_bytes"],
                    i["active_typed"],
                    i["source"],
                    i["leases"],
                    i["charged_bytes"],
                ),
                (ids, 40, 4, True, 3, 16384464),
            )
        for key in ("dense", "small"):
            model = cases[key]["predicted"]
            self.assertEqual(model["E"], model["I"])
            self.assertEqual(model["I"]["collected_ids"], 0)
        self.assertEqual(cases["small"]["predicted"]["I"]["charged_bytes"], 312360)
        self.assertEqual(cases["dense"]["verified"]["counters"], [300, 12, 12])

    def test_gap_coverage(self):
        cases = self.replay()["cases"]
        for kind, rows in (("low", 336000), ("wide", 336001)):
            for order in ("prefix", "tail"):
                case = cases[f"{kind}-{order}"]
                e, i = (case["predicted"][arm] for arm in "EI")
                self.assertEqual(e["slot_ids"], list(range(8)))
                self.assertEqual(e["active_compact"], 4 if order == "prefix" else 1)
                self.assertEqual((e["source"], e["leases"]), (False, 2))
                self.assertEqual((i["source"], i["leases"]), (True, 2))
                self.assertEqual((i["active_typed"], i["active_compact"]), (2, 2))
                self.assertEqual(i["charged_bytes"], rows * 48 + 464)
                self.assertGreater(case["peak_delta_kib"], 0)
        self.assertEqual(cases["low-prefix"]["eager_ns"][3], 0)
        self.assertEqual(cases["wide-prefix"]["compile_ns"][3], 0)
        self.assertEqual(cases["tail"]["warm_ns"][3], 0)
        self.assertEqual(cases["wide-tail"]["cpu_s"][3], 4)

    def test_process_costs(self):
        stat = self.replay()["cases"]["wide-tail"]
        for arm in "EI":
            entries = [self.entry("wide-tail", rd, arm) for rd in range(1, 5)]
            costs = [json.loads(e["worker"])["record"] for e in entries]
            cpu = [sum(map(float, e["timer"].split()[1:3])) for e in entries]
            self.assertAlmostEqual(stat["cpu_s"]["EI".index(arm)], median(cpu))
            self.assertEqual(
                stat["compile_first_ns"]["EI".index(arm)],
                median(c["compile_ns"] + c["first_ns"] for c in costs),
            )

    def test_gap_projection(self):
        target = self.entry("wide-tail", 1, "I")
        self.change(target, ("record", "selection", "radius"), 3)
        with self.assertRaisesRegex(ValueError, "physical selection"):
            self.replay()
        self.packet = R["load"](BLOB)
        target = self.entry("low-prefix", 2, "I")
        target["original_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "guard file binding"):
            self.replay()

    def test_build_and_bundle(self):
        with self.assertRaisesRegex(ValueError, "archive digest"):
            R["load"](BLOB[:-1])
        for arm in "EI":
            self.packet = R["load"](BLOB)
            self.packet["builds"][arm]["source_archive_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "source archive"):
                self.replay()
            self.packet = R["load"](BLOB)
            self.packet["builds"][arm]["compilation"].pop()
            with self.assertRaisesRegex(ValueError, "build digest"):
                self.replay()

    def test_launch_evidence(self):
        self.packet["plans"]["indexed-gap"] += "\n"
        with self.assertRaisesRegex(ValueError, "drivers or schedule"):
            self.replay()
        self.packet = R["load"](BLOB)
        pair = self.packet["pairs"]["spill-indexed-i2-prefix-1"]
        pair["guard"]["finish"]["rc"] = 1
        with self.assertRaisesRegex(ValueError, "guard or arms"):
            self.replay()
        pair["guard"]["finish"]["rc"] = 0
        self.entry("prefix", 1, "E")["timer"] += " "
        with self.assertRaisesRegex(ValueError, "worker digests"):
            self.replay()

    def test_rehashed_worker(self):
        for path, value, why in (
            (("tree",), "0" * 40, "installed bytes"),
            (("record", "selection", "active", 0), 1, "physical selection"),
            (("record", "counters", 0), 99, "counters"),
            (("record", "oracle", "counts", 0, 0), 26, "maxT controls"),
            (("record", "inputs", 0), "0" * 64, "changed inputs"),
            (("record", "eager_ns"), 10**14, "component clocks"),
            (("record", "warm_median_ns"), -1, "wrong median"),
            (("threads", "OMP_NUM_THREADS"), "2", "runtime"),
        ):
            with self.subTest(path=path):
                self.packet = R["load"](BLOB)
                self.change(self.entry("tail", 2, "I"), path, value)
                with self.assertRaisesRegex(ValueError, why):
                    self.replay()

    def test_cross_case_checks_survive_rehashing(self):
        for path in (("output", 0), ("replaced", 0), ("oracle", "maxima")):
            with self.subTest(path=path):
                self.packet = R["load"](BLOB)
                for rd in range(1, 5):
                    for arm in "EI":
                        self.change(
                            self.entry("tail", rd, arm), ("record", *path), "0" * 64
                        )
                with self.assertRaisesRegex(ValueError, "mirrored scores or maxT"):
                    self.replay()


if __name__ == "__main__":
    unittest.main()
