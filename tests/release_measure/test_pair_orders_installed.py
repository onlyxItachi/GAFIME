"""CPU pair-order evidence can be checked without installing either wheel."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import runpy
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKET = ROOT / "docs/evidence/v1.1-pair-orders-installed"
REPLAY = runpy.run_path(str(PACKET / "replay.py"))


class Replay(unittest.TestCase):
    root = ROOT

    @classmethod
    def setUpClass(cls):
        cls.raw = (PACKET / "workers.json.xz").read_bytes()
        cls.data = REPLAY["load"](cls.raw)
        cls.report = REPLAY["verify"](cls.data, cls.root)
        cls.prefix = REPLAY["load"](
            (PACKET / "prefix.json.xz").read_bytes(), REPLAY["PREFIX"]
        )
        cls.follow = REPLAY["verify"](cls.prefix, cls.root, REPLAY["PREFIX"])

    def test_complete_packet_and_hidden_pair(self):
        self.assertEqual(len(self.report["processes"]), 12)
        self.assertEqual(len(self.report["cases"]), 69)
        self.assertEqual(self.report["workers"], 104)
        self.assertEqual(self.report["records"], 360)
        self.assertEqual(self.report["null_draws"], 9624)
        self.assertEqual(self.report["maxT_cells"], 11520)
        self.assertEqual(self.report["bootstrap_values"], 24192)
        oracle = self.report["integer_control"]
        self.assertEqual(oracle["seed"], 381)
        self.assertEqual(oracle["zero_based_hits"], [[32, "AB", 8]])
        self.assertLess(oracle["p32"], 0.05)
        self.assertGreater(oracle["p33"], 0.05)

    def test_target_eligibility_and_pair_model_are_separate(self):
        cases = self.report["cases"]
        for name, offset, slots in (("fit", -158, 30), ("spill", 391, 0)):
            item = cases[name + "/mixed/signal-default/default"]
            self.assertIs(item["eligible"], True)
            self.assertEqual(item["proposed_bytes"], 2**24 + offset)
            self.assertEqual(item["modeled_pair_slots"], slots)
            self.assertNotIn("resident_ns", item["clocks"])
        for name in (
            "fixed/mixed/signal-fixed/default",
            "cold/mixed/signal-default/default",
            "cover/mixed/screen/fixed-mi",
            "edge/fp32/missing/rank",
        ):
            self.assertEqual(cases[name]["modeled_pair_slots"], 0)
        self.assertNotIn(
            "peak_kib", cases["typed/fp64/signal-default/default"]["clocks"]
        )
        self.assertIn("peak_kib", self.report["processes"]["typed"])

    def test_pairing_and_adverse_results(self):
        items = self.report["cases"]
        rows = self.data["groups"]["dense"]["workers"]

        def warm(rnd, arm):
            return median(rows[f"{rnd}{arm}"]["records"][0]["ns"])

        ratios = [warm(i, "A") / warm(i, "B") for i in range(6)]
        dense = items["dense/mixed/signal-default/default"]
        self.assertEqual(dense["warm_ratios"], ratios)
        self.assertEqual(dense["clocks"]["warm_ns"]["paired"], median(ratios))
        self.assertEqual(dense["clocks"]["peak_kib"]["delta"], 4768)
        fit = items["fit/mixed/signal-default/default"]["clocks"]
        self.assertEqual(fit["compile_ns"]["wins"], 0)
        self.assertEqual(fit["compile_plus_first_ns"]["wins"], 4)
        spill = items["spill/mixed/signal-default/default"]["clocks"]
        self.assertEqual(spill["warm_ns"]["wins"], 1)

    def test_rejects_damaged_archive_or_incomplete_schedule(self):
        with self.assertRaisesRegex(ValueError, "archive digest"):
            REPLAY["load"](self.raw[:-1])
        data = deepcopy(self.data)
        del data["groups"]["fit"]["workers"]["1A"]
        with self.assertRaisesRegex(ValueError, "worker coverage"):
            REPLAY["verify"](data, self.root)
        del data["groups"]["fit"]
        with self.assertRaisesRegex(ValueError, "group coverage"):
            REPLAY["verify"](data, self.root)

    def test_bad_guard_and_worker_order(self):
        data = deepcopy(self.data)
        block = data["groups"]["edge"]
        worker = block["workers"]["1A"]
        worker["records"].reverse()
        worker["public_sha256"] = REPLAY["digest"](worker["records"])
        with self.assertRaisesRegex(ValueError, "worker case order"):
            REPLAY["verify"](data, self.root)
        block["budget"] = block["budget"].replace('"rc": 0', '"rc": 1')
        with self.assertRaisesRegex(ValueError, "guard records"):
            REPLAY["verify"](data, self.root)

    def test_semantic_checks_even_after_new_worker_digest(self):
        for arm, path, value, why in (
            ("A", ["extension"], "e" * 64, "worker identity"),
            ("A", ["ns", 1], -1, "invalid samples"),
            ("A", ["pre_oracle_kib"], 2**30, "high water mark"),
            ("A", ["oracle", "counts", 2, 0], 26, "maxT evidence"),
            ("A", ["signal", "p_values", 0], 0.0, "recorded signal decision"),
            ("B", ["oracle", "counts", 2, 0], 1, "unmatched outputs"),
            ("B", ["oracle", "bootstrap", "samples"], "e" * 64, "unmatched outputs"),
            ("B", ["replaced", 2], "e" * 64, "unmatched outputs"),
        ):
            with self.subTest(path=path, arm=arm):
                data = deepcopy(self.data)
                worker = data["groups"]["dense"]["workers"]["0" + arm]
                obj = worker["records"][0]
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                worker["public_sha256"] = REPLAY["digest"](worker["records"])
                with self.assertRaisesRegex(ValueError, why):
                    REPLAY["verify"](data, self.root)

    def test_reproduction_schedule_is_print_only(self):
        output = StringIO()
        with redirect_stdout(output):
            REPLAY["commands"](
                REPLAY["schedule"](self.data),
                self.report["builds"],
                self.data["provenance"]["helpers"],
            )
        script = output.getvalue()
        for build in self.report["builds"].values():
            self.assertIn(build["wheel"], script)
            self.assertEqual(script.count(build["source"]), 52)
        self.assertEqual(script.count("--reverse"), 52)
        self.assertIn('--reverse) > "$out/edge-1B.jsonl"', script)
        self.assertIn('--repeats 3) > "$out/spill-0A.jsonl"', script)

    def test_prefix_coverage_and_common_build(self):
        self.assertEqual(self.follow["workers"], 56)
        self.assertEqual(self.follow["records"], 56)
        self.assertEqual(self.follow["null_draws"], 1400)
        self.assertEqual(self.follow["maxT_cells"], 4416)
        self.assertEqual(self.follow["bootstrap_values"], 13248)
        self.assertEqual(self.report["builds"]["B"], self.follow["builds"]["A"])
        for group in ("fit", "spill"):
            key = group + "/mixed/signal-default/default"
            before, after = self.report["cases"][key], self.follow["cases"][key]
            self.assertEqual(before["record_sha256"], after["record_sha256"])
            self.assertEqual(before["modeled_pair_slots"], after["control_pair_slots"])
        self.assertEqual(
            self.follow["cases"]["fit/mixed/signal-default/default"]["clocks"][
                "warm_ns"
            ]["wins"],
            1,
        )
        self.assertEqual(self.follow["processes"]["spill"]["peak_kib"]["delta"], 8022)

    def test_maximal_prefix_and_separate_probe(self):
        self.assertEqual(len(self.follow["cases"]), 7)
        expected = {30554: 30, 30555: 29, 38341: 17, 49157: 6, 57256: 1, 60013: 0}
        for item in self.follow["cases"].values():
            n = item["case"][3]
            slots = expected[n]
            self.assertTrue(item["eligible"])
            self.assertEqual(item["modeled_pair_slots"], slots)
            self.assertEqual(item["control_pair_slots"], 30 if slots == 30 else 0)
            charges = [32 + 80 * (6 + k) + (31 + k) * 9 * n for k in range(31)]
            self.assertEqual(
                item["prefix_bytes"], max(v for v in charges if v <= 2**24)
            )
            self.assertEqual(item["slack_bytes"], 2**24 - charges[slots])
        rows = self.follow["probe"]["B"]["rows"]
        self.assertEqual(len(rows), 7)
        self.assertIn("pairs=29 cells=35 charge=16502532", rows[2])

    def test_prefix_rejects_missing_second_phase_and_wrong_probe(self):
        study = REPLAY["PREFIX"]
        data = deepcopy(self.prefix)
        data["groups"]["knee"]["phases"].pop()
        with self.assertRaisesRegex(ValueError, "phase coverage"):
            REPLAY["verify"](data, self.root, study)
        data = deepcopy(self.prefix)
        probe = data["probe"]["runs"]["B"]
        probe["log"] = probe["log"].replace("pairs=29 cells=35", "pairs=30 cells=36")
        with self.assertRaisesRegex(ValueError, "layout probe capacity"):
            REPLAY["verify"](data, self.root, study)
        data["probe"]["snippet"] += " "
        with self.assertRaisesRegex(ValueError, "layout probe source"):
            REPLAY["verify"](data, self.root, study)

    def test_prefix_reproduction_uses_its_own_sources(self):
        output = StringIO()
        with redirect_stdout(output):
            REPLAY["commands"](
                REPLAY["schedule"](self.prefix, REPLAY["PREFIX"]),
                self.follow["builds"],
                self.prefix["provenance"]["helpers"],
            )
        script = output.getvalue()
        self.assertNotIn(self.report["builds"]["A"]["source"], script)
        self.assertEqual(script.count("--reverse"), 28)
        for build in self.follow["builds"].values():
            self.assertEqual(script.count(build["source"]), 28)
            self.assertIn(build["wheel"], script)


if __name__ == "__main__":
    unittest.main()
