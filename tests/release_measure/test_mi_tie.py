"""Portable checks for the measured MI decisions and independent integer tie proof."""

from fractions import Fraction
from pathlib import Path
import runpy
import unittest


STUDY = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-mi-tie"
R = runpy.run_path(str(STUDY / "replay.py"))
BLOB = (STUDY / "workers.json.xz").read_bytes()


class MiTie(unittest.TestCase):
    def setUp(self):
        self.packet = R["load"](BLOB)
        self.workers = self.packet["workers"]

    def case(self, label="core", shift=8, route=0):
        return self.workers[label]["stdout"]["profiles"][route]["cases"][str(shift)]

    def reject(self, reason, arm=None):
        # Rebind mutated worker bytes so semantic tests reach the specific check.
        if arm:
            entry = self.workers[arm]
            entry["sha256"] = R["sha"](R["canonical"](entry["stdout"]) + b"\n")
        with self.assertRaisesRegex(ValueError, reason):
            R["verify"](self.packet)

    def test_recorded_scope_and_misses(self):
        result = R["verify"](self.packet)
        self.assertEqual(result["cases"], 120)
        self.assertEqual(result["public_reports"], 240)
        self.assertEqual(result["explicit_draw_reports"], 2400)
        self.assertEqual(result["compiled_observations"], 120)
        self.assertEqual(result["restorations"], 120)
        self.assertEqual(
            result["missed_ties"], dict(core=8, E=8, J2=8, J3=8, cuda=0, rocm=0)
        )
        for label, routes in result["delta_ulp"].items():
            for route, gaps in routes.items():
                expected = [0, 0, -1, -1] if route.startswith("fp32") else [0, -1, 0, 1]
                self.assertEqual(
                    gaps, [0] * 4 if label in ("cuda", "rocm") else expected
                )

    def test_analytic_tie_and_collisions(self):
        for bank in ("cuda", "rust"):
            for shift in (0, 4, 8, 9):
                _, pairs, hits = R["proof"](bank, shift)
                a, b = pairs[0][0], pairs[1][1]
                self.assertEqual(a[:5], (66, 1, 1, 3, 58))
                self.assertEqual(a.count(65), 15)
                self.assertEqual(a.count(1), 32)
                self.assertEqual(sorted(a), sorted(b))
                self.assertEqual(hits, [(0, 1, True)])
                self.assertEqual(R["strength"](a), R["strength"](b))
                self.assertEqual(len(pairs), 21)
                self.assertEqual(R["marginals"](b)[0].index(129), (-shift) % 16)
        self.assertNotEqual(R["schedule"]("cuda")[0], R["schedule"]("rust")[0])

    def test_exchanging_schedules_removes_the_exact_hit(self):
        for bank, other in (("cuda", "rust"), ("rust", "cuda")):
            for shift in (0, 4, 8, 9):
                flattened, pairs, _ = R["proof"](bank, shift)
                cutoff = R["strength"](pairs[0][0])
                for order in R["schedule"](other):
                    y = [R["Y"][i] for i in order]
                    for idx in (0, 1):
                        t = R["table"](flattened[idx::2], y)
                        self.assertLess(R["strength"](t), cutoff)

    def test_one_and_twenty_draw_decisions(self):
        for label, shift, route, missed in (
            ("core", 4, 0, False),
            ("core", 4, 2, True),
            ("J3", 9, 0, True),
            ("J3", 9, 2, False),
            ("cuda", 9, 0, False),
            ("rocm", 9, 0, False),
        ):
            case = self.case(label, shift, route)
            self.assertEqual(case["summary"]["mathematical_hits"], [0])
            self.assertEqual(case["summary"]["hit_draws"], [[], [] if missed else [0]])
            self.assertTrue(case["summary"]["public_replay_agree"])
            first, full = case["public"]["1"], case["public"]["20"]
            self.assertFalse(first["signal"])
            self.assertEqual(first["hits"], full["hits"])
            self.assertEqual(full["hits"], 0 if missed else 1)
            self.assertIs(full["signal"], missed)

    def test_rational_log_bounds_and_wrong_value(self):
        lo, hi = R["log_bounds"](Fraction(2))
        self.assertLess(Fraction(69314718, 10**8), lo)
        self.assertLess(hi, Fraction(69314719, 10**8))
        self.assertLess(hi - lo, Fraction(1, 10**24))
        self.packet["host_log_words"]["32"][float(16).hex()] = float(2).hex()
        self.reject("outside one ULP")

    def test_dropped_worker_and_archive(self):
        with self.assertRaisesRegex(ValueError, "archive digest"):
            R["load"](BLOB[:-1])
        del self.workers["J2"]
        self.reject("worker matrix")

    def test_wrong_artifact(self):
        self.packet["provenance"]["main"]["selected"][0]["artifact_id"] += 1
        self.reject("provenance digest")

    def test_payload_and_shuffle(self):
        worker = self.workers["cuda"]["stdout"]
        worker["payload"], old = None, worker["payload"]
        self.reject("worker identity", "cuda")
        worker["payload"] = old
        worker["orders_sha256"] = self.workers["rocm"]["stdout"]["orders_sha256"]
        self.reject("fixture or shuffle", "cuda")

    def test_mutations_below_the_worker_digest(self):
        case = self.case()
        for obj, field, wrong, why in [
            (case, "x_sha256", "0" * 64, "X identity"),
            (case, "restored", case["replay"][1], "restoration"),
            (case, "replay", case["replay"][:-1], "draw coverage"),
            (case["public"]["1"], "hits", 1, "public maxT"),
            (case["public"]["20"], "p", (1 / 21).hex(), "public maxT"),
            (case["public"]["20"], "signal", False, "public maxT"),
            (case["summary"], "missed_count", 0, "case summary"),
            (case["summary"], "host_words_sha256", "0" * 64, "case summary"),
            (case["replay"][1], 0, (0.0).hex(), "host score control"),
        ]:
            with self.subTest(field=field):
                old, obj[field] = obj[field], wrong
                self.reject(why, "core")
                obj[field] = old

    def test_selected_only_maximum_loses_the_hidden_tie(self):
        case = self.case(shift=0)
        case["public"]["20"].update(hits=0, p=R["f32"](1 / 21).hex(), signal=True)
        self.reject("public maxT", "core")

    def test_unmeasured_extra_fields_do_not_survive_log_binding(self):
        self.workers["core"]["stdout"]["invented"] = True
        self.reject("guard binding", "core")


if __name__ == "__main__":
    unittest.main()
