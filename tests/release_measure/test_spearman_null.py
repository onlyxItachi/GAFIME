"""Offline tests for historical Spearman workers and the separate installed probe."""

from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
R = runpy.run_path(str(ROOT / "docs/evidence/v1.1-spearman-null/replay.py"))
DRIVER = ROOT / "tests/gpu/experiments/check_hidden_spearman.py"
P = runpy.run_path(str(DRIVER))


class Archive(unittest.TestCase):
    def setUp(self):
        self.data = R["load"]()

    def item(self, key):
        return self.data["captures"][key]["workers"]["mixed"]

    def reject(self, worker, reason="scores or decision"):
        # Recompute this nested digest so tests reach the semantic comparison.
        worker["sha256"] = sha256(R["canonical"](worker["stdout"]) + b"\n").hexdigest()
        with self.assertRaisesRegex(ValueError, reason):
            R["verify"](self.data)

    def test_all_previously_observed_disagreements_preserved(self):
        self.assertEqual(R["verify"](self.data), {0: 16, 3: 28})
        self.assertEqual(R["midpoint"](self.data), 1586)
        self.assertEqual(R["proof"]()["ulp_gap"], 30043)

    def test_dropped_record(self):
        del self.data["captures"]["rocm/null/twolv"]
        with self.assertRaisesRegex(ValueError, "worker matrix"):
            R["verify"](self.data)

    def test_payload_identity_and_predictor_are_different(self):
        rounded = self.item("cuda/signal/rounded")
        centered = self.item("cuda/signal/centered")
        self.assertEqual(rounded["stdout"]["arm"], "centered")
        rounded["stdout"]["payload"] = centered["stdout"]["payload"]
        self.reject(rounded, "identity")

    def test_hidden_selected_only_null_is_wrong(self):
        item = self.item("cuda/null/raw")
        hidden = item["stdout"]["case"]["hidden"]
        self.assertEqual(hidden["hit_draws"], {"B": [13, 14]})
        hidden.update(
            hit_draws={"B": [13]},
            replay_hits={"B": 1},
            replay_p={"B": (2 / 21).hex()},
            public_p={"B": (2 / 21).hex()},
        )
        self.reject(item)

    def test_score_mutation_with_unchanged_counts(self):
        item = self.item("rocm/null/centered")
        row = item["stdout"]["case"]["pair"]["null_replay"][0]
        a = float.fromhex(row["scores"]["A"])
        row["scores"]["A"] = math.nextafter(a, 0).hex()
        self.reject(item)

    def test_lost_failure(self):
        item = self.item("cuda/signal/block-on")
        item["exit"] = 0
        self.reject(item, "worker exit")

    def test_worker_log_corroborates_result(self):
        self.data["captures"]["cuda/null/raw"]["guard"]["reports"][1] = "success"
        with self.assertRaisesRegex(ValueError, "worker log"):
            R["verify"](self.data)

    def test_changed_header(self):
        self.data["midpoint"]["records"][3] = "0" * 64
        with self.assertRaisesRegex(ValueError, "midpoint header"):
            R["midpoint"](self.data)


class Geometry(unittest.TestCase):
    def test_midpoint_boundaries(self):
        # Each endpoint supplies an even significand on a different side.
        for a in (0.5, math.nextafter(0.5, 1.0), math.nextafter(1.0, 0.0)):
            b = math.nextafter(a, 1.0)
            mid = (Fraction(a) + Fraction(b)) / 2
            self.assertEqual(R["rounded_root"](mid**2), float(mid))
        square = Fraction(3, 7)
        x = R["rounded_root"](square)
        self.assertLess(
            ((Fraction(x) + Fraction(math.nextafter(x, 0))) / 2) ** 2, square
        )
        self.assertGreater(
            ((Fraction(x) + Fraction(math.nextafter(x, 1))) / 2) ** 2, square
        )

    def test_every_placement_by_direct_rank_comparisons(self):
        def ranks(low):
            values = [i not in low for i in range(16)]
            return [sum((x > y) - (x < y) for y in values) for x in values]

        def strength(x, y):
            c = sum(a * b for a, b in zip(x, y, strict=True))
            return Fraction(c * abs(c), sum(a * a for a in x) * sum(b * b for b in y))

        cols = {s: ranks(s) for pair in R["SHIFTS"].values() for s in pair}
        for t in combinations(range(16), 4):
            y = ranks(t)
            for col, x in cols.items():
                self.assertEqual(
                    strength(x, y), R["values"]((col,), frozenset(t), "exact")[0]
                )
        orbit = R["orbit"]()
        self.assertEqual(orbit["pair"]["raw"], [116, 91])
        self.assertEqual(orbit["pair"]["exact"], [116, 116])
        self.assertEqual(orbit["wide"], orbit["miss"])
        self.assertEqual(orbit["wide"]["exact"][1], 126)
        self.assertEqual(orbit["wide"]["raw"][1], 91)


class FreshControls(unittest.TestCase):
    def test_independent_schedule(self):
        self.assertEqual(sha256(DRIVER.read_bytes()).hexdigest(), R["DRIVER"])
        self.assertEqual(P["CASES"], R["SHIFTS"])
        for backend in ("core", "cuda", "rocm"):
            bank = "cuda" if backend == "cuda" else "rust"
            rows = P["orders"](bank)
            digest, lows = R["schedule"](backend)
            self.assertEqual(digest, P["ORDER_HASH"][bank])
            self.assertEqual(
                tuple({i for i, src in enumerate(row) if src < 4} for row in rows), lows
            )

    def test_prefix_decisions_including_threshold_equality(self):
        for backend, pivot in (("cuda", 8), ("core", 12), ("rocm", 12)):
            for model, wins in (("raw", []), ("rounded", [pivot])):
                case = R["fresh_case"](backend, "fp64", "wide", model)
                self.assertEqual(case["replay_hits"][1], wins)
                self.assertTrue(P["compare"](case)["public_replay_agree"])
                self.assertIs(case["public"]["19"]["signal"], not wins)
                # Change just one prefix. The total at 20 stays intact.
                prefix = case["public"][str(pivot + 1)]
                prefix["hits"][0] ^= 1
                self.assertFalse(P["compare"](case)["public_replay_agree"])

    def test_reject_wrong_public_encoding(self):
        fake = SimpleNamespace(
            combo=(1,),
            family="interaction",
            candidate_id="interaction:1",
            p_values={"spearman": 0.05},
        )
        report = SimpleNamespace(
            permutations=[fake], decision=SimpleNamespace(signal_detected=True)
        )
        self.assertEqual(P["public"](report, 19)["hits"], [0])
        with self.assertRaisesRegex(ValueError, "corrected count"):
            P["public"](report, 20)

    def test_model_classification_is_a_separate_check(self):
        record = dict(
            backend="core",
            runner=R["DRIVER"],
            source_label="f" * 40,
            metric="spearman",
            n=16,
            seed=201,
            draws=20,
            threshold=0.05,
            payload=None,
            core=dict(
                binary="gafime/gafime_py.so",
                wheel="test.whl",
                binary_sha256="a" * 64,
                wheel_sha256="b" * 64,
            ),
        )
        profile = dict(
            profile="mixed",
            schedule_hypothesis="rust",
            orders_sha256=P["ORDER_HASH"]["rust"],
            y_sha256=R["columns"]("mixed", 16, R["Y"]),
            permutation={"placement": "gafime_cpu"},
            cases={k: R["fresh_case"]("core", "mixed", k, "raw") for k in P["CASES"]},
        )
        record["profiles"] = [profile]
        self.assertEqual(
            R["fresh"](record)["profiles"]["mixed"]["matching_scores"], "split"
        )
        with self.assertRaisesRegex(ValueError, "source"):
            R["fresh"](record, "0" * 40)
        wide = profile["cases"]["wide"]
        wide["replay"][12][0] = wide["observed"][1]
        with self.assertRaisesRegex(ValueError, "both fresh models"):
            R["fresh"](record)


class Push(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = R["historical"](R["load"]())

    def setUp(self):
        self.packet = R["load"](R["PUSH"], R["PUSH_PIN"])
        self.cuda = self.packet["jobs"]["cuda"]
        self.item = self.cuda["stdout"]["profiles"][0]

    def reject(self, reason):
        self.cuda["stdout_sha256"] = sha256(
            R["canonical"](self.cuda["stdout"]) + b"\n"
        ).hexdigest()
        with self.assertRaisesRegex(ValueError, reason):
            R["direct_push"](self.packet, self.first)

    def test_installed_prefixes_and_replays(self):
        result = R["direct_push"](self.packet, self.first)
        self.assertEqual(result["split_profiles"], 6)
        self.assertEqual(result["public_reports"], 372)
        self.assertEqual(result["explicit_targets"], 600)
        self.assertEqual(result["prefix_hits"], dict(wide=[], miss=[], narrow=[14]))
        for backend, job in self.packet["jobs"].items():
            j = 8 if backend == "cuda" else 12
            for p in job["stdout"]["profiles"]:
                wide = p["cases"]["wide"]
                narrow = p["cases"]["narrow"]
                observed = float.fromhex(wide["observed"][1])
                self.assertEqual(
                    math.nextafter(observed, 0).hex(), wide["replay"][j][0]
                )
                self.assertEqual(observed.hex(), narrow["replay"][14][0])
                self.assertEqual(wide["public"]["19"]["p"], [(0.05).hex()])
                self.assertIs(wide["public"]["19"]["signal"], True)
                self.assertEqual(narrow["public"]["20"]["p"], [(2 / 21).hex()])

    def test_substituted_artifact(self):
        self.packet["selected"][1]["artifact_id"] += 1
        self.reject("selection receipts")

    def test_substituted_payload(self):
        self.cuda["stdout"]["payload"]["binary_sha256"] = "0" * 64
        self.reject("installed identity")

    def test_swapped_device(self):
        self.item["device"]["name"] = "unexpected"
        self.reject("push device")

    def test_changed_critical_word(self):
        wide = self.item["cases"]["wide"]
        wide["replay"][8][0] = wide["observed"][1]
        self.reject("both fresh models")

    def test_changed_critical_prefix_preserving_final_p(self):
        wide = self.item["cases"]["wide"]
        wide["public"]["9"].update(hits=[1], p=[(2 / 10).hex()])
        self.reject("both fresh models")

    def test_missing_profile(self):
        self.cuda["stdout"]["profiles"].pop()
        self.reject("push profiles")

    def test_changed_original_audit(self):
        self.packet["first_audit_sha256"] = "a" * 64
        self.reject("original push audit")


if __name__ == "__main__":
    unittest.main()
