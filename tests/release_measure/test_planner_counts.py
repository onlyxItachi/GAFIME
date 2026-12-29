"""Planner replay and negative controls, with no build or accelerator."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
from statistics import median
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-planner-counts"
R = runpy.run_path(str(ROOT / "replay.py"))


class PlannerCounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = R["load"]()
        cls.results = R["replay"](cls.bundle)

    def test_offline_scope(self):
        self.assertEqual(list(self.results), ["ABC", "BC", "CD", "ABD", "BD"])
        for name, row in self.results.items():
            actual = tuple(row[k] for k in ("plans", "errors", "workers"))
            self.assertEqual(
                actual, (50, 27, 144) if len(name) == 3 else (674, 123, 456)
            )
        self.assertEqual(R["counts"](True)["u128_mismatch"], 987)
        self.assertEqual(R["counts"](False)["u128_mismatch"], 0)
        original = self.bundle["records"]["ABC"]["cases"]
        self.assertEqual(
            original["short"]["expected_sha256"], original["sparse"]["expected_sha256"]
        )
        self.assertEqual(original["central"]["header"], "132 8778 132 0")
        self.assertEqual(original["transition_524288"]["header"], "524288 1048576 2 0")
        self.assertEqual(original["transition_524289"]["header"], "524289 1048578 2 1")
        self.assertEqual(original["unranked"]["header"], "524289 1048578 2 0")

    def test_repeated_arms_and_adverse_results(self):
        seen = {}
        for study, receipt in self.bundle["records"].items():
            for letter, arm in zip(study, receipt["sources"].values(), strict=True):
                key = (R["suite"](study), letter)
                # Temporary rlib digests vary. Compare the actual timed image.
                identity = (
                    arm["tree"],
                    arm["listing_sha256"],
                    arm["artifacts"]["plan"],
                )
                self.assertEqual(seen.setdefault(key, identity), identity)
        for run, pair, shapes, wins in (
            ("ABC", "BC", 7, 42),
            ("ABD", "AD", 8, 48),
            ("BC", "BC", 38, 226),
            ("CD", "CD", 25, 129),
            ("BD", "BD", 38, 224),
        ):
            counts = [
                (r, w)
                for series in self.results[run]["times"].values()
                for k, r, w in R["comparisons"](series)
                if k == pair
            ]
            self.assertEqual(sum(r > 1 for r, _ in counts), shapes)
            self.assertEqual(sum(w for _, w in counts), wins)
        workers = [
            worker
            for receipt in self.bundle["records"].values()
            for worker in receipt["workers"]
        ]
        self.assertEqual(len(workers), 1656)
        self.assertEqual(sum(w["involuntary"] for w in workers), 2161)
        self.assertEqual(max(w["hwm_kib"] for w in workers), 4020)

    def test_documented_medians_and_paired_ratios(self):
        documented = set()
        for row in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
            fields = row.split(" | ")
            if fields[0][2:] not in self.results:
                continue
            run, shape = fields[0][2:], fields[1]
            series = self.results[run]["times"][shape]
            values = [f"{median(t):.2f}" for t in series.values()]
            ratios = [
                f"{ratio:.3f} ({wins}/6)" for _, ratio, wins in R["comparisons"](series)
            ]
            self.assertEqual(
                row, "| " + " | ".join([run, shape, *values, *ratios]) + " |"
            )
            documented.add((run, shape))
        self.assertEqual({k for k, _ in documented}, set(self.results))
        self.assertIn(("ABC", "unary_only"), documented)
        self.assertIn(("CD", "shared_pivot_8192_262145"), documented)
        self.assertIn(("CD", "default_128"), documented)
        self.assertIn(("BD", "default_65536"), documented)
        self.assertTrue(
            all(("ABD", k) in documented for k in self.results["ABD"]["times"])
        )

    def test_provenance_and_counts(self):
        reference = {legacy: R["counts"](legacy) for legacy in (False, True)}
        for path, value, why in [
            (("sources", "A", "commit"), "0" * 40, "commit identity"),
            (("sources", "B", "count_checks", "outputs"), "f" * 64, "binomial oracle"),
            (
                ("sources", "A", "artifacts", "plan", "sha256"),
                "1" * 64,
                "build identity",
            ),
            (("tools", "plan.rs"), "e" * 64, "probe digest"),
        ]:
            record = deepcopy(self.bundle["records"]["ABC"])
            target = record
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, why):
                R["verify_sources"]("ABC", record, self.bundle["tools"], reference)

    def test_input_output_and_assignment(self):
        pools = [R["pool"](p) for p in self.bundle["pools"]]
        for study, name, key, why in [
            ("ABC", "higher_only", "input_sha256", "order input"),
            ("CD", "default_32", "expected_sha256", "descriptor stream"),
            ("ABD", "unknown_first", "header", "descriptor stream"),
            ("BD", "shared_sparse_late_2", "iters", "block length"),
        ]:
            kind = R["suite"](study)
            spec = self.bundle["cases"][kind][name]
            row = self.bundle["records"][study]["cases"][name].copy()
            row[key] = "wrong"
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, why):
                R["verify_case"](study, spec, pools, row)

    def test_timing_rejections(self):
        for key, value, why in [
            ("arm", "B", "worker order"),
            ("stop_ns", 0, "clock bounds"),
            ("block_ns", [1] * 8, "timing blocks"),
            ("block_ns", [False] * 9, "timing blocks"),
            ("hwm_kib", 0, "process bounds"),
            ("involuntary", -1, "process bounds"),
        ]:
            record = deepcopy(self.bundle["records"]["BD"])
            record["workers"][0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, why):
                R["workers"]("BD", record, self.bundle["guards"]["BD"])
        original = self.bundle["records"]["ABC"]
        guard = self.bundle["guards"]["ABC"]
        with self.assertRaisesRegex(ValueError, "guard status"):
            R["workers"]("ABC", original, {**guard, "reason": "budget"})
        with self.assertRaisesRegex(ValueError, "worker count"):
            R["workers"](
                "ABC", {**original, "workers": original["workers"][:-1]}, guard
            )

    def test_archive_and_extraction(self):
        with patch.object(Path, "read_bytes", return_value=b"truncated"):
            with self.assertRaisesRegex(ValueError, "archive digest"):
                R["load"]()
        with TemporaryDirectory() as temporary:
            dest = Path(temporary) / "probe"
            R["extract"](self.bundle, dest)
            with self.assertRaises(FileExistsError):
                R["extract"](self.bundle, dest)
            for name, digest in R["PINS"].items():
                result = dest / name
                self.assertEqual(
                    sha256((result / "recorded.json").read_bytes()).hexdigest(), digest
                )
                self.assertTrue(
                    (result / "run.sh")
                    .read_text()
                    .endswith(" ".join(R["HEADS"][s] for s in name) + "\n")
                )
                self.assertFalse((result / "fresh.json").exists())


if __name__ == "__main__":
    unittest.main()
