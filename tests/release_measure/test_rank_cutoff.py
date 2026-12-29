"""Offline controls for Core Spearman and fixed-MI cutoff workers."""

from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2] / "docs/evidence/v1.1-rank-cutoff"
REPLAY = runpy.run_path(str(ROOT / "replay.py"))
BLOB = REPLAY["FILE"].read_bytes()


class RankCutoffEvidence(unittest.TestCase):
    def setUp(self):
        self.bundle = REPLAY["load"](BLOB)

    def test_decisions(self):
        data, workers = REPLAY["reconcile"](self.bundle)
        self.assertEqual(len(workers), 6)
        result = REPLAY["decisions"](data)
        self.assertEqual(
            result["A"],
            dict(top=0, inclusive_hits=[0], stale_rank_hits=[], p=2 / 34, signal=False),
        )
        self.assertEqual(
            result["B"],
            dict(top=1, inclusive_hits=[], stale_rank_hits=[], p=1 / 34, signal=True),
        )

    def test_digests_and_receipts(self):
        with self.assertRaisesRegex(ValueError, "archive digest"):
            REPLAY["load"](BLOB[:-1])
        for field, value, reason in (
            ("raw", " ", "worker bytes"),
            ("sha256", "0" * 64, "worker bytes"),
        ):
            bundle = REPLAY["load"](BLOB)
            worker = bundle["workers"]["PH-fp64"]
            worker[field] = worker[field] + value if field == "raw" else value
            with self.assertRaisesRegex(ValueError, reason):
                REPLAY["reconcile"](bundle)
        self.bundle["compare"]["stdout"].pop(0)
        with self.assertRaisesRegex(ValueError, "comparison"):
            REPLAY["reconcile"](self.bundle)

    def test_semantics_even_without_digests(self):
        for path, value, reason in [
            (("observed", 1, "stale2"), "1", "stale witness"),
            (("draws", 0, 1, "moments", 1, 0), REPLAY["X"], "doubled moments"),
            (("draws", 0, 1, "scores", 1, 0), "0x0.0p+0", "rank bits"),
            (("draws", 1, 5, "joint", 0, 0), -1, "joint counts"),
            (("draws", 1, 5, "scores", 0, 1), "0x1.0p+0", "fixed MI"),
            (("draws", 0, 2, "maximum", 1), "0x1.0p+0", "metric maxima"),
            (("draws", 0, 2, "stale2"), "1", "rational rank hits"),
            (("public", 0, 0, "p", 0), (1 / 34).hex(), "public decision"),
            (("public", 1, 1, "signed"), 1, "public decision"),
            (("public", 1, 1, "signal"), False, "public decision"),
        ]:
            with self.subTest(path=path):
                data, _ = REPLAY["reconcile"](self.bundle)
                item = data
                for key in path[:-1]:
                    item = item[key]
                item[path[-1]] = value
                with self.assertRaisesRegex(ValueError, reason):
                    REPLAY["decisions"](data)


if __name__ == "__main__":
    unittest.main()
