"""Replay the installed two-worker study and challenge its evidence bindings."""

from copy import deepcopy
import itertools
from pathlib import Path
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "docs/evidence/v1.1-grid-pairs"
study = runpy.run_path(str(HERE / "replay.py"))


class GridEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = list(
            itertools.chain(
                *(
                    study["read"](HERE / f"{name}.jsonl", series=name)
                    for name in study["RECEIPTS"]
                ),
            )
        )

    def test_complete_pairs_and_direction(self):
        self.assertEqual(len(self.records), 220)
        table = study["summarize"](self.records)
        self.assertEqual(len(table), 1356)
        for key, before, after, ratio, wins in (
            ("final/cuda/mixed/wide", 1758.59, 172.77, 10.217, 16),
            ("final/rocm/mixed/wide", 8160.03, 161.62, 50.474, 16),
            ("final/cuda/fp32/past", 94.91, 100.81, 0.939, 0),
            ("final/rocm/fp64/masked", 1408.54, 1809.77, 0.908, 5),
            ("occupancy/cuda/fp64/pair32", 173.685, 278.645, 0.624, 1),
            ("mirror/cuda/fp32/pair24", 120.070, 106.840, 1.148, 15),
            ("verified/cuda/mixed/wide", 1759.803, 172.825, 10.221, 16),
            ("verified/rocm/mixed/pair46", 3471.721, 159.565, 21.748, 16),
        ):
            case = table[key]
            for actual, expected in zip(
                case["median_us"], [before, after], strict=True
            ):
                self.assertAlmostEqual(actual, expected, delta=0.0051)
            self.assertAlmostEqual(case["paired_ratio"], ratio, places=3)
            self.assertEqual(case["faster"], wins)

    def test_challenge_bindings(self):
        data = list(self.records)
        # The first sorted record has a repeat with the same inputs in the
        # second file. Mutate one record at a time, keeping the rest intact.
        for action, problem in [
            (lambda r: r["arms"].reverse(), "sources"),
            (lambda r: r["workers"][0]["common"].update(cpus=[4, 5]), "worker"),
            (lambda r: r["workers"][0].update(pid=r["workers"][1]["pid"]), "worker"),
            (lambda r: r["workers"][1].update(payload="0" * 64), "payloads"),
            (lambda r: r["cells"][0][2].__setitem__(-1, "0" * 64), "mismatch"),
            (lambda r: r["cells"][0][3][0][-1].pop(), "schedule"),
            (lambda r: r["cells"][0][3][0].__setitem__(0, 2), "schedule"),
            (lambda r: r["cells"][0][3][1].__setitem__(1, 1), "schedule"),
        ]:
            data[0] = deepcopy(self.records[0])
            action(data[0][1])
            with (
                self.subTest(problem=problem),
                self.assertRaisesRegex(ValueError, problem),
            ):
                study["summarize"](data)

    def test_reject_changed_bytes_and_missing_run(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            list(study["read"](HERE / "pairs.jsonl", series="retune"))
        with self.assertRaisesRegex(ValueError, "incomplete run"):
            study["summarize"](self.records[:-1])
        with self.assertRaisesRegex(ValueError, "repeated trial"):
            study["summarize"](self.records[:1] * 2)


if __name__ == "__main__":
    unittest.main()
