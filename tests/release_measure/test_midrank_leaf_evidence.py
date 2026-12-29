"""Offline positive and negative controls for the midrank leaf receipt."""

from pathlib import Path
import runpy
import unittest

REPLAY = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / "docs/evidence/v1.1-midrank-leaf/replay.py"
    )
)


class MidrankLeafEvidence(unittest.TestCase):
    def setUp(self):
        self.archive = REPLAY["load"]()
        self.files = self.archive["files"]

    def test_full_study_and_adverse_block(self):
        report = REPLAY["replay"](self.archive)
        rows = report["paired"]
        self.assertEqual(sum(row["pairs"] for row in rows), 324)
        self.assertEqual([r["n"] for r in rows if r["constant"]], [4096, 350115])
        self.assertEqual(
            [
                (r["n"], loss["process"], loss["block"])
                for r in rows
                for loss in r["losses_or_ties"]
            ],
            [(4194305, 3, 4)],
        )
        self.assertEqual(len(rows[-1]["by_process"]), 3)
        self.assertAlmostEqual(rows[-1]["paired_ratio"], 1.9813, places=4)
        perf = report["process_counters_per_timed_row"]
        self.assertEqual([p["calls"] for p in perf], [2047, 383])
        self.assertGreater(
            perf[1]["midrank"]["miss_percent"], perf[1]["ordinary"]["miss_percent"]
        )

    def test_corruption_and_source_drift(self):
        for part in ("files", "inputs"):
            for name in self.archive[part]:
                with self.subTest(name=name):
                    changed = dict(self.archive[part])
                    changed[name] += " "
                    with self.assertRaises(ValueError):
                        REPLAY["verify"]({**self.archive, part: changed})

    def test_design_checks_even_without_digests(self):
        name = "block2.csv"
        for old, new, reason in (
            ("3fb2b202b79a09dd", "3fb2b202b79a09de", "score bits"),
            (",0,0,ordinary,", ",0,1,ordinary,", "trial order"),
            ("ordinary,16320,", "ordinary,16319,", "trial order"),
            ("Avx512", "Avx2", "trial order"),
        ):
            with self.subTest(edit=old):
                changed = self.files[name].replace(old, new, 1)
                with self.assertRaisesRegex(ValueError, reason):
                    REPLAY["paired"]({**self.files, name: changed}, {})

    def test_perf_checks_even_without_digests(self):
        scores = {}
        REPLAY["paired"](self.files, scores)
        name = "ctr-65537-1-ordinary.stat"
        stdout = self.archive["wrapper_stdout"]
        for old, new, reason in (
            ("100.00", "99.98", "perf event"),
            ("instructions:u", "cycles:u", "perf event"),
            ("35392245", "1", "counter window"),
        ):
            with self.subTest(edit=old):
                changed = self.files[name].replace(old, new, 1)
                with self.assertRaisesRegex(ValueError, reason):
                    REPLAY["counters"]({**self.files, name: changed}, scores, stdout)
        lines = stdout.splitlines(keepends=True)
        lines[4], lines[5] = lines[5], lines[4]
        with self.assertRaisesRegex(ValueError, "counter order"):
            REPLAY["counters"](self.files, scores, "".join(lines))


if __name__ == "__main__":
    unittest.main()
