"""Check the historical short-grid archive and reject tampered receipts."""

import json
from pathlib import Path
import runpy
from statistics import median
import unittest

grid = runpy.run_path(str(Path(__file__).with_name("replay_short_grid.py")))
read = grid["read_bundle"]
replay = grid["replay"]
SIX = "geometry-six/rocm"


class ShortGrid(unittest.TestCase):
    def test_reconstruct_all_trials(self):
        results = {name: replay(name, read(name)) for name in grid["BUNDLES"]}
        self.assertEqual(sum(len(v["cases"]) for v in results.values()), 198)
        first = results["geometry-1/rocm"]["artifacts"]
        split = results["geometry-iso2/rocm"]["artifacts"]
        tiny = results["geometry-tiny/rocm"]["artifacts"]
        six = results[SIX]["artifacts"]
        self.assertEqual(first["on"], split["off"])
        self.assertEqual(split["on"], tiny["off"])
        self.assertEqual(tiny["off"], six["off"])
        self.assertNotEqual(tiny["on"], six["on"])
        self.assertNotEqual(
            first["on"]["sha256"],
            results["geometry-1/cuda"]["artifacts"]["on"]["sha256"],
        )

        four = results[SIX]["cases"]["mixed/four"]["warm"]
        wall = four["wall_ns"]
        self.assertEqual(
            [round(median(ns) / 1000, 1) for ns in wall.values()], [82.4, 104.9, 81.1]
        )
        self.assertEqual(
            four["off/on"]["pairs"],
            [x / y for x, y in zip(wall["off"], wall["on"], strict=True)],
        )
        self.assertAlmostEqual(four["off/on"]["median"], 1.288, places=3)
        generic = results[SIX]["cases"]["fp32/generic_pairs"]["warm"]
        self.assertAlmostEqual(generic["old/on"]["median"], 0.828, places=3)

    def test_reject_mislabelled_or_incomplete_grid(self):
        bundle = read(SIX)
        bundle["artifacts"]["off"] = read("geometry-iso2/rocm")["artifacts"]["off"]
        with self.assertRaisesRegex(ValueError, "arm source"):
            replay(SIX, bundle)
        with self.assertRaisesRegex(ValueError, "route"):
            replay("geometry-1/cuda", read("geometry-1/rocm"))
        bundle = read(SIX)
        del bundle["proofs"]["fp32/generic_pairs"]
        with self.assertRaisesRegex(ValueError, "case order"):
            replay(SIX, bundle)
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            json.loads('{"pid":1,"pid":2}', object_pairs_hook=grid["unique"])

    def test_worker_and_summary_checks(self):
        bundle = read(SIX)
        bundle["workers"].pop()
        with self.assertRaisesRegex(ValueError, "wrong process order"):
            replay(SIX, bundle)
        bundle = read(SIX)
        bundle["workers"][0]["ns"][0].pop()
        with self.assertRaisesRegex(ValueError, "sample count"):
            replay(SIX, bundle)
        bundle = read(SIX)
        bundle["artifacts"]["old"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "1-old.json hash"):
            replay(SIX, bundle)
        bundle = read(SIX)
        bundle["comparison_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "compare-results hash"):
            replay(SIX, bundle)

    def test_reject_rehashed_nonmedian_edit(self):
        # Raising a single warm maximum leaves even the complete comparison
        # summary unchanged. The independent bundle pin must still reject it.
        bundle = read(SIX)
        worker = bundle["workers"][0]
        row = worker["ns"][0]
        row[row.index(max(row[2:-1]), 2)] += 1
        driver = grid["driver_for"]("geometry-six")
        record = grid["expand_worker"](driver, bundle, worker)
        worker["sha256"] = driver.digest(grid["wire"](record))
        with self.assertRaisesRegex(ValueError, "historical bytes"):
            replay(SIX, bundle)


if __name__ == "__main__":
    unittest.main()
