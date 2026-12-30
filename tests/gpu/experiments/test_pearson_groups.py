"""CPU-only verification of the frozen CUDA input and receipt checker."""

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import math
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
HELPERS = HERE
groups = SimpleNamespace(**runpy.run_path(str(HERE / "pearson_groups.py")))


class Groups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xs, cls.ys, cls.scores, cls.cases, cls.ideal = groups.fixture(HELPERS)

    def test_generated_header(self):
        dest = io.StringIO()
        with contextlib.redirect_stdout(dest):
            groups.header(self.xs, self.ys, self.scores, self.cases)
        self.assertEqual(
            hashlib.sha256(dest.getvalue().encode()).hexdigest(),
            "ce53775d032c3415af8f8f05c16c41729c2273db11756cd030d1e9b02e1d59a5",
        )

    def test_packed_intersections_and_masks(self):
        def packed(columns):
            words = list(groups.pack(columns))
            return [
                sum(v << (32 * b) for b, v in enumerate(words[i : i + 32]))
                for i in range(0, len(words), 32)
            ]

        xs, ys = packed(self.xs), packed(self.ys)
        self.assertEqual([x.bit_count() for x in xs], [128, 448] * 16)
        self.assertEqual([y.bit_count() for y in ys], [256] * 20)
        a = []
        for j, y in enumerate(ys):
            row = []
            for i, x in enumerate(xs):
                k = x.bit_count()
                centered = (x & y).bit_count() - k / 4
                score = centered / math.sqrt((k - k * k / 1024) * 192)
                self.assertEqual(groups.word(score), groups.word(self.scores[j][i]))
                row.append(int(abs(centered)))
            a.append(row)
        for c in self.cases:
            masks = []
            for g, t in enumerate(c["cuts"]):
                # Here kx*ky/n is an integer, giving an independent coarse grid.
                lower = (t + 1023) // 1024
                masks.append(
                    sum(
                        (max(row[g : c["width"] : 2]) >= lower) << j
                        for j, row in enumerate(a[: c["draws"]])
                    )
                )
            self.assertEqual(masks, c["masks"])
            self.assertEqual((masks[0] | masks[1]).bit_count(), c["hits"])
        self.assertEqual([self.ideal[w].bit_count() for w in (8, 32)], [1, 7])

    def test_synthetic_receipts_and_mutations(self):
        # These objects test parsing only. None are measured or written.
        def row(i, arm, r):
            item = {k: v for k, v in self.cases[i].items() if k != "rn_mask"}
            if arm != "cut":
                item["cuts"] = []
            item.update(case=i, arm=arm, round=r)
            if r >= 0:
                item.update(plan_ns=3, request_ns=8, batch_ns=12)
            return item

        arms = ("cell", "group", "cut")
        verify = [row(i, arm, -1) for i in range(13) for arm in arms]
        bench = verify + [
            row(i, arm, r)
            for i in (0, 1)
            for r, order in enumerate(itertools.permutations(arms))
            for arm in order
        ]
        groups.check(verify, self.cases, "verify")
        groups.check(bench, self.cases, "bench")
        for bad in (verify, bench[:-1], bench[::-1], bench + bench[:1]):
            with self.assertRaises(ValueError):
                groups.check(bad, self.cases, "bench")
        for override in (
            {"hits": True},
            {"hits": -1},
            {"cuts": [12288, 18432]},
            {"q": "3fb4f2ec413cb52a"},
            {"masks": [2562, 656384]},
            {"p": "3fd5555555555554"},
            {"round": 4},
            {"arm": "group"},
            {"plan_ns": 9},
            {"batch_ns": 0},
            {"unused": 0},
        ):
            with self.assertRaises(ValueError):
                groups.check([*bench[:-1], bench[-1] | override], self.cases, "bench")
        with self.assertRaises(ValueError):
            json.loads('{"q":1,"q":2}', object_pairs_hook=groups.unique)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--helpers", type=Path, default=HERE)
    options, rest = parser.parse_known_args()
    HELPERS = options.helpers
    unittest.main(argv=[__file__, *rest])
