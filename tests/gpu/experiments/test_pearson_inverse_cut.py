"""Strict offline decision checks against fractions, native words and the pinned oracle."""

import argparse
import math
import runpy
import struct
import unittest
from fractions import Fraction as F
from itertools import combinations_with_replacement
from pathlib import Path
from types import SimpleNamespace

model = SimpleNamespace(
    **runpy.run_path(str(Path(__file__).with_name("pearson_inverse_cut.py")))
)
REFERENCE = model.REFERENCE


def prev(x):
    return math.nextafter(x, 0.0)


def up(x):
    return math.nextafter(x, math.inf)


def midpoint(q):
    return (F(q) + F(prev(q))) / 2


def word(x):
    return struct.unpack(">Q", struct.pack(">d", x))[0]


class Boundary(unittest.TestCase):
    def test_first_hitting_word(self):
        grid = (
            2**-500,
            up(2**-500),
            2**-450,
            up(2**-450),
            0.1,
            prev(0.5),
            0.5,
            up(0.5),
            0.7,
            prev(1.0),
            1.0,
        )
        for q in grid:
            m = midpoint(q)
            self.assertEqual(m.numerator.bit_length(), 54)
            for d in (*grid, up(1.0), math.sqrt(21.0), prev(2**500), float(2**500)):
                c = model.inverse_cut(q, d)
                # No attainable binary64 covariance equals the exact midpoint times D.
                self.assertLess(F(prev(c)), m * F(d))
                self.assertGreater(F(c), m * F(d))
                self.assertLess(prev(c) / d, q)
                self.assertGreaterEqual(c / d, q)
                if min(q, d) >= 2**-450:
                    self.assertEqual(
                        word(c), word(model.inverse_cut(q, d, residual=True))
                    )

    def test_binary_32_by_symmetry(self):
        # Complement either axis and swap axes without changing |r|.
        for kx, ky in combinations_with_replacement(range(1, 17), 2):
            d = model.denominator(32, kx, ky)
            for h in range(kx + 1):
                a = abs(32 * h - kx * ky)
                score = (a / 32) / d
                if score == 0:
                    self.assertEqual(model.integer_cut(32, d, -score), 0)
                for q in {prev(score), score, up(score)}:
                    if not 2**-500 <= q <= 1:
                        continue
                    expected = math.floor(32 * F(d) * midpoint(q)) + 1
                    self.assertEqual(model.integer_cut(32, d, -q), expected)
                    self.assertEqual(
                        model.integer_cut(32, d, q, residual=True), expected
                    )
                    self.assertEqual(a >= expected, score >= q)

    def test_round_variance_product_before_sqrt(self):
        n, kx, ky = 65536, 32767, 32758
        product = F(kx * (n - kx) * ky * (n - ky), n * n)
        d = model.denominator(n, kx, ky)
        self.assertEqual(d.hex(), "0x1.fffffe6bffff7p+13")
        self.assertLess(midpoint(prev(d)) ** 2, product)
        self.assertLess(product, midpoint(d) ** 2)
        self.assertLess(midpoint(d) ** 2, F(float(product)))
        self.assertLess(F(float(product)), midpoint(up(d)) ** 2)
        a = kx * ky  # feasible h=0
        q = (a / n) / prev(d)
        self.assertEqual(word(q), word((a / n) / d) + 1)
        self.assertGreater(model.integer_cut(n, d, q), a)
        self.assertLessEqual(model.integer_cut(n, prev(d), q), a)

    def test_sentinels_and_declines(self):
        d = model.denominator(32, 16, 16)
        for q in (0.0, -0.0, math.inf, -math.inf, math.nan):
            self.assertEqual(model.integer_cut(32, d, q), 0)
        self.assertEqual(model.integer_cut(32, d, -1.0), 256)
        self.assertGreater(model.integer_cut(32, d, up(1.0)), 32**2)
        for kx, ky in ((0, 8), (32, 8), (16, 0), (16, 32)):
            z = model.denominator(32, kx, ky)
            self.assertEqual(z, 0.0)
            self.assertEqual(model.integer_cut(32, z, -0.0), 0)
            self.assertGreater(model.integer_cut(32, z, 0.1), 32**2)
        for v in (True, 1, -1.0, 0.0, prev(2**-500), math.nan, math.inf, up(2**500)):
            with self.assertRaises(ValueError):
                model.inverse_cut(v, d)
            with self.assertRaises(ValueError):
                model.inverse_cut(1.0, v)
        with self.assertRaises(ValueError):
            model.inverse_cut(2**-500, 1.0, residual=True)
        for bad in (
            (31, 2, 3),
            (48, 1, 1),
            (131072, 2, 2),
            (32, 33, 0),
            (32, 0, -1),
            (32, True, 2),
        ):
            with self.assertRaises(ValueError):
                model.denominator(*bad)
        for bad in (
            (32, 1, 0.0),
            (32, 1.0, True),
            (32, math.nan, 0.0),
            (32, 8.0, 2**-501),
        ):
            with self.assertRaises(ValueError):
                model.integer_cut(*bad)


class Decisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = model.reference(REFERENCE)
        cls.results = {key: model.replay(cls.ref, key) for key in model.CASES}

    def test_bound_source_and_schedule(self):
        with self.assertRaises(ValueError):
            model.reference(__file__)
        digest = {
            32: "cd995277c9a25c0b1e592c66029e03c778d5a8888b7537c7a7f237d58ee5c610",
            64: "a98ac61bdb6c768ad1f635987a30facfccb6c8b6d63b6f9d9c06bb9b2d41053b",
        }
        for key, (n, _, _) in model.CASES.items():
            self.assertEqual(self.results[key]["order_sha256"], digest[n])
        for bad in (0, 26, True):
            with self.assertRaises(ValueError):
                model.replay(self.ref, "ideal_tie", bad)

    def test_family_decisions_and_ties(self):
        expected = {
            "ideal_tie": (
                [0, 16],
                [1, 16],
                [0, 16],
                [0, 3],
                [[96, 145], [32, 48]],
                ["0" * 20, "11011101011111101111"],
            ),
            "false_miss": ([20], [20], [0], [20], [[7]], ["1" * 20]),
            "false_hit": (
                [0, 14],
                [1, 14],
                [1, 14],
                [0, 4],
                [[216, 145], [72, 48]],
                ["0" * 20, "11001110111011101110"],
            ),
        }
        for name, (native, ideal, rn, ties, cuts, bits) in expected.items():
            r = self.results[name]
            self.assertEqual(
                r["hits"], {"native_and_cut": native, "ideal": ideal, "rn_product": rn}
            )
            self.assertEqual(r["native_ties"], ties)
            self.assertEqual(
                r["ideal_ties"],
                {"ideal_tie": [1, 11], "false_miss": [20], "false_hit": [1, 4]}[name],
            )
            self.assertEqual(r["ideal_bits"], ["1" + bits[0][1:], *bits[1:]])
            self.assertEqual(r["integer_cuts"], cuts)
            self.assertEqual(r["native_bits"], bits)
            for key, counts in r["hits"].items():
                for count, p in zip(counts, r["p_f64"][key], strict=True):
                    self.assertEqual(
                        word(float.fromhex(p)), word(float(F(count + 1, 21)))
                    )
                    self.assertEqual(float.fromhex(p) <= 0.05, count == 0)
        for draws, tail in ((19, 15), (25, 21)):
            hits = model.replay(self.ref, "ideal_tie", draws)["hits"]
            self.assertEqual(hits["native_and_cut"], [0, tail])
            self.assertEqual(hits["ideal"], [1, tail])

    def test_first_draw_signed_words_and_rounded_product_errors(self):
        r = self.results["ideal_tie"]
        self.assertEqual(
            r["observed"], ["0x1.4f2ec413cb52bp-1", "-0x1.bee9056fb9c38p-3"]
        )
        self.assertEqual(
            r["first_null"], ["0x1.bee9056fb9c39p-3", "0x1.4f2ec413cb52ap-1"]
        )
        self.assertEqual(F(3) ** 2 / 21, F(9, 2) ** 2 / F(189, 4))
        for name, c in (("false_miss", 7 / 32), ("false_hit", 2.25)):
            r = self.results[name]
            q = abs(float.fromhex(r["observed"][0]))
            d = float.fromhex(r["denominator"][-1])
            self.assertGreater(F(q) * F(d), F(c))
            if name == "false_miss":
                self.assertEqual((word(c / d), word(q * d)), (word(q), word(c) + 1))
                self.assertEqual(r["rn_product_bits"], ["0" * 20])
            else:
                self.assertEqual((word(c / d), word(q * d)), (word(q) - 1, word(c)))
                self.assertEqual(r["rn_product_bits"][0], "1" + "0" * 19)

    def test_pinned_intervals_all_draws(self):
        for name, (n, y, xs) in model.CASES.items():
            r = self.results[name]
            for j in range(20):
                order = self.ref["cuda_order"](n, j)
                z = {i for i, k in enumerate(order) if k in y}
                intervals = []
                for x, dhex in zip(xs, r["denominator"], strict=True):
                    d = float.fromhex(dhex)
                    h = len(x & z)
                    v = abs(h - len(x) * len(y) / n) / d
                    for threads in (128, 256):
                        pair = self.ref["binary_interval"](
                            n, len(x), len(y), h, d, threads
                        )
                        self.assertEqual(pair, (v, v))
                    intervals.append(pair)
                obs = list(map(float.fromhex, r["observed"]))
                self.assertEqual(
                    self.ref["public_hits"](obs, intervals, self.fail),
                    [row[j] == "1" for row in r["native_bits"]],
                )
                if name == "ideal_tie" and j == 0:
                    self.assertEqual(z, {0, 1, 9, 11, 16, 20, 27, 29})
                    self.assertEqual(
                        self.ref["public_hits"]([0.5], intervals, self.fail), [True]
                    )
                    self.assertLess(intervals[0][1], 0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args, remaining = parser.parse_known_args()
    REFERENCE = args.reference
    unittest.main(argv=[__file__, *remaining])
