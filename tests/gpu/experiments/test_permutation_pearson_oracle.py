"""CPU-only decision tests. Modeled scores are not device measurements."""

import itertools
import math
import sys
import unittest
from fractions import Fraction

import permutation_pearson_oracle as probe

from replay_pearson_routes import fma, tree_dot


def centered_r2(x, y):
    """Independent two-pass rational reference, including zero variance."""

    def center(a):
        avg = sum(map(Fraction, a)) / len(a)
        return [Fraction(v) - avg for v in a]

    def dot(a, b):
        return sum(u * v for u, v in zip(a, b, strict=True))

    a, b = center(x), center(y)
    return dot(a, b) ** 2 / (dot(a, a) * dot(b, b) or 1)


def warp_dot(x, y):
    cov = 0.0
    for i in range(0, len(x), 256):
        cov += tree_dot(x[i : i + 256], y[i : i + 256], 32)
    return cov


# n, mathematical hits, historical warp hits, separate cached 256-thread model.
# Historical source: docs/evidence/v1.1-cuda-permutation-ties.csv.
CASES = (
    (255, 5, 4, 4),
    (256, 5, 5, 5),
    (257, 5, 3, 2),
    (511, 3, 3, 3),
    (512, 2, 2, 2),
    (513, 6, 6, 6),
    (517, 5, 5, 0),
    (1023, 6, 6, 6),
    (1024, 6, 6, 6),
    (1025, 4, 4, 3),
)


def one_hot_case(n):
    """Replay the analytic fixture under two explicit rounding models."""
    orders = [probe.cuda_order(n, i) for i in range(15)]
    k = n // 3
    x = [float(i == 0) for i in range(n)]
    y = [float(i < k) for i in range(n)]
    ideal = probe.ideal_hits([[5.0] * n, x, [-v for v in x]], y, orders)
    ties = sum(order[0] < k for order in orders)
    if ideal != [15, ties, ties]:
        raise AssertionError("integer moments disagree with one-hot formula")

    # Binary raw sums are exact. Centering uses the rounded means.
    dx = [v - 1 / n for v in x]
    dy = [v - k / n for v in y]
    xx = tree_dot(dx, dx, 128)

    def warp(z):
        return abs(warp_dot(dx, z) / math.sqrt(xx * tree_dot(z, z, 128)))

    den = math.sqrt(tree_dot(dx, dx, 256) * tree_dot(dy, dy, 256))
    threshold = tree_dot(dx, dy, 256) / den
    warp_threshold = warp(dy)
    warp_hits = cached_hits = replayed_nulls = replayed_scores = 0
    for order in orders:
        z = [dy[i] for i in order]
        warp_hits += warp(z) >= warp_threshold
        score = tree_dot(dx, z, 256) / den
        interval = probe.binary_interval(n, 1, k, int(order[0] < k), den, 256)
        if not interval[0] <= abs(score) <= interval[1]:
            raise AssertionError("score outside binary certificate")
        calls = []

        def replay(i):
            calls.append(i)
            return (0.0, score, -score)[i]

        hits = probe.public_hits(
            [0.0, threshold, -threshold], [(0, 0), interval, interval], replay
        )
        if hits != [True, abs(score) >= threshold, abs(score) >= threshold]:
            raise AssertionError("bounded decision differs from exhaustive replay")
        cached_hits += hits[1]
        replayed_nulls += bool(calls)
        replayed_scores += len(calls)
    return ideal[1], warp_hits, cached_hits, replayed_nulls, replayed_scores


class Ideal(unittest.TestCase):
    def test_schedule_and_historical_ties(self):
        self.assertEqual(probe.cuda_order(7, 0), [3, 1, 2, 5, 6, 4, 0])
        self.assertEqual(probe.cuda_order(7, 1), [6, 5, 2, 4, 0, 1, 3])
        for n, ideal, warp, model in CASES:
            with self.subTest(n=n):
                replays = (
                    (0, 0) if n in (256, 512, 1024) else (ideal, 2 * ideal - model)
                )
                self.assertEqual(one_hot_case(n), (ideal, warp, model, *replays))

    def test_dyadic_inputs_against_independent_centered_reference(self):
        tiny, huge = math.ulp(0.0), sys.float_info.max
        cols = [
            [-huge, tiny, huge, 0.0],
            [0.0, 0.25, -2.0, 1.25],
            [1.0, 1.0, math.nextafter(1.0, 2.0), 1.0],
            [-0.0] * 4,
        ]
        for y in ([2.0, tiny, 3.5, -0.25], [1.0] * 4):
            thresholds = [centered_r2(x, y) for x in cols]
            for order in itertools.permutations(range(4)):
                z = [y[i] for i in order]
                best = max(centered_r2(x, z) for x in cols)
                self.assertEqual(
                    probe.ideal_hits(cols, y, [order]),
                    [int(best >= v) for v in thresholds],
                )

    def test_unsigned_bounds_and_stored_lattice(self):
        self.assertEqual(probe.unsigned_bits(2**18, 1, 1), (37, 103))
        self.assertEqual(probe.unsigned_bits(65539, 255, 1), (48, 122))
        self.assertEqual(probe.unsigned_bits(2**18, 255, 1), (52, 134))
        span = max(probe.lattice([i / 127 for i in range(-128, 129)]))
        self.assertEqual(span, 145249953336295680)
        self.assertEqual(probe.unsigned_bits(65539, span, 1), (147, 319))

    def test_reject_unsupported_inputs(self):
        x = [0.0, 1.0, 2.0]
        for order in ([0, 0, 2], [0, 1, 3], [0, 1], [0, True, 2]):
            with self.assertRaises(ValueError):
                probe.ideal_hits([x], x, [order])
        for bad in (math.inf, math.nan, 2):
            with self.assertRaises(ValueError):
                probe.ideal_hits([[0.0, bad, 1.0]], x, [[0, 1, 2]])
        with self.assertRaises(ValueError):
            probe.cuda_order(2049, 0)
        with self.assertRaises(ValueError):
            probe.binary_interval(7, 5, 5, 2, 1.0, 256)


class Decisions(unittest.TestCase):
    def test_rounded_tie_vs_exact_and_epsilon(self):
        order = probe.cuda_order(4, 6)
        self.assertEqual(order, [2, 1, 0, 3])
        for d in (2**-28, 2**-22):
            x = [d, 1.0, -d, -1.0]
            z = [x[i] for i in order]
            self.assertEqual(probe.ideal_hits([x], x, [order]), [0])
            norm = tree_dot(x, x, 256)
            null = tree_dot(x, z, 256) / math.sqrt(norm * norm)
            self.assertLessEqual(1 - null, 2e-12)
            self.assertEqual(null == 1.0, d == 2**-28)
            self.assertEqual(
                probe.public_hits([1.0], [None], lambda _: null), [d == 2**-28]
            )

    def test_cached_norm_changes_a_decision(self):
        n, k = 15, 5
        x = [float(i == 0) - 1 / n for i in range(n)]
        y = [float(i < k) - k / n for i in range(n)]
        z = [y[i] for i in probe.cuda_order(n, 6)]
        xx = tree_dot(x, x, 256)
        cached = math.sqrt(xx * tree_dot(y, y, 256))
        refreshed = math.sqrt(xx * tree_dot(z, z, 256))
        threshold = tree_dot(x, y, 256) / cached
        cov = tree_dot(x, z, 256)
        self.assertEqual(cov / cached, math.nextafter(threshold, 0.0))
        self.assertEqual(cov / refreshed, threshold)

    def test_binary_certificate_both_geometries(self):
        # Every nonconstant four-bit column pair, plus ragged multi-round dots.
        tiny = list(itertools.product((0, 1), repeat=4))[1:-1]
        pairs = list(itertools.product(tiny, repeat=2))
        for n in (255, 257, 515, 1025):
            pairs.append(
                ([int(i % 5 < 3) for i in range(n)], [int(i % 7 < 2) for i in range(n)])
            )
        for a, b in pairs:
            n, p, k = len(a), sum(a), sum(b)
            h = sum(x * y for x, y in zip(a, b, strict=True))
            x, y = [v - p / n for v in a], [v - k / n for v in b]
            for threads in (128, 256):
                for ma in (fma, lambda a, b, c: a * b + c):
                    xx = tree_dot(x, x, threads, ma)
                    yy = tree_dot(y, y, threads, ma)
                    den = math.sqrt(xx * yy)
                    cov = tree_dot(x, y, threads, ma)
                    lo, hi = probe.binary_interval(n, p, k, h, den, threads)
                    self.assertTrue(lo <= min(1.0, abs(cov / den)) <= hi)
                    if n == 4:
                        self.assertEqual(lo, hi)

    def test_runner_up_supplies_negative_tie(self):
        prev = math.nextafter(0.5, 0.0)
        high = math.nextafter(0.5, 1.0)
        called = []

        def replay(i):
            called.append(i)
            return (prev, -0.5)[i]

        result = probe.public_hits([0.5], [(prev, high), (prev, 0.5)], replay)
        self.assertEqual(result, [True])
        self.assertEqual(called, [0, 1])

    def test_interval_gate_exhaustively(self):
        grid = [-math.inf, 0.0, 0.5, 1.0]
        possible = list(itertools.combinations_with_replacement(grid, 3))
        for a, b in itertools.product(possible, repeat=2):
            intervals = [(a[0], a[2]), (b[0], b[2])]
            scores = (a[1], b[1])
            for q in grid:
                expected = max(scores) >= q
                self.assertEqual(
                    probe.public_hits([q], intervals, scores.__getitem__), [expected]
                )

    def test_nonfinite_and_invalid_certificates(self):
        self.assertEqual(
            probe.public_hits([math.nan, 0.0], [None, None], lambda _: math.inf),
            [True, False],
        )
        for interval in ((0.7, 0.6), (math.nan, 1.0), (-0.5, 0.0), (0, 1.1)):
            with self.assertRaises(ValueError):
                probe.public_hits([0.5], [interval], lambda _: 0.5)
        with self.assertRaises(ValueError):
            probe.public_hits([0.5], [(0.1, 0.7)], lambda _: 0.8)


if __name__ == "__main__":
    unittest.main()
