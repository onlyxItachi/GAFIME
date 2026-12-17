"""Source assembly and host arithmetic tests. No Apple SDK or device required."""

from bisect import bisect_left, bisect_right
from collections import Counter
from math import inf
from pathlib import Path
import random
import re
import runpy
import struct
import unittest


driver = runpy.run_path(str(Path(__file__).with_name("check_metal_spearman.py")))


def reference(x):
    before, ranks = 0, {}
    for value, size in sorted(Counter(x).items()):
        ranks[value] = 2 * before + size - 1
        before += size
    return [ranks[v] for v in x]


def pairs(width, step):
    for lane in range(64):
        for p in range(lane, width // 2, 64):
            i = p + (p & ~(step - 1))
            yield i, i + step


def block(x):
    n = len(x)
    width = 1 << (n - 1).bit_length()
    keys = x + [inf] * (width - n)
    span = 2
    while span <= width:
        step = span // 2
        while step:
            for i, j in pairs(width, step):
                a, b = keys[i], keys[j]
                swap = a < b if i & span else a > b
                if swap:
                    keys[i], keys[j] = b, a
            step //= 2
        span *= 2
    ranks = []
    for v in x:
        lo = bisect_left(keys, v, 0, n)
        hi = lo + 1
        if hi < n and keys[hi] == v:
            hi = bisect_right(keys, v, hi + 1, n)
        ranks.append(2 * lo + (hi - lo) - 1)
    return ranks


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def lane_sum(values):
    lanes = [0.0] * 64
    for i, value in enumerate(values):
        lanes[i % 64] = f32(lanes[i % 64] + value)
    while len(lanes) > 1:
        half = len(lanes) // 2
        lanes = [f32(lanes[i] + lanes[i + half]) for i in range(half)]
    return lanes[0]


class MetalRank(unittest.TestCase):
    def test_shader_composition_and_interfaces(self):
        shader = driver["SHADER"].read_text()
        source = driver["assemble"](shader, driver["HELPERS"].read_text())
        self.assertTrue(source.startswith(shader))
        names = (
            ("gafime_build_spearman_target_ranks", 3),
            ("gafime_score_spearman", 10),
            ("trial_score_spearman", 10),
            ("trace_score_spearman", 11),
        )
        entries = {}
        for name, count in names:
            prefix = f"kernel void {name}("
            self.assertEqual(source.count(prefix), 1)
            entry = source.split(prefix)[1].split("\n}\n", 1)[0]
            entries[name] = entry
            bindings = re.findall(r"buffer\((\d+)\)", entry)
            self.assertEqual(list(map(int, bindings)), list(range(count)))
        control = entries["gafime_score_spearman"]
        trial = entries["trial_score_spearman"]
        self.assertEqual(control.split(") {")[0], trial.split(") {")[0])
        for name in ("trial_score_spearman", "trace_score_spearman"):
            marker = "        const uint ry_twice ="
            self.assertEqual(control.split(marker)[1], entries[name].split(marker)[1])

    def test_missing_and_ambiguous_splices_stop_assembly(self):
        shader = driver["SHADER"].read_text()
        for key in ("NATIVE", "ACCUMULATORS", "CACHED", "TWICE"):
            tag = driver[key]
            for replacement in ("", tag * 2):
                with self.subTest(key=key, replacement=replacement):
                    with self.assertRaises(ValueError):
                        driver["assemble"](shader.replace(tag, replacement), "")

    def test_every_network_pass_has_disjoint_writers(self):
        for width in (512, 1024, 2048, 4096):
            step = width // 2
            while step:
                owners = list(pairs(width, step))
                self.assertTrue(all(i ^ step == j for i, j in owners))
                self.assertEqual(
                    sorted(i for pair in owners for i in pair), list(range(width))
                )
                step //= 2

    def test_raw_ranks_at_padding_boundaries(self):
        rng = random.Random(127)
        edge = (-(2.0**127), -0.0, 0.0, 1.0, 1 + 2.0**-23, 2.0**127)
        for n in (512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096):
            x = list(map(float, range(n)))
            rng.shuffle(x)
            for values in (
                x,
                [edge[i % 6] for i in range(n)],
                [-0.0, 0.0] * (n // 2) + [0.0] * (n % 2),
            ):
                self.assertEqual(block(values), reference(values))

    def test_centering_changes_an_fp32_covariance_argument(self):
        # Same ascending feature and tied target as the ordinary 512-row fixture.
        n = 512
        tx = reference(range(n))
        ty = reference([i % 3 for i in range(n)])
        x, y = ([v * 0.5 for v in t] for t in (tx, ty))
        sxy = lane_sum(f32(a * b) for a, b in zip(x, y))
        original = f32(f32(n * sxy) - f32(lane_sum(x) * lane_sum(y)))
        centered = lane_sum(f32((a - 511) * (b - 511)) for a, b in zip(tx, ty))
        self.assertEqual(
            (original, f32(n * 0.25 * centered)), (7_485_440.0, 7_485_696.0)
        )


if __name__ == "__main__":
    unittest.main()
