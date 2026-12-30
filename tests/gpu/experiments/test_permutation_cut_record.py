"""Replay paired ABI receipts and check a division-preserving integer alternative."""

from __future__ import annotations

import json
import math
import runpy
import unittest
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[2] / "docs" / "evidence" / "v1.1-pearson-cut-abi"
DRIVER = HERE / "check_permutation_cut.py"
probe = SimpleNamespace(**runpy.run_path(str(DRIVER)))
model = probe.model
IDENTITIES = {
    "cuda": (
        "abbb899741a673848fb392d945ea1059239672e1d6a2f10715f6211ed309fd86",
        "45fc45ec8b5d72f04cfff9367deb87eacb86c8d5801c2af8015d9533448854ac",
    ),
    "rocm": (
        "2d52c0024e6489c1466c76fc74cabc14efb6a807d748d40d5e96c7f7d1ffe7e6",
        "aefdafe7f564e3f41a0d6efe00333d767ac0339fb6f1f7d462a8ec0d43c2da86",
    ),
}


def load(backend):
    raw = (RECORDS / (backend + ".json")).read_bytes()
    if sha256(raw).hexdigest() != IDENTITIES[backend][0]:
        raise ValueError("unexpected receipt digest")
    return json.loads(raw)


class DeviceReceipts(unittest.TestCase):
    def test_signed_scores_and_all_prefixes(self):
        baseline = None
        for name, (_, payload) in IDENTITIES.items():
            record = load(name)
            actual = record.pop("fixtures")
            self.assertEqual(
                record,
                dict(
                    schema=3,
                    backend=name,
                    profile="fp64",
                    seed=201,
                    device=0,
                    api_sha256="dc1d39259d740601aa8a09488adb9b221ce6b1e5076e93f4f660745ddaf4a053",
                    script_sha256=probe.digest(DRIVER),
                    payload_sha256=payload,
                    model_sha256=probe.digest(probe.MODEL),
                    oracle_sha256=model.SHA256,
                ),
            )
            self.assertEqual(set(actual), {"ideal_tie", "false_hit", "false_miss"})
            for fixture, data in actual.items():
                probe.check_record(fixture, data)
                self.assertEqual(len(data["cases"]), 25)
                width = len(data["observed"])
                expected = [[0]] if width == 1 else [[0, 1], [0], [1], [1, 0]]
                for case in data["cases"]:
                    self.assertEqual([r["ids"] for r in case["reports"]], expected)
            if baseline is not None:
                self.assertEqual(actual, baseline)
            baseline = actual

    def test_trivial_scorer_is_rejected(self):
        data = load("cuda")["fixtures"]["false_miss"]
        data["observed"] = [(0.0).hex()]
        data["nulls"] = [data["observed"]] * 25
        with self.assertRaisesRegex(ValueError, "observed words"):
            probe.check_record("false_miss", data)

    def test_hidden_competitor_is_decisive(self):
        data = load("rocm")["fixtures"]["ideal_tie"]
        case = data["cases"][19]
        row = case["reports"][2]
        threshold = abs(float.fromhex(data["observed"][1]))
        subset_hits = sum(
            abs(float.fromhex(s[1])) >= threshold for s in data["nulls"][:20]
        )
        self.assertEqual(
            (row["ids"], case["replay_hits"][1], subset_hits), ([1], 16, 9)
        )
        row["p"] = [((subset_hits + 1) / 21).hex()]
        with self.assertRaisesRegex(ValueError, "prefix p"):
            probe.check_record("ideal_tie", data)

    def test_one_bit_and_missing_draw_are_rejected(self):
        data = load("cuda")["fixtures"]["false_hit"]
        word = data["nulls"][0][1]
        data["nulls"][0][1] = math.nextafter(float.fromhex(word), 0.0).hex()
        with self.assertRaisesRegex(ValueError, "null words"):
            probe.check_record("false_hit", data)
        data["nulls"][0][1] = word
        data["cases"].pop()
        with self.assertRaises(ValueError):
            probe.check_record("false_hit", data)


def integer_probe(n, d, q):
    """Fixture shortcut for validated binary supports and positive thresholds."""
    if not (0.5 <= d <= n / 4 and 2**-500 <= q <= 1):
        raise ValueError("expected binary Pearson domain")
    s = n * d
    b = int(q * s)
    return b + int(b / s < q)


class IntegerEdge(unittest.TestCase):
    def test_rounded_product_and_direct_division(self):
        count = 0
        for power in range(5, 17):
            n = 1 << power
            for x, y in (
                (1, 1),
                (n // 2, n // 2),
                (n // 2 - 1, n // 2 - 10),
                (1, n - 1),
                (7, 1),
                (n // 4, 3),
            ):
                d = model.denominator(n, x, y)
                for h in {max(0, x + y - n), min(x, y), x * y // n}:
                    a = abs(n * h - x * y)
                    score = (a / n) / d
                    for q in {
                        math.nextafter(score, 0.0),
                        score,
                        math.nextafter(score, math.inf),
                        2**-500,
                        1.0,
                    }:
                        if not 2**-500 <= q <= 1:
                            continue
                        mid = (Fraction(q) + Fraction(math.nextafter(q, 0.0))) / 2
                        expected = math.floor(mid * Fraction(d) * n) + 1
                        self.assertEqual(integer_probe(n, d, q), expected)
                        self.assertEqual(a >= expected, score >= q)
                        count += 1
        self.assertGreater(count, 500)


if __name__ == "__main__":
    unittest.main()
