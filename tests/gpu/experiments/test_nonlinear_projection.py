"""Small host probes for the nonlinear projection clock, with no native package."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

import time_nonlinear_projection as clock


class NonlinearClock(unittest.TestCase):
    def test_exact_square_and_rejection_oracles(self):
        for precision in ("fp32", "mixed", "fp64"):
            for keep in (48, 47, 4):
                x, y, accepted, rejected = clock.fixture(257, precision, keep)
                self.assertEqual(x.itemsize, 8 if precision == "fp64" else 4)
                self.assertEqual(x.nbytes, 257 * 48 * x.itemsize)
                self.assertEqual(len(accepted), keep)
                self.assertEqual(
                    set(accepted) | {i for i, _ in rejected}, set(range(48))
                )
                self.assertEqual(
                    rejected, tuple((i, i) for i in range(48) if i not in accepted)
                )
                self.assertEqual(
                    np.flatnonzero(x == 0).tolist(), [49 * i for i in range(48)]
                )
                self.assertEqual(
                    np.flatnonzero(np.signbit(x.diagonal())).tolist(),
                    list(range(1, 48, 2)),
                )
                self.assertEqual(x[:, 0].sum(), 0)
                np.testing.assert_array_equal(y * 16384, x[:, 0] ** 2)

                def independent(i):
                    # Python integer products, including signed zero squaring.
                    return np.asarray(
                        [int(v) ** 2 for v in x[:, i]], dtype=x.dtype
                    ).tobytes()

                clock.readback(x, accepted, independent)
                with self.assertRaisesRegex(ValueError, "wrong projected bytes"):
                    clock.readback(x, accepted, lambda i: independent(i)[:-1])

    def test_fit_is_distinct_even_for_zero_mean(self):
        args = SimpleNamespace(precision="mixed", backend="cuda", centered=True)
        fit = SimpleNamespace(
            recipe="square",
            precision="mixed",
            means=(0.0,),
            to_json=lambda: repr(fit.means),
        )
        result = SimpleNamespace(
            projection_backend="cuda",
            fitted=(fit,),
            declaration_indices=(0,),
            rejected=((1, 1),),
        )

        def check():
            return clock.check_fit(result, ("square", "inverse"), (0,), ((1, 1),), args)

        centered = check()
        fit.means = (-0.0,)
        with self.assertRaisesRegex(ValueError, "zero sign"):
            check()
        fit.means = (None,)
        with self.assertRaisesRegex(ValueError, "wrong fitted mean"):
            check()
        args.centered = False
        self.assertNotEqual(check(), centered)
        result.rejected = ((1, 0),)
        with self.assertRaisesRegex(ValueError, "wrong bindings"):
            check()

    def test_pair_requires_known_artifacts_and_balanced_order(self):
        hashes = dict.fromkeys(
            "payload x y workload projected report fitted".split(), "1" * 64
        )
        timer = dict(cpu_ns=2, wall_ns=3)
        rows = [
            dict(index=i, phase=p, compile=timer, analyze=timer)
            for i, p in enumerate(["first", "warmup", "sample"])
        ]
        common = dict(
            **hashes,
            runner=clock.file_hash(clock.HERE),
            backend="cuda",
            precision="mixed",
            rows=257,
            width=48,
            keep=48,
            centered=False,
            samples=1,
            projection_bytes=257 * 48 * 4,
            accepted_bytes=257 * 48 * 4,
            accepted=list(range(48)),
            rejected=[],
            python="3.15",
            numpy="2",
            cpu=[2, 3],
            rayon="2",
            trials=rows,
            peak_kib=dict(setup=1, first_compile=2, pre_oracle=3, total=4),
        )
        for block, order in [(1, ["control", "change"]), (2, ["change", "control"])]:

            def arm(name, digit):
                pos = order.index(name) + 1
                return dict(
                    **common,
                    arm=name,
                    source=digit * 40,
                    tree=digit * 40,
                    receipt=digit * 64,
                    wheel=digit * 64,
                    native=digit * 64,
                    block=block,
                    planned_order=order,
                    position=pos,
                    start_unix_ns=pos * 10,
                    end_unix_ns=pos * 10 + 1,
                )

            a, b = arm("control", "a"), arm("change", "b")
            pins = ("a" * 40, "b" * 40, "1" * 64)
            clock.verify_pair(a, b, *pins)
            for key, value in [
                ("start_unix_ns", a["start_unix_ns"]),
                ("native", a["native"]),
                ("payload", "2" * 64),
                ("projected", "0" * 64),
                ("fitted", "0" * 64),
                ("source", "c" * 40),
                ("receipt", "broken"),
                ("accepted_bytes", 0),
                ("planned_order", order[::-1]),
                ("trials", rows[1:]),
            ]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    clock.verify_pair(a, b | {key: value}, *pins)
            wrong = deepcopy(a)
            wrong["trials"][1]["phase"] = "sample"
            with self.assertRaisesRegex(ValueError, "wrong phase"):
                clock.verify_pair(wrong, b, *pins)
            with self.assertRaisesRegex(ValueError, "payload or runner"):
                clock.verify_pair(a, b, *pins[:2], "9" * 64)


if __name__ == "__main__":
    unittest.main()
