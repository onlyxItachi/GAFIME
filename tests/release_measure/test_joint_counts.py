"""Offline replay and mutation checks for the standalone fixed-width MI pilot."""

from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
STUDY = runpy.run_path(str(ROOT / "docs/evidence/v1.1-joint-counts/replay.py"))


class JointCounts(unittest.TestCase):
    def setUp(self):
        self.data = STUDY["load"]()
        self.files = self.data["files"]
        self.guards = self.data["guards"]

    def test_paired_results(self):
        result = STUDY["replay"](self.data, cells=True)
        self.assertEqual(
            (result["cases"], result["triples"], result["intervals"]),
            (245, 5880, 17640),
        )
        groups = {(r["group"], r["meets_bound"]): r for r in result["summary"]}
        self.assertEqual(len(groups), 8)
        for group, meets, count, all_four, losses, minimum in (
            ("fp32+mixed", True, 107, 107, 0, 1.08766),
            ("fp32+mixed", False, 16, 10, 6, 0.80295),
            ("fp64", True, 43, 29, 9, 0.91961),
            ("fp64", False, 3, 0, 2, 0.93144),
            ("labels", False, 10, 5, 5, 0.81096),
            ("counts", False, 10, 4, 5, 0.27504),
        ):
            row = groups[group, meets]
            ratio = row["comparisons"]["B/C"]
            self.assertEqual(row["cases"], count)
            self.assertEqual(ratio["favor_denominator_all_four"], all_four)
            self.assertEqual(ratio["below_one"], losses)
            self.assertAlmostEqual(ratio["minimum"], minimum, places=5)
        ratios = groups["fp32+mixed", True]["comparisons"]
        self.assertEqual(ratios["B/C"]["trial_wins"], 2564)
        self.assertEqual(ratios["A/C"]["favor_denominator_all_four"], 107)
        self.assertAlmostEqual(ratios["B/C"]["median"], 1.27182, places=5)
        self.assertAlmostEqual(ratios["A/C"]["median"], 1.29418, places=5)
        thin = [r for r in result["cells"] if r["pattern"] == "thin"]
        self.assertEqual(len(thin), 9)
        self.assertTrue(all(not r["meets_bound"] for r in thin))
        self.assertEqual({r["pairs"] for r in thin}, {121, 122, 964})

    def test_post_hoc_rule_uses_pairs_and_both_floors(self):
        for b, bound in ((2, 512), (8, 512), (96, 73728)):
            for pairs in (bound - 1, bound):
                row = STUDY["summarize"](
                    ("scan", "mixed", 131077, b, "thin"),
                    (pairs, 1, pairs, 0, "0" * 16),
                    [[(3, 2, 1)] * 6] * 4,
                )
                self.assertEqual(row["meets_bound"], pairs == bound)

    def test_source_and_build_identity(self):
        for name, message in (
            ("source", "source identity"),
            ("main_simd.rs", "source identity"),
            ("study.rs", "study.rs"),
            ("required", "build manifest"),
            ("base.rs", "duplicate generated"),
            ("extra", "file inventory"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                files = {**self.files, name: self.files.get(name, "") + " "}
                STUDY["verify"]({**self.data, "files": files})
        self.files["main_precision.rs"] = self.files["main_precision.rs"].replace(
            "hist_y[y_bin] += 1;", "hist_y[y_bin] += 2;"
        )
        with self.assertRaisesRegex(ValueError, "marginal increments"):
            STUDY["generate"](self.files)

    def test_guard_and_receipt_identity(self):
        for key, value in (
            ("rc", 1),
            ("step", "3"),
            ("elapsed", 10.0),
            ("start", self.guards[0]["start"]),
            ("reason", "budget"),
        ):
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "guard stamp"),
            ):
                guards = [*self.guards]
                guards[2] = {**guards[2], key: value}
                STUDY["verify"]({**self.data, "guards": guards})
        name = "process1.csv"
        self.files[name] = self.files[name].replace("105610", "105611", 1)
        with self.assertRaisesRegex(ValueError, "CSV digest"):
            STUDY["verify"](self.data)
        self.files[name + ".sha256"] = (
            STUDY["sha"](self.files[name]) + "  " + name + "\n"
        )
        with self.assertRaisesRegex(ValueError, "guard output"):
            STUDY["verify"](self.data)

    def test_trials_without_receipt_checks(self):
        def reject(name, body, why):
            with self.subTest(reason=why), self.assertRaisesRegex(ValueError, why):
                STUDY["trials"]({**self.files, name: body}, self.guards)

        name = "processcheck.csv"
        reject(name, self.files[name].replace("15550", "15549"), "native preflight")
        name = "process1.csv"
        raw = self.files[name]
        reject(name, raw + raw.splitlines()[1] + "\n", "CSV shape")
        for index, column, value, message in (
            (1, 1, "1", "case order"),
            (1, 7, "false", "density"),
            (1, 8, "131076", "retained pairs"),
            (1, 9, "5", "occupancy"),
            (1, 11, "49", "scratch capacity"),
            (1, 12, "0000000000020004", "integer total"),
            (1, 13, "1", "trial schedule"),
            (1, 14, "2", "trial schedule"),
            (1, 15, "012", "trial schedule"),
            (1, 16, "0", "nonpositive clock"),
            (1, 18, "2000000000", "guard clock"),
            (7, 10, "35810", "paired population"),
            (7, 12, "7ff8000000000000", "normalized score"),
            (13, 12, "0000000000000000", "score parity"),
        ):
            lines = raw.splitlines()
            fields = lines[index].split(",")
            fields[column] = value
            lines[index] = ",".join(fields)
            reject(name, "\n".join(lines) + "\n", message)

    def test_recovery_is_exclusive(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "pilot"
            STUDY["replay"](self.data, extract=out)
            self.assertEqual(len(list(out.iterdir())), 25)
            for filename, text in STUDY["verify"](self.data).items():
                self.assertEqual((out / filename).read_bytes(), text.encode())
            with self.assertRaises(FileExistsError):
                STUDY["replay"](self.data, extract=out)


if __name__ == "__main__":
    unittest.main()
