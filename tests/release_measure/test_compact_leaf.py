"""Offline checks for the historical compact-rank leaf experiment."""

from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

API = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / "docs/evidence/v1.1-compact-leaf/replay.py"
    )
)


class CompactLeafEvidence(unittest.TestCase):
    def setUp(self):
        self.data = API["load"]()
        self.run = self.data["D3"]
        self.files = self.run["files"]

    def test_all_spans_and_losses(self):
        result = API["replay"](self.data, regenerate_cases=[0, 1, 4, 6])
        self.assertEqual(result["spans"], 10240)
        self.assertEqual(len(result["cases"]), 20)
        self.assertEqual(result["regenerated"], [0, 1, 4, 6])
        for key, wins, favorable in [
            ("Heap/Auto8", 160, 20),
            ("Typed/Auto8", 92, 12),
            ("Typed/Auto4", 69, 9),
            ("Heap/Tile1024", 134, 17),
        ]:
            values = [r["paired"][key] for r in result["cases"]]
            self.assertEqual(sum(v["wins"] for v in values), wins)
            self.assertEqual(sum(v["median"] > 1 for v in values), favorable)
        first, last = [result["cases"][i]["paired"]["Typed/Auto8"] for i in (0, -1)]
        self.assertAlmostEqual(first["median"], 0.601506, places=6)
        self.assertAlmostEqual(last["median"], 1.370859, places=6)

    def test_inputs_and_listing(self):
        for version in ("D1", "D3"):
            run = self.data[version]
            for name in (
                "source",
                "compiler",
                "placement",
                "scan.rs",
                "run.sh",
                "simd/covariance_f64.rs",
                "required",
            ):
                with self.subTest(version=version, name=name):
                    files = dict(run["files"])
                    files[name] += " "
                    with self.assertRaises(ValueError):
                        API["inputs"]({**run, "files": files}, version)
        blocks = self.data["assembly"]
        block = blocks["Auto8"]
        block["loop"] = block["loop"].replace("vmulpd", "vmulps", 1)
        with self.assertRaisesRegex(ValueError, "vmulpd"):
            API["assembly"](blocks)

    def test_failed_prefix_and_control_receipts(self):
        failed = self.data["D1"]
        bad = failed["receipts"]["check"]
        self.assertEqual(bad["guard"]["rc"], 101)
        bad["output"] = bad["output"].replace("0..1 of 2", "0..2 of 2")
        with self.assertRaisesRegex(ValueError, "failed prefix"):
            API["receipts"](failed, "D1")
        self.files["controls.txt"] = ""
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            API["receipts"](self.run, "D3")

    def test_clocks_and_schedule_independent_of_csv_hash(self):
        limits = API["receipts"](self.run, "D3")
        name = "process1.csv"
        for before, after, reason in [
            ("Avx512,0,0,Typed", "Avx512,0,0,Heap", "schedule"),
            ("33826,33826", "33826,33825", "workload"),
            ("18.371667", "18.371666", "clock"),
            ("3feff39a80890a8a", "3feff39a80890a8b", "moments"),
            ("50134b8476ee988a", "50134b8476ee988b", "checksum"),
        ]:
            with self.subTest(edit=before):
                files = {**self.files, name: self.files[name].replace(before, after, 1)}
                with self.assertRaisesRegex(ValueError, reason):
                    API["trials"](files, limits)
        with self.assertRaisesRegex(ValueError, "envelope"):
            API["trials"](self.files, {**limits, 1: 1})
        self.files["process8.csv"] += " "
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            API["receipts"](self.run, "D3")

    def test_reject_consistent_but_incorrect_reference(self):
        fields = self.files["process1.csv"].splitlines()[1].split(",")
        wrong = tuple(fields[-5:-1] + ["0" * 16])
        with self.assertRaisesRegex(ValueError, "hot checksum"):
            API["check_reference"](0, wrong)
        with self.assertRaisesRegex(ValueError, "fixture"):
            API["regenerate"](0, wrong)

    def test_report_reconstruction(self):
        self.run["receipts"]["report"]["output"] += " "
        with self.assertRaisesRegex(ValueError, "original timing report"):
            API["replay"](self.data)

    def test_extract_preserves_original_bytes_without_executables(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "restored"
            API["extract"](self.data, dest)
            for version in ("D1", "D3"):
                root = dest / version
                manifest = API["inputs"](self.data[version], version)["files"]
                self.assertEqual(
                    API["digest"]((root / "study.rs").read_bytes().decode()),
                    manifest["study.rs"],
                )
                for name in ("scan", "scan.s"):
                    self.assertFalse((root / name).exists())
            with self.assertRaises(FileExistsError):
                API["extract"](self.data, dest)


if __name__ == "__main__":
    unittest.main()
