"""Run python3 -IBS checks.py alongside verify.py and installed.jsonl.xz."""

import json
import lzma
from pathlib import Path
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
AUDIT = runpy.run_path(str(ROOT / "verify.py"))
ARCHIVE = ROOT / "installed.jsonl.xz"
MANIFEST = "a80db690e30fdcd696315b9af3ee4dbb822f35ed10b8820974ff508a413e2af8"


class ReceiptChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = AUDIT["unpack"](ARCHIVE, "q84", MANIFEST)
        AUDIT["verify"](cls.records, "q84")

    def reject_edit(self, edit, reason, arms=("off", "on")):
        # Repack and rehash so a semantic test cannot pass on an integrity failure.
        records = self.records.copy()
        for arm in arms:
            name = f"q84-{arm}-family-mixed.json"
            record = json.loads(records[name])
            edit(record)
            records[name] = AUDIT["encode"](record) + b"\n"
        digest = AUDIT["manifest"](records)
        self.assertNotEqual(digest, MANIFEST)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "modified.xz"
            path.write_bytes(lzma.compress(b"".join(records.values()), preset=0))
            loaded = AUDIT["unpack"](path, "q84", digest)
            with self.assertRaises(ValueError) as caught:
                AUDIT["verify"](loaded, "q84")
            self.assertEqual(str(caught.exception), reason)

    def test_wrong_decision_in_both_arms(self):
        self.reject_edit(flip_signal, "decision")

    def test_one_sided_edit(self):
        self.reject_edit(flip_signal, "family-mixed.json on", arms=("on",))

    def test_strict_instead_of_inclusive_ties(self):
        def strict(record):
            for report in constant_reports(record):
                report["tested"][0][2][0] = 0.25  # Three tied draws give 1.0 under >=.
        self.reject_edit(strict, "inclusive maxT or tested subset")

    def test_reused_control_library(self):
        def mispair(record):
            record["pins"]["on"]["lib"] = record["pins"]["off"]["lib"]
        self.reject_edit(mispair, "family-mixed.json provenance")

    def test_wrong_manifest(self):
        with self.assertRaisesRegex(ValueError, "^receipt manifest$"):
            AUDIT["unpack"](ARCHIVE, "q84", "0" * 64)

    def test_trailing_empty_xz_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "extra.xz"
            path.write_bytes(ARCHIVE.read_bytes() + lzma.compress(b"", preset=0))
            with self.assertRaisesRegex(ValueError, "single complete bounded XZ stream"):
                AUDIT["unpack"](path, "q84", MANIFEST)


def constant_reports(record):
    # Change direct and graph together. Only the original target is constant.
    for case in record["cases"]:
        if case["config"]["pattern"] == "constant":
            yield case["proof"][0]["actual"]


def flip_signal(record):
    for report in constant_reports(record):
        report["decision"]["signal_detected"] = True


if __name__ == "__main__":
    unittest.main()
