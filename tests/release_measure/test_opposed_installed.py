"""Offline decision and receipt checks for the installed Spearman controls."""

from pathlib import Path
import runpy
import unittest

STUDY = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-opposed-installed"
R = runpy.run_path(str(STUDY / "replay.py"))


class OpposedInstalled(unittest.TestCase):
    def setUp(self):
        self.data = R["archive"](STUDY / "workers.json.xz", R["PACKET"])
        self.job = self.data["jobs"]["mixed"]
        self.worker = self.job["workers"]["E"]
        self.record = self.worker["record"]

    def reject(self, reason):
        self.worker["normalized_sha256"] = R["normalized"](self.record)
        with self.assertRaisesRegex(ValueError, reason):
            R["verify"](self.data)

    def test_decisions(self):
        results = R["verify"](self.data)
        for case, hits in [("strict", [0]), ("tie", [0]), ("positive", [])]:
            self.assertEqual(
                results[case],
                dict(exact=hits, replay=hits, p=(1 + len(hits)) / 21, signal=not hits),
            )

    def test_lost_inclusive_tie(self):
        for api in ("eager", "compiled"):
            self.record["cases"]["tie"][api].update(p=(1 / 21).hex(), signal=True)
        self.reject("installed decision")

    def test_positive(self):
        self.record["cases"]["positive"]["compiled"]["signal"] = False
        self.reject("installed decision")

    def test_changed_opposed_score(self):
        self.record["cases"]["strict"]["rows"][1]["scores"][1] = "-0x1.fffffffff2ff7p-1"
        self.reject("historical score")

    def test_other_draw_hit(self):
        row = self.record["cases"]["positive"]["rows"][2]
        row["cross"][0], row["scores"][0] = R["Y"], (1.0).hex()
        self.reject("hit set")

    def test_fixture_source(self):
        self.data["fixture"] += " "
        self.reject("fixture source")

    def test_guard(self):
        self.job["guard"]["rc"] = 1
        self.reject("guard")

    def test_bytes(self):
        self.record["env"]["extension"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "normalized worker"):
            R["verify"](self.data)
        self.reject("installed bytes")


if __name__ == "__main__":
    unittest.main()
