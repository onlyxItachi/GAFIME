"""Offline checks of the captured adaptive Pearson significance study."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-adaptive-shuffle"
R = runpy.run_path(str(ROOT / "replay.py"))


class AdaptiveShuffleStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = R["load"]()
        cls.results = R["verify"](cls.data)

    def test_complete_schedule(self):
        runs = [r for g in self.data["groups"] for r in g["runs"]]
        rows = [json.loads(line) for r in runs for line in r["stdout"].splitlines()]
        self.assertEqual(
            (len(runs), len(rows), sum(len(r["cpu_ns"]) for r in rows)), (60, 708, 4428)
        )
        self.assertEqual(len(self.results), 24)
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for line in R["table"](self.results):
            self.assertIn(line, text)

    def test_frozen_and_reset_controls_are_detectable(self):
        for core, p in [(True, 23 / 32), (False, 22 / 32)]:
            for variant, want in [
                ("recorded", p),
                ("frozen", 21 / 32),
                ("reset", 21 / 32),
            ]:
                (_, tested), _ = R["oracle"](32768, core, "mixed", 31, variant)
                self.assertEqual(tested[0], ("interaction:14", (10861,), want))
            # At the cap no unary shuffle was consumed.
            self.assertEqual(R["study"](32, core), R["study"](32, core, "reset"))

    def test_cuda_one_draw_adverse_control(self):
        raw = {}
        for group in self.data["groups"]:
            if (group["mode"], group["backend"]) == ("timed", "cuda"):
                for run in group["runs"]:
                    rows = map(json.loads, run["stdout"].splitlines())
                    (cell,) = (
                        r
                        for r in rows
                        if r["width"] == 32768 and r["permutations"] == 1
                    )
                    raw[run["slot"]] = median(cell["analyze_ns"])
        ratios = [raw[f"{i}A"] / raw[f"{i}B"] for i in range(8)]
        (result,) = (
            r
            for r in self.results
            if (r["backend"], r["width"], r["p"]) == ("cuda", 32768, 1)
        )
        self.assertEqual(result["warm_ns"]["paired_A_over_B"], median(ratios))
        self.assertEqual(result["warm_ns"]["B_lower"], 1)

    def test_integrity_and_assignment(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "changed.xz"
            p.write_bytes((ROOT / "records.json.xz").read_bytes() + b"\x00" * 4)
            with self.assertRaisesRegex(ValueError, "archive digest"):
                R["load"](p)
        for message, mutate in [
            ("phase order", lambda g: g.pop()),
            ("pair order", lambda g: g[0]["runs"].reverse()),
            ("worker receipt", lambda g: g[0]["runs"][0].update(stdout="")),
            ("process order", lambda g: g[0]["runs"][1].update(begin_ns=0)),
            ("phase failure", lambda g: g[0].update(exit_code=1)),
        ]:
            with self.subTest(message=message):
                data = deepcopy(self.data)
                mutate(data["groups"])
                with self.assertRaisesRegex(ValueError, message):
                    R["verify"](data)

    def test_rehashed_tampering(self):
        for message, mutate in [
            ("cell order", lambda row: row.update(width=32)),
            ("identity", lambda row: row.update(seed=7)),
            ("identity", lambda row: row.update(wheel="0" * 64)),
            ("identity", lambda row: row.update(payload="0" * 64)),
            ("fixture digest", lambda row: row.update(inputs="0" * 64)),
            ("adaptive maxima", lambda row: row["oracle_maxima_times_64"].pop()),
            ("report oracle", lambda row: row.update(output="0" * 64)),
            ("repeat count", lambda row: row["cpu_ns"].pop()),
            ("clock or RSS", lambda row: row.update(rss=True)),
            ("capture digest", lambda row: row.update(first_ns=1)),
        ]:
            with self.subTest(message=message):
                data = deepcopy(self.data)
                run = data["groups"][1]["runs"][0]
                rows = list(map(json.loads, run["stdout"].splitlines()))
                mutate(rows[1])
                run["stdout"] = "".join(json.dumps(r) + "\n" for r in rows)
                run["sha256"] = sha256(run["stdout"].encode()).hexdigest()
                with self.assertRaisesRegex(ValueError, message):
                    R["verify"](data)
