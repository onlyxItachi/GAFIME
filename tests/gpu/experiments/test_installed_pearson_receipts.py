"""Replay archived measurements without assuming the local machine has a GPU."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from permutation_pearson_oracle import order
from replay_pearson_routes import verify

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2] / "docs/evidence/v1.1-pearson-ties"
RUNNER = HERE / "check_installed_pearson_ties.py"


class DecisionReceipts(unittest.TestCase):
    def test_identity_draws_still_count(self):
        for cuda, expected in ((False, [1, 17]), (True, [22])):
            draws = [list(order(4, j, cuda_native=cuda)) for j in range(25)]
            self.assertEqual(
                [j for j, p in enumerate(draws) if p == list(range(4))], expected
            )

    def test_exact_receipts(self):
        inventory = json.loads((ARCHIVE / "artifacts.json").read_text())
        # Local cross-version pilot receipts are hash-only. Replay every
        # retained hosted build and bind it to the correct source and ABI.
        bundles = [item for item in inventory if "run" in item]
        self.assertEqual(
            [bundle["run"] for bundle in bundles], [47692971776, 49924855634]
        )
        for group, bundle in zip(("prev", "main"), bundles, strict=True):
            for backend in ("core", "cuda", "rocm"):
                receipt = ARCHIVE / f"{group}-{backend}.json"
                digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
                self.assertEqual(digest, bundle["receipts"][backend])
                data = json.loads(receipt.read_text())
                self.assertEqual(data["source"], bundle["source"])
                self.assertEqual(data["backend"], backend)
                self.assertEqual(
                    "cp" + "".join(data["python"].split(".")[:2]), bundle["interpreter"]
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    verify(receipt, RUNNER)

    def test_mutations_rejected(self):
        text = (ARCHIVE / "prev-cuda.json").read_text()
        with (
            tempfile.TemporaryDirectory() as temp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            receipt = Path(temp) / "altered.json"
            for mutation in ("abi", "library", "runner", "row", "prefix", "hits"):
                data = json.loads(text)
                rows = data["records"]
                if mutation == "abi":
                    data["python"] = "3.15.0"
                elif mutation == "library":
                    del data["libraries"]["libgafime_cuda.so"]
                elif mutation == "runner":
                    data["runner"] = "0" * 64
                elif mutation == "row":
                    rows.pop()
                elif mutation == "prefix":
                    r = next(x for x in rows if x["draws"] == 25)
                    r["prefix"] = str(1 - int(r["prefix"][0])) + r["prefix"][1:]
                else:
                    rows[0]["observed"]["hits"] += 1
                receipt.write_text(json.dumps(data))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    verify(receipt, RUNNER)
