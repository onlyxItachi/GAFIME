"""Replay the two signed Pearson receipts from a trusted checkout, Python 3.11+.

CPU only. The original oracle uses slower rational FMA on Python 3.11/3.12.
The payload digests identify recorded binaries. Neither binary is loaded here.
"""

from array import array
from collections import Counter
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[2] / "tests/gpu/experiments"
sys.dont_write_bytecode = True
sys.path.insert(0, str(EXPERIMENTS))
import check_signed_counts as counts
import check_signed_pearson as controls
import check_signed_pearson_device as abi


def read(name, digest):
    data = (HERE / name).read_bytes()
    counts.require(sha256(data).hexdigest() == digest, f"{name} SHA-256")
    head, *rows, foot = map(counts.parse, data.splitlines())
    counts.require(foot["verified"] == [r["case"] for r in rows]
                   and foot["payload_sha256"] == head["payload_sha256"], name)
    return head, rows, foot


def identities(dev, lib, archive):
    pins = controls.provenance(archive)
    for header in (dev, lib):
        counts.require(all(header[k] == v for k, v in pins.items())
                       and header["controls_lf_sha256"] == controls.digest(Path(controls.__file__)),
                       "reference provenance")
    counts.require(dev["governing_source"] == lib["source"] == controls.SOURCE
                   and dev["schema"] == "gafime.signed-counts.device.v3"
                   and dev["fused"] and dev["selection"] is None
                   and dev["header"] == dict(sm=89, threads=256, driver=13050, runtime=13050),
                   "standalone identity")
    for key, module in (("runner", counts), ("fixtures", abi), ("oracle", counts.model),
                        ("envelope", counts.lattice)):
        counts.require(dev[key + "_lf_sha256"] == controls.digest(Path(module.__file__)), key)
    info = lib["device"]
    counts.require(lib["schema"] == "gafime.signed-pearson.device.v1"
                   and lib["reference"] == abi.REFERENCE and lib["reference_fma"]
                   and lib["script_sha256"] == dev["fixtures_lf_sha256"]
                   and lib["abi"] == abi.api.ABI_VERSION and lib["seed"] == abi.SEED
                   and lib["backend"] == "cuda" and lib["profile"] == "fp64"
                   and lib["byteorder"] == "little"
                   and lib["threads_from_launch_policy"] == 256 and info["compute"] == [8, 9]
                   and info["driver"] == info["runtime"] == 13050, "ABI identity")


def standalone(rows, footer, expected, archive):
    totals = {k: Counter() for k in ("all", "binary", "multilevel")}
    history = {}
    for (name, reference), row in zip(expected.items(), rows, strict=True):
        dev = row["device"]
        counts.require(counts.check_case(name, dev, *reference) == row, name)
        draws = dev["draws"]
        # Logical cells in the pruned path. The harness also issued full controls.
        full = len(draws) * dev["width"]
        live = len(draws) * dev["live"].bit_count()
        replay = sum(len(d["replay"]) for d in draws)
        counts.require(all(dev["live"] & (1 << i) for d in draws for i in d["replay"]),
                       f"{name} replay outside live set")
        for key in ("all", "binary" if dev["binary"] else "multilevel"):
            totals[key].update(
                cases=1, draws=len(draws), scores=full, live_dots=live, avoided_dots=full - live,
                no_live_cases=int(not live), ambiguous_pairs=row["ambiguous_pairs"],
                replay_scores=replay, avoided_replay_scores=full - replay,
                replay_draws=sum(bool(d["replay"]) for d in draws),
                avoided_replay_draws=sum(not d["replay"] for d in draws),
                oracle_exact_scores=row["oracle_exact_scores"],
                oracle_draw_exact_scores=row["oracle_draw_exact_scores"],
            )
        if name in abi.ARCHIVED_CASES:
            n = dev["n"]
            counts.require((n, len(draws)) == abi.ARCHIVED_CASES[name], name)
            old = controls.check_archived(archive, n, len(draws), reference[0]["observed"],
                                          row["p"], row["counts"])
            if "prefix" in old:
                bits = "".join(str(int(d["hits"][1])) for d in draws)
                counts.require(bits == old["prefix"], f"{name} historical prefix")
            history[name] = dict(n=n, hits=row["counts"], p=row["p"])
    keys = ("scores", "draws", "replay_scores")
    counts.require(footer["verified"] == list(expected) and len(expected) == 30
                   and footer["archive_checked"] == list(history) == list(abi.ARCHIVED_CASES)
                   and all(footer[k] == totals["all"][k] for k in keys),
                   "standalone coverage")
    return totals, history


def little_digest(code, values):
    data = array(code, values)
    counts.require(data.itemsize == 8, "ABI word width")
    if sys.byteorder != "little":
        data.byteswap()
    return sha256(data).hexdigest()


def numeric_abi(rows, expected):
    summary = Counter()
    for spec, row in zip(abi.fixtures(), rows, strict=True):
        name, xs, y, orders, implicit, reports = spec
        # The last feature is the target sentinel, outside the competing family.
        matrix = chain.from_iterable(zip(*xs, y, strict=True))
        counts.require(row["case"] == name and row["rows"] == len(y)
                       and row["features_sha256"] == little_digest("d", matrix)
                       and row["target_sha256"] == little_digest("d", y)
                       and row["offsets_sha256"] == little_digest("Q", chain.from_iterable(orders)),
                       f"{name} ABI inputs")
        observed, trial = abi.control(name, xs, y, orders, reports)
        # Only the ABI control adds a diagnostic lane-drift counterfactual.
        common = {k: v for k, v in trial.items() if k != "counterfactual"}
        counts.require(common == expected[name][0] and trial == row["cpu"], f"{name} CPU")
        hits = [0] * len(trial["ids"])
        prefixes = []
        for j, draw in enumerate(trial["draws"], 1):
            hits = [c + h for c, h in zip(hits, draw["hits"], strict=True)]
            p = [((c + 1) / (j + 1)).hex() for c in hits]
            adjacent = [[abs(float.fromhex(v)).hex(), 1.0.hex(), 0.5.hex()] for v in draw["scores"]]
            prefix = dict(explicit=p, adjacent=adjacent)
            if implicit:
                prefix["implicit"] = p
            if name == "hidden":
                prefix["selected_zero"] = p[:1]
            prefixes.append(prefix)
            summary.update(explicit_prefixes=1, implicit_prefixes=int(implicit),
                           selected_zero_prefixes=int(name == "hidden"),
                           adjacent_pairs=len(adjacent))
        counts.require(row["eager"] == row["graph_requested"]
                       == dict(observed=observed, prefixes=prefixes), f"{name} ABI decisions")
        summary.update(cases=1)
    counts.require(summary["cases"] == 13, "ABI coverage")
    # The collector asserts family and sentinel restoration before the first
    # prefix and after each prefix. These individual scores are absent here.
    checkpoints = summary["cases"] + summary["explicit_prefixes"]
    return dict(per_mode=summary, modes=["eager", "graph_requested"],
                collection_restoration_checkpoints_per_mode=checkpoints)


def main():
    dev, cases, footer = read(
        "results.jsonl", "0bb347a259bccbbb8959a5126b7fb7422442f902ede90643d67dd724eac7afca"
    )
    lib, records, _ = read(
        "records.jsonl", "59b59e06b32ed9675297360c308171da309e763785d98bd837fa004f71f72336"
    )
    archive = abi.checked_sources()
    identities(dev, lib, archive)
    wire, expected = counts.prepare(None, 256)
    counts.require(sha256(wire).hexdigest() == dev["wire_sha256"], "standalone wire")
    totals, history = standalone(cases, footer, expected, archive)
    result = dict(standalone=totals, historical=history, numeric_abi=numeric_abi(records, expected),
                  standalone_payload_sha256=dev["payload_sha256"],
                  abi_payload_sha256=lib["payload_sha256"])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
