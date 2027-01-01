"""Export a pinned tree and inject test-only counters. Never invokes Cargo."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp

KIT = Path(__file__).resolve().parent
PINS = {
    "c96a": ("56998d4822563cb624663863cabf97be9c72c5b3", "898f410394f0a5565849fb0da1fcc6fc34af111e"),
    "p97a": ("9ce38d1bc374e186951bc0bd5850177844e2d204", "af85062aa64cffb732c82f56eaf6c38a03964947"),
}
BITS = {s: 1 << i for i, s in enumerate(
    "build shortcut replay publish rank_use rank_local joint_use joint_local zero_proof empty_proof".split())}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(data):
    return sha256(data).hexdigest()


def inject(src):
    """Every anchor must match exactly once, in both revisions."""
    before, after = {}, {}

    def patch(path, edits):
        file = src / path
        data = file.read_bytes()
        before[path] = sha(data)
        text = data.decode()
        for anchor, code in edits:
            require(text.count(anchor) == 1, (path, anchor))
            text = text.replace(anchor, code)
        file.write_bytes(text.encode())
        after[path] = sha(file.read_bytes())

    def hit(key):
        return f"#[cfg(test)] crate::significance::pool98::hit({BITS[key]});"

    def prior(anchor, key):
        return anchor, hit(key) + "\n" + anchor

    pair = """#[cfg(test)]
        let _p98 = {
            let b = self.order.budget;
            let warm = key.and_then(|k| self.order.unary?.signal_slot(k, b))
                .map(|(slot, _)| slot.get().is_some());
            crate::significance::pool98::pair(combo, b.pair_slots, &b.planned_columns, warm)
        };
        """
    branch = "if let Some(axis) = key\n            .filter(|_| self.pair_order_only)"
    build = "build_precision_interaction_f32_into(matrix, combo, narrow)?;"
    init = "match slot.get_or_init(|| {\n            if compact {"
    patch("kernels/precision/draw.rs", [
        (branch, pair + branch),
        (build, build + "\n" + hit("build")),
        prior("return score_empty_pairs(", "shortcut"),
        prior("        Some(())\n    }\n\n    fn score_combo", "replay"),
        (init, init.replace("if compact", hit("publish") + "\n            if compact")),
    ])
    zero = "zero.then_some(ProductShortcut::ZeroOnFiniteRows)"
    joint = "let (x_bins, x_count, x_ranks) = cached_x.unwrap_or_else(|| {"
    patch("kernels/precision.rs", [
        prior("return Some(ProductShortcut::Empty);", "empty_proof"),
        (zero, "if zero { " + hit("zero_proof") + " }\n    " + zero),
        prior("return x_ranks.correlation(y_ranks);", "rank_use"),
        prior("let x_ranks = rank_axis::<_, R>(x, &mut order);", "rank_local"),
        (joint, "if cached_x.is_some() { " + hit("joint_use") + " }\n    " + joint + "\n" + hit("joint_local")),
    ])
    begin = ('"mixed precision significance maxT width does not match metrics",\n'
             '        |permutation| {\n            let seed = permutation_seed(params.random_seed, permutation);')
    end = "    Ok(maxima)\n}\n\nfn adaptive_precision_maxima_f64("
    patch("significance.rs", [
        ("mod bootstrap_order;", "mod bootstrap_order;\n#[cfg(test)] pub(crate) mod pool98;"),
        (begin, begin + "\n            #[cfg(test)] pool98::start(permutation, seed);"),
        (end, "    #[cfg(test)] pool98::finish(&maxima);\n" + end),
    ])
    return before, after


def fixtures(path):
    import numpy as np
    inputs = {}
    for case, n in (("raw", 1025), ("zero", 1025), ("rank", 257), ("masked", 257)):
        rng = np.random.default_rng(201)
        x = rng.standard_normal((n, 6)).astype(np.float32)
        if case == "masked":
            y = -x[:, 0] + x[:, 2] / np.float32(8)
            x[::17, 1], x[1::31, 3], x[3::43, 5] = np.nan, np.nan, np.nan
        else:
            y = (rng.standard_normal(n) + x[:, 0] * x[:, 1] / 4).astype(np.float32)
        if case == "zero":
            x[::2, 2:], x[1::2, 2:] = 0.0, -0.0
        wide = np.zeros((n, 128), dtype="<f4")
        wide[:, :6] = x
        wide[:, [38, 42, 47, 68, 87, 125]] = x
        raw, target = wide.tobytes(), y.astype("<f4").tobytes()
        inputs[case] = [sha(raw), sha(target)]
        (path / (case + ".f32")).write_bytes(raw + target)
    return inputs, np.__version__


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=(*PINS, "extra"))
    ap.add_argument("new_dir", type=Path)
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--commit")
    ap.add_argument("--tree")
    args = ap.parse_args()
    if args.arm == "extra":
        commit, tree = args.commit, args.tree
        require(all(re.fullmatch("[0-9a-f]{40}", s or "") for s in (commit, tree)), "supply full extra pins")
    else:
        require(not args.commit and not args.tree, "fixed pins")
        commit, tree = PINS[args.arm]
    os.umask(0o077)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    repo = (args.repo or KIT.parents[1] / ("bootstrap96" if args.arm == "c96a" else "pool97")).resolve()
    work = args.new_dir.resolve()
    require(not work.is_relative_to(repo) and not work.is_relative_to(KIT), "use external scratch")
    git = ["git", "--no-optional-locks", "--no-replace-objects", "-C", repo]
    refs = sp.check_output(git + ["rev-parse", commit + "^{commit}", commit + "^{tree}"], text=True)
    require(refs.split() == [commit, tree], "commit/tree mismatch")
    work.mkdir()
    archive = sp.check_output(git + ["archive", "--format=tar", commit, "Cargo.toml", "Cargo.lock", "crates"])
    sp.run(["tar", "xf", "-", "-C", work], input=archive, check=True)
    src = work / "crates/gafime-cpu/src"
    directory = src / "significance"
    probe = (KIT / "pool98.rs").read_bytes()
    with (directory / "pool98.rs").open("xb") as stream:
        stream.write(probe)
    before, after = inject(src)
    inputs, numpy = fixtures(directory)
    meta = dict(arm=args.arm, commit=commit, tree=tree, before=before, after=after,
                inject=sha(Path(__file__).read_bytes()), probe=sha(probe),
                inputs=inputs, numpy=numpy, bits=BITS)
    text = json.dumps(meta, sort_keys=True, separators=(",", ":"))
    (directory / "p98.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
