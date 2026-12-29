"""Reconstruct both public ABI stimuli and validate their numerical oracles.

No GPU, build system or numerical package is needed. The score reference
replayed here is the stored serial result. For the additional witnesses we
compute the expected scores, geometry and byte fingerprints independently.
"""

from functools import cache
import hashlib
import math
from pathlib import Path
import struct
import json

ROOT = Path(__file__).resolve().parent
MASK = (1 << 64) - 1
SCREEN = ("native", "fold3", "skip", "fold", "spread", "skip3")


def need(ok, name):
    if not ok:
        raise ValueError(name)


def encoded(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )


def hashobj(x):
    return hashlib.sha256(encoded(x)).hexdigest()


RELAB = ((2, 5), (2, 1), (1, 5), (3, 5), (8, 5), (2, 3), (5, 2), (5, 6))
N = 88458


def source():
    # Retain the entire prior gate, interpose only the new data and evidence cases.
    code = (ROOT / "source/client.cpp.txt").read_text()

    def patch(a, b, n=1):
        nonlocal code
        need(code.count(a) == n, "host splice " + a)
        code = code.replace(a, b)

    patch("struct Shape {", '#include "witness.hpp"\nstruct Shape {')
    patch("kind<=subpair", "kind<=swap49", 2)
    patch(
        "        data();",
        """        if(witness(c.kind))check(c.n==witness_n && c.w==8,"witness shape");
        if(swaps(c.kind))check(c.n==transitions_n && c.w==3,"ABA shape");
        data();""",
    )
    patch(
        "if(v==0 && (i&1))",
        """if(kind>=order48)v=extra_target<S>(kind,i);
            if(v==0 && (i&1))""",
    )
    patch(
        "x[U(i)*c.w+j]=z;",
        """z=extra_x(c.kind,i,j,z);
                x[U(i)*c.w+j]=z;""",
    )
    patch(
        "if(selected==k)std::copy_n",
        """if(swaps(c.kind))true_aba(repeated);
        else if(selected==k)std::copy_n""",
    )
    patch(
        "if(c.n>4096 && j>1 && j+1<k)",
        "if(!witness(c.kind) && c.n>4096 && j>1 && j+1<k)",
    )
    patch(
        "if(mode)std::cout<<',';",
        r"""if(mode)std::cout<<',';
            if(mode && swaps(c.kind)){
                check(m==1 && total==3 && maxima[0]==original[0] &&
                      maxima[0]>maxima[1] && maxima[2]==maxima[0],"ABA exact maxima");
                check(thresholds[0]==R(1) && thresholds[total]==R(2)/R(3) &&
                      thresholds[2*total]==R(.75),"ABA exact p");
            }""",
    )
    patch(
        'std::cout<<"{\\"max\\":";dump(maxima);',
        'std::cout<<"{\\"indices\\":"<<fingerprint(indices)<<",\\"max\\":";dump(maxima);',
    )
    return code.encode()


def cases():
    # profile, rows, columns, target, feature mode, max arity, metric count,
    # bins, timing graph request. All proof calls check eager and graph.
    out = {}

    def add(
        name, n, w, kind=0, style=0, arity=1, slots=1, bins=96, graph=1, p=2, steps=()
    ):
        need(name not in out, "duplicate")
        out[name] = [[p, n, w, kind, style, arity, slots, bins, graph], list(steps)]

    add("balanced", 81923, 48)
    add("balanced-eager", 81923, 48, graph=0)
    add("many", 81923, 48, 3)
    add("interior", 81923, 48, 4)
    add("constant", 81923, 48, 15)
    add("fallback64", 81923, 48, bins=64)
    add("slots", 81923, 48, slots=4)
    for name, kind in [
        ("three-131", 4),
        ("hot-131", 5),
        ("rare-131", 13),
        ("offcenter-131", 16),
    ]:
        add(name, 131083, 48, kind)
    add("large", 1048583, 8)
    add("large-many", 1048583, 8, 3)
    for p in [2, 1, 3]:
        add(f"tie-{p}", 256, 3, 6, style=1, p=p, steps=["null 2", "reject"])
        add(
            f"family-{p}",
            256,
            8,
            6,
            style=1,
            arity=5,
            slots=4,
            p=p,
            steps=[
                "null 0",
                "step 4 96",
                "step 3 96",
                "step 15 96",
                "step 6 96",
                "step 6 64",
                "step 6 2",
                "step 6 96",
                "reject",
            ],
        )
        add(
            f"masked-{p}",
            257,
            8,
            4,
            style=2,
            arity=5,
            p=p,
            steps=[
                "step 8 96",
                "step 14 96",
                "step 18 96",
                "step 11 96",
                "step 9 96",
                "step 4 96",
                "reject",
            ],
        )
    add(
        "masked-null",
        257,
        8,
        4,
        style=2,
        arity=5,
        steps=["null 0", "step 8 96", "null 0"],
    )
    add(
        "transition",
        81923,
        48,
        steps=[
            "step 4 96",
            "step 3 96",
            "step 15 96",
            "step 0 96",
            "step 0 64",
            "step 0 96",
            "reject",
        ],
    )
    add(
        "boundary",
        1019,
        8,
        7,
        arity=5,
        slots=4,
        steps=["step 17 96", "step 16 96", "step 4 96", "step 0 96", "reject"],
    )
    add(
        "repeat-gather",
        257,
        7,
        6,
        style=1,
        steps=["step 4 96", "null 0", "step 16 96", "null 0"],
    )
    add("overflow", 1019, 8, 10, arity=5, steps=["null 0", "step 17 96"])
    add("one-class", 511, 8, 12, steps=["step 13 96"])
    add("sparse", 8193, 8, 1)
    add("unbalanced", 8193, 8, 2)
    for n in (1, 2, 31, 32, 33, 127, 128, 129, 255, 256, 257, 73727, 73728, 73729):
        add(f"axis-{n}", n, 1, 6, bins=64 if n == 73727 else 96)
    return out


def layout():
    specs = cases()
    order = sorted(specs, key=lambda name: hashobj(["dp29", "gate", name]))
    return [[name, specs[name], []] for name in order]


def values(bits, p):
    width = 4 if p == 1 else 8
    need(all(type(a) is int and 0 <= a < 1 << (width * 8) for a in bits), "word")
    out = [
        struct.unpack("<f" if p == 1 else "<d", a.to_bytes(width, "little"))[0]
        for a in bits
    ]
    need(all(math.isfinite(a) for a in out), "nonfinite")
    return out


def verify_score(case, proof):
    p, n, w, kind, style, arity, m, b, graph = case
    count = w + 7 if arity == 5 else w
    need(
        proof["rows"] == count
        and proof["first"] in (0, 1)
        and proof["replay"] == 1
        and len(proof["score"]) == count * m
        and proof["x"]
        and proof["y"],
        "observation metadata",
    )
    scores = values(proof["score"], p)
    mi = scores[0::m] if m == 1 else scores[1::m]
    need(all(0 <= s <= 1.00001 for s in mi), "MI range")
    if m == 4:
        need(proof["score"][1::4] == proof["score"][3::4], "duplicate MI")
    if kind in (9, 11, 15):
        need(all(v == 0.0 for v in mi), "constant span")
    bins = proof["hist"]
    want = (
        []
        if p != 2
        else [0, 1, count - 1]
        if n > 4096 and count > 2
        else list(range(count))
    )
    need([row[0] for row in bins] == want, "oracle sample")
    for j, valid, ax, ay, lo, mid, high, ref in bins:
        need(
            0 <= valid <= n
            and 0 <= ax <= b
            and 0 <= ay <= b
            and 0 <= lo <= valid
            and 0 <= high <= valid
            and 0 <= mid <= valid
            and lo + high + (mid if b > 2 else 0) <= valid,
            "bin accounting",
        )
        need(abs(values([ref], 3)[0] - mi[j]) <= 2e-13, "mixed score oracle")
    if p == 2 and style == 2 and kind == 4:
        need(
            bins[1][1] == 1 and bins[2][1] == 0 and bins[3][3] == 2,
            "valid-pair selectivity",
        )


def verify_null(case, proof, raw, selection):
    p, n, w, kind, style, arity, m, b, graph = case
    live = selection or proof["rows"]
    need(raw["selection"] == live and len(raw["trials"]) == 2 and raw["order"], "nulls")
    obs = values(proof["score"][: live * m], p)
    for mode, tr in enumerate(raw["trials"]):
        maxima = values(tr["max"], p)
        need(len(maxima) == 3 * m, "maxima count")
        expected = []
        for draw in range(1, 4):
            for j, v in enumerate(obs):
                threshold = abs(v) if m == 4 and j % m == 0 else v
                hits = sum(x >= threshold for x in maxima[j % m : draw * m : m])
                expected.append(
                    int.from_bytes(
                        struct.pack("<f" if p == 1 else "<d", (hits + 1) / (draw + 1)),
                        "little",
                    )
                )
        need(tr["p"] == expected, "permutation prefix maxT")
        if selection:
            need(
                values(tr["p"][-2:], p) == ([0.25, 1.0] if mode else [0.5, 1.0]),
                "planted null tie",
            )


def check_case(name, spec, response):
    case, steps = spec
    case = list(case)
    need(len(response) == 1 + len(steps), "steps")
    current = response[0]
    verify_score(case, current)
    for message, answer in zip(steps, response[1:], strict=True):
        tokens = message.split()
        if tokens[0] == "step":
            case[3], case[7] = int(tokens[1]), int(tokens[2])
            verify_score(case, answer)
            need(answer["x"] == current["x"], "feature lifetime")
            current = answer
        elif tokens[0] == "null":
            verify_null(case, current, answer, int(tokens[1]))
        else:
            need(tokens == ["reject"] and answer is True, "rejection")
    if name == "transition" or name.startswith("family-"):
        states = [v for v in response if isinstance(v, dict) and "score" in v]
        need(
            states[0]["score"] == states[-1]["score"]
            and states[0]["y"] == states[-1]["y"]
            and len({tuple(v["score"]) for v in states[:4]}) == 4,
            "transition efficacy",
        )
    if name == "transition":
        h = [v["hist"][0] for v in states]
        need(
            h[0][3] == 2
            and h[0][4] + h[0][6] == case[1]
            and h[1][3] == 3
            and h[1][4] + h[1][5] + h[1][6] == case[1]
            and h[2][3] > 3
            and h[3][2] == 0,
            "mixed branches",
        )
    if name == "rare-131":
        need(
            response[0]["hist"][0][3] == 3 and response[0]["hist"][1][3] == 2,
            "rare pair filter",
        )


def permute(n, draw, seed=201):
    order = list(range(n))
    state = (seed ^ (draw * 0xD1B54A32D192ED03) ^ 0xA5A5A5A59E3779B9) & MASK
    for end in range(n, 1, -1):
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        j = (z ^ (z >> 31)) % end
        order[end - 1], order[j] = order[j], order[end - 1]
    return order


def fnv(items, code):
    x = 0xCBF29CE484222325
    for byte in struct.pack(f"<{len(items)}{code}", *items):
        x = ((x ^ byte) * 0x100000001B3) & MASK
    return x


def corroborate(gate):
    tested = 0
    casts = 0
    errors = []
    for name, (case, commands), _ in gate["plan"]:
        proofs = gate["proof"][name]
        p, n, w, kind, style, arity, m, b, graph = case
        for obj in proofs:
            if not isinstance(obj, dict) or "score" not in obj:
                continue
            casts += 1
            for row in obj["hist"]:
                measured = values([obj["score"][m * row[0] + int(m == 4)]], p)[0]
                reference = values([row[-1]], 3)[0]
                errors.append(abs(measured - reference))
        for i, cmd in enumerate(commands, 1):
            if not cmd.startswith("null "):
                continue
            tested += 1
            raw = proofs[i]
            ids = [permute(n, j) for j in range(3)]
            need(raw["order"] == fnv(sum(ids, []), "Q"), "permutation order oracle")
            if gate["tag"] == "f96p3":
                if name.startswith("aba-"):
                    original = list(range(n))
                    middle = original.copy()
                    middle[1], middle[4] = middle[4], middle[1]
                    chosen = original + middle + original
                else:
                    middle = ids[1] if cmd == "null 0" else [0] * n
                    chosen = [0] * n + middle + [0] * n
                need(raw["trials"][1]["indices"] == fnv(chosen, "Q"), "gather schedule")
            if not name.startswith("tie-"):
                continue
            need(
                w == 3 and n == 256 and m == 1 and style == 1 and kind == 6,
                "tie problem",
            )
            y = [j & 1 for j in range(n)]
            x = [val for j in range(n) for val in (y[j], 0, y[ids[0][j]])]
            code = "d" if p == 3 else "f"
            need(
                proofs[0]["x"] == fnv(x, code) and proofs[0]["y"] == fnv(y, code),
                "planted inputs",
            )
            agreements = [
                [
                    sum(y[k] == x[3 * j + col] for j, k in enumerate(draw))
                    for col in range(w)
                ]
                for draw in ids
            ]
            winners = [
                [i for i, count in enumerate(a) if count in (0, n)] for a in agreements
            ]
            need(winners == [[2], [], []], "hidden winner geometry")
            obs = values(proofs[0]["score"], p)
            maxima = values(raw["trials"][0]["max"], p)
            need(
                maxima[0] == obs[0]
                and obs[0] > max(maxima[1:])
                and obs[1] == 0
                and raw["trials"][1]["max"] == [0] * 3,
                "tie semantics",
            )
    return dict(
        cases=len(gate["plan"]),
        proofs=casts,
        oracle_terms=len(errors),
        max_abs=max(errors),
        permutations=tested,
        trials=tested * 2,
        prefixes=tested * 6,
        arms=list(SCREEN) if gate["tag"] == "d29p1" else ["off", "on"],
    )


def plan():
    out = layout()
    order = [19, 20, 19, 21, 19, 27, 19, 28, 19, 26, 19, 22, 23, 24, 25, 19]
    out.append(
        [
            "device-order",
            [
                [2, N, len(RELAB), 19, 0, 1, 1, 96, 1],
                [f"step {k} 96" for k in order[1:]],
            ],
            [],
        ]
    )
    for kind, minority in ((29, 47), (30, 49)):
        out.append(
            [
                f"aba-{minority}",
                [[2, 257, 3, kind, 0, 1, 1, 96, 1], ["null 0", "reject"]],
                [],
            ]
        )
    return out


def validate_aba(name, case, res):
    # Every feature masks row 1. All draws are permutations.
    identity = list(range(257))
    b = identity.copy()
    b[1], b[4] = b[4], b[1]
    alt = identity + b + identity
    need(res[1]["trials"][1]["indices"] == fnv(alt, "Q"), "ABA schedule")
    # Session::target gives odd-indexed raw zeros a negative sign. This
    # affects the word fingerprint even though they occupy the same bin.
    y = [-0.0 if i % 6 == 3 else (i % 3) * 48 for i in identity]
    y[1] = 47 if case[3] == 29 else 49
    need(case[3] in (29, 30) and name == f"aba-{y[1]}", "minority label")
    need(res[0]["y"] == fnv(y, "f"), "single minority")
    # Independent score for x0. Includes active-bin correction and the
    # entropy normalizer. Label displacement leaves counts in X unchanged.
    expected = []
    for permutation in (identity, b, identity):
        h = {}
        x = {}
        a = {}
        for i, j in enumerate(permutation):
            if i == 1:
                continue
            xi, yi = (i % 3) * 48, y[j]
            h[xi, yi] = h.get((xi, yi), 0) + 1
            x[xi] = x.get(xi, 0) + 1
            a[yi] = a.get(yi, 0) + 1
        need(
            len(x) == 3 and len(a) == (4 if permutation is b else 3),
            "masked eligibility",
        )
        mi = math.fsum(
            n / 256 * math.log(n * 256 / (x[p] * a[q])) for (p, q), n in h.items()
        )
        expected.append((mi - 2 * (len(a) - 1) / 512) / math.log(3))
    obs = res[0]["score"][0]
    test = res[1]["trials"][1]
    m = test["max"]
    need(
        m[0] == obs == m[2]
        and m[1] < obs
        and all(
            abs(q - r) <= 2e-13 for q, r in zip(values(m, 2), expected, strict=True)
        ),
        "ABA exact tie",
    )
    need(values(test["p"][0::3], 2) == [1.0, 2 / 3, 0.75], "ABA prefixes")
    return {"case": name, "max_bits": m, "p_bits": test["p"][0::3], "permutations": 3}


def fingerprint(raw):
    h = 14695981039346656037
    for b in raw:
        h = ((h ^ b) * 1099511628211) & ((1 << 64) - 1)
    return h


@cache
def features():
    first, second = zip(*RELAB, strict=True)
    return fingerprint(
        bytes(32 * 49460)
        + struct.pack("<8f", *first) * 21904
        + struct.pack("<8f", *second) * 7101
        + struct.pack("<f", 96) * 8 * 9993
    )


@cache
def targets(kind):
    def word(v, step=0):
        return (int.from_bytes(struct.pack("<f", v), "little") + step).to_bytes(
            4, "little"
        )

    mid = word(48)
    low = word(47)
    high = word(49)
    special = {
        20: low,
        21: high,
        22: word(48, -1),
        23: word(48, 1),
        24: word(49, -1),
        25: word(49, 1),
    }
    chunk = special.get(kind, mid) * 7101
    if kind == 26:
        chunk = low + high + mid * 7099
    if kind == 27:
        chunk = low + mid * 7100
    if kind == 28:
        chunk = mid * 7100 + high
    return fingerprint(
        struct.pack("<2f", 0.0, -0.0) * 24730
        + word(96) * 21904
        + chunk
        + word(96) * 9993
    )


def validate_witness(spec, res):
    cfg, commands = spec
    kinds = [cfg[3]] + [int(c.split()[1]) for c in commands]
    base = res[0]["score"]
    x = res[0]["x"]
    need(
        x == features() and len(res) == len(kinds) == 16 and len(base) == 8,
        "order witness count",
    )
    for kind, reply in zip(kinds, res, strict=True):
        need(
            reply["x"] == x
            and reply["replay"] == 1
            and reply["first"] in (0, 1)
            and reply["rows"] == len(RELAB)
            and len(reply["hist"]) == len(RELAB),
            "matched geometry",
        )
        middle = (
            0
            if kind in (20, 21, 22, 25)
            else (7099 if kind == 26 else (7100 if kind in (27, 28) else 7101))
        )
        active_y = 3 + int(kind in (27, 28)) + 2 * int(kind == 26)
        for j, record in enumerate(reply["hist"]):
            need(
                record[:-1] == [j, N, 4, active_y, 49460, middle, 31897],
                "engineered counts",
            )
        scores = values(reply["score"], 2)
        refs = values([row[-1] for row in reply["hist"]], 2)
        need(
            len(scores) == len(RELAB)
            and all(abs(a - b) <= 2e-13 for a, b in zip(scores, refs, strict=True)),
            "order reference",
        )
        # x bins differ but carry the same counts. The middle mass may be
        # split across a few y labels, all of which still identify one x.
        need(reply["y"] == targets(kind), "exact y labels")
        analytic = (
            -sum(n / N * math.log(n / N) for n in [49460, 31897, 7101])
            - (4 - 1) * (active_y - 1) / (2 * N)
        ) / math.log(min(4, active_y))
        need(all(abs(q - analytic) <= 2e-13 for q in scores), "entropy identity")
        if kind == 19:
            need(reply == res[0], "exact graph recovery")
        if kind in (23, 24):
            need(reply["score"] == base, "within-bin invariance")
        if kind in (26, 27, 28):
            need(reply["score"] != base, "branch materiality")
    need(
        res[1]["score"] == res[11]["score"] and res[3]["score"] == res[14]["score"],
        "ULP near miss",
    )
    return dict(
        positive_bits=base,
        spread_ulp=max(base) - min(base),
        pair_diff=base[1] - base[0],
        distinct=len(set(base)),
        synthetic=True,
        labels=[list(x) for x in RELAB],
    )


def check_response(name, spec, res):
    if name == "device-order":
        return validate_witness(spec, res)
    check_case(name, spec, res)
    for row in res:
        if isinstance(row, dict) and "trials" in row:
            need(
                row["trials"][0]["indices"] == row["order"],
                "explicit and implicit order",
            )
    if name.startswith("aba-"):
        return validate_aba(name, spec[0], res)
