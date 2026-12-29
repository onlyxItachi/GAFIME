"""Recompute all three-way and two-way contrasts from the raw worker arrays."""

from itertools import combinations
from statistics import median

PHASES = ("ab0", "aa0", "ab1", "ab2", "aa1", "ab3")
AB = ("ab0", "ab1", "ab2", "ab3")
AA = ("aa0", "aa1")


def p95(sample):
    return sorted(sample)[(95 * len(sample) + 99) // 100 - 1] / 1000


def upper(ratio):
    return max(ratio, 1 / ratio)


def tail(series):
    pooled = [v for row in series for v in row]
    center = median(pooled)
    return dict(
        median_us=center / 1000,
        p95_us=p95(pooled),
        max_us=max(pooled) / 1000,
        above15=sum(v > 1.5 * center for v in pooled),
        count=len(pooled),
        first_over_rest=median(row[0] / median(row[1:]) for row in series),
    )


def contrast(capture, key, a, b):
    # The canonical worker slots stay fixed while the execution order rotates.
    blocks = {p: capture[p]["runs"][key]["blocks"] for p in PHASES}
    ratios = {}
    medians = {}

    def block_med(block, worker, clock):
        return median(call[clock] for call in block[2 + worker][0])

    def per_launch(p, clock):
        left = [block_med(row, a, clock) for row in blocks[p]]
        right = [block_med(row, b, clock) for row in blocks[p]]
        paired = [u / v for u, v in zip(left, right, strict=True)]
        if not clock:
            for row, r in zip(blocks[p], paired, strict=True):
                seq = row[0]
                order = "".join(map(str, seq))
                ratios.setdefault((p, order), []).append(r)
                medians.setdefault((p, seq.index(a) < seq.index(b)), []).append(r)
        return [median(left) / 1000, median(right) / 1000, median(paired)]

    def estimates(phases, clock):
        return [per_launch(p, clock) for p in phases]

    walls, controls = estimates(AB, 0), estimates(AA, 0)
    cpus, cpu_controls = estimates(AB, 1), estimates(AA, 1)
    times_a, times_b, shifts = zip(*walls, strict=True)
    floor = max(1.02, *[upper(row[2]) for row in controls])
    cpu = median(item[2] for item in cpus)
    first = [median(v for p in AB for v in medians[p, x]) for x in (True, False)]
    by_order = {
        order: median(v for p in AB for v in ratios[p, order])
        for order in sorted({key[1] for key in ratios})
    }

    def classify(strata):
        if min(shifts) > floor and cpu > 1 and min(strata) > 1:
            return "gain"
        if max(shifts) < 1 / floor and cpu < 1 and max(strata) < 1:
            return "loss"
        return "inconclusive"

    def wall(p, k):
        return [[ns for ns, _ in row[2 + k][0]] for row in blocks[p]]

    def pooled(phases):
        return [tail([group for p in phases for group in wall(p, k)]) for k in (a, b)]

    primary = pooled(AB)
    control = pooled(AA)
    bound = max(1.05, upper(control[1]["p95_us"] / control[0]["p95_us"]))
    per95 = {
        p: [p95([x for group in wall(p, k) for x in group]) for k in (a, b)]
        for p in PHASES
    }
    adverse = (
        primary[1]["p95_us"] / primary[0]["p95_us"] > bound
        and sum(per95[p][1] / per95[p][0] > 1.05 for p in AB) >= 3
    )
    return dict(
        a_us=median(times_a),
        b_us=median(times_b),
        ratio=median(shifts),
        range=[min(shifts), max(shifts)],
        ab_wall=walls,
        aa_wall=controls,
        ab_cpu=cpus,
        aa_cpu=cpu_controls,
        cpu_ratio=cpu,
        first=first,
        bound=floor,
        paired_screen=classify(first),
        full_orders=by_order,
        screen=classify([*first, *by_order.values()]),
        tail_ab=primary,
        tail_aa=control,
        tail_bound=bound,
        p95=per95,
        adverse=adverse,
    )


def resources(capture, key, n):
    def aggregate(blocks, slot):
        row = [r[slot + 2][1] for r in blocks]
        first, last, minor, major, vol, invol, user, system, rss = zip(
            *row, strict=True
        )
        return dict(
            endpoint_migrations=sum(i != j for i, j in zip(first, last, strict=True)),
            maxrss_kib=max(rss),
            totals=dict(
                minor_faults=sum(minor),
                major_faults=sum(major),
                voluntary=sum(vol),
                involuntary=sum(invol),
                user_us=sum(user),
                system_us=sum(system),
            ),
        )

    return dict(
        estimated_device_bytes=capture[AB[0]]["runs"][key]["layout"][0][0],
        workers={
            p: [aggregate(capture[p]["runs"][key]["blocks"], i) for i in range(n)]
            for p in PHASES
        },
    )


def report(capture, arms, logs, entries):
    first = capture[AB[0]]
    labels = first["runs"]
    views = {
        arms[i] + "/" + arms[j]: {
            name: contrast(capture, name, i, j) for name in labels
        }
        for i, j in combinations(range(len(arms)), 2)
    }
    raw = {
        k: first[k]
        for k in ("source", "tree", "build", "device", "gate", "backend", "tag")
    }
    calls = sum(
        len(side[0])
        for phase in capture.values()
        for row in phase["runs"].values()
        for block in row["blocks"]
        for side in block[2:]
    )
    return dict(
        **raw,
        schema=1,
        donors=first["pins"],
        logs=logs,
        comparisons=views,
        calls=calls,
        resources={name: resources(capture, name, len(arms)) for name in labels},
        entry_mod4096=entries,
        extra_proofs={k: first["runs"][k]["proof"] for k in ("short", "triples")},
    )
