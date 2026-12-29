"""Exact median arithmetic and nearest-rank tails from paired raw blocks."""

from fractions import Fraction
from math import ceil


def median(items):
    seq = sorted(items)
    return (Fraction(seq[(len(seq) - 1) // 2]) + Fraction(seq[len(seq) // 2])) / 2


def p95(seq):
    return sorted(seq)[ceil(len(seq) * 95 / 100) - 1]


def split(values):
    return ", ".join(f"{float(r):.3f}" for r in values)


def us(ns):
    return f"{float(ns / 1000):.1f}"


def tail(group):
    raw = [v for row in group for v in row]
    mid = median(raw)
    return dict(
        p95=p95(raw),
        maximum=max(raw),
        outliers=sum(2 * x > 3 * mid for x in raw),
        n=len(raw),
        first=median(Fraction(row[0]) / median(row[1:]) for row in group),
    )


def stat(records, name):
    ab = [records["ab" + str(i)]["runs"][name] for i in range(4)]
    aa = [records["aa" + str(i)]["runs"][name] for i in range(2)]

    def fraction(block, c=0):
        return median(item[c] for item in block[2]) / median(
            item[c] for item in block[3]
        )

    def launches(groups, c=0):
        return [median(fraction(block, c) for block in trial) for trial in groups]

    def calls(trials, col):
        return [[w for w, c in block[col]] for trial in trials for block in trial]

    def absolute(col):
        return median(median(median(x) for x in calls([trial], col)) for trial in ab)

    def envelope(ratios):
        return max(max(v, 1 / v) for v in ratios)

    ratios = launches(ab)
    control = launches(aa)
    cpu = launches(ab, 1)
    order = [
        median(fraction(b) for trial in ab for b in trial if b[0] == i) for i in (0, 1)
    ]
    bound = max(Fraction(102, 100), envelope(control))
    result = "unclear"
    if min(ratios) > bound and min(order) > 1 and median(cpu) > 1:
        result = "gain"
    if max(ratios) < 1 / bound and max(order) < 1 and median(cpu) < 1:
        result = "loss"
    a, b = [tail(calls(ab, k)) for k in (2, 3)]
    pooled = [tail(calls(aa, k))["p95"] for k in (2, 3)]
    alert = max(Fraction(105, 100), envelope([Fraction(*pooled)]))
    by_launch = [
        [p95([v for row in calls([trial], k) for v in row]) for k in (2, 3)]
        for trial in ab
    ]
    adverse = (
        b["p95"] > a["p95"] * alert
        and sum(100 * y > 105 * x for x, y in by_launch) >= 3
    )
    return dict(
        a=absolute(2),
        b=absolute(3),
        ratio=median(ratios),
        ratios=ratios,
        control=control,
        cpu=median(cpu),
        order=order,
        result=result,
        tail=[a, b],
        alert=adverse,
        per=by_launch,
        aa_tail=pooled,
    )


def both(values):
    return " / ".join(us(v) for v in values)


def render(records, differences):
    lines = [
        "# Direct target shuffles on two GPUs",
        "",
        "[Scope and interpretation](README.md) · [Reproduction](REPRODUCE.md) · [Follow-up rules](sw29b/PROTOCOL.md)",
        "",
        "All times are microseconds. Each time column summarizes one arm. Ratios summarize paired blocks separately, so they need not equal the quotient of these columns. Ratios above one favor B. Launch ranges and A/A controls describe variation. They are descriptive observations on one workstation.",
        "",
        "## Cross-device arithmetic",
        "",
        "The same 21 eager cases ran on both devices. Counts include repeated stimuli used to check different call boundaries. A and B agreed bit for bit within each backend. These slot counts compare CUDA to ROCm across that matched subset.",
        "",
        "| Recorded output | Different bit patterns | Compared slots |",
        "|---|---:|---:|",
    ]
    labels = [
        "Observed scores",
        "Null maxima",
        "Corrected p-values",
        "Repeated or mixed gather maxima",
        "Repeated or mixed gather p-values",
    ]
    for label, pair in zip(labels, differences.values(), strict=True):
        lines.append(f"| {label} | {pair[0]} | {pair[1]} |")
    for stage in ("sw29a", "sw29b"):
        repeat = stage == "sw29b"
        lines += [
            "",
            "## "
            + ("Longer paired blocks" if repeat else "Initial comparison")
            + " ("
            + stage
            + ")",
            "",
        ]
        if repeat:
            lines += [
                "The median and tail screens below follow the [recorded rules](sw29b/PROTOCOL.md). A result marked unclear failed at least one condition for a consistent shift. The CPU column uses the caller thread. The order column splits pooled ratios by which worker ran first, A then B.",
                "",
            ]
        else:
            lines += [
                "This exploratory run used two, three or seven calls per block. Short blocks can magnify isolated stalls. The last column gives the slowest individual call in each A/B arm. The follow-up has its own independent analysis.",
                "",
            ]
        for be, title in (
            ("cuda", "CUDA · RTX 4060 Laptop"),
            ("rocm", "ROCm · Radeon 890M"),
        ):
            docs = records[stage][be]
            keys = sorted(docs["ab0"]["runs"])
            rows = {k: stat(docs, k) for k in keys}
            ns = sum(
                len(a) + len(b)
                for rec in docs.values()
                for blocks in rec["runs"].values()
                for lead, t, a, b in blocks
            )
            lines += [
                f"### {title} · {ns:,} timed calls",
                "",
                "| Case | A | B | A/B | A/B min, max | A/A launches | CPU A/B | "
                + ("Order | Median screen |" if repeat else "Max A / B |"),
                "|---|---:|---:|---:|---:|---:|---:|"
                + ("---:|---|" if repeat else "---:|"),
            ]
            for name, row in rows.items():
                spread = split([min(row["ratios"]), max(row["ratios"])])
                detail = (
                    split(row["order"]) + " | " + row["result"]
                    if repeat
                    else both(x["maximum"] for x in row["tail"])
                )
                lines.append(
                    f"| {name} | {us(row['a'])} | {us(row['b'])} | {float(row['ratio']):.3f} | {spread} | {split(row['control'])} | {float(row['cpu']):.3f} | {detail} |"
                )
            if not repeat:
                continue
            lines += [
                "",
                "Each A/B arm contributes 216 samples per cell. The high count is above 1.5 times that arm’s pooled median. The first-call factor compares the first call with the median of the remaining eight in each block. No samples were dropped.",
                "",
                "| Case | Pooled p95 A / B | Max A / B | High A / B | First-call A, B | A/A p95 | Tail alert |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
            for name, row in rows.items():
                a, b = row["tail"]
                flag = "yes" if row["alert"] else "no"
                lines.append(
                    f"| {name} | {both([a['p95'], b['p95']])} | {both([a['maximum'], b['maximum']])} | {a['outliers']} / {b['outliers']} | {split([a['first'], b['first']])} | {both(row['aa_tail'])} | {flag} |"
                )
            lines += [
                "",
                "The four A/B launches have these individual p95 values.",
                "",
                "| Case | AB0 A / B | AB1 A / B | AB2 A / B | AB3 A / B |",
                "|---|---:|---:|---:|---:|",
            ]
            for name, row in rows.items():
                lines.append(
                    "| "
                    + name
                    + " | "
                    + " | ".join(both(values) for values in row["per"])
                    + " |"
                )
    return "\n".join(lines) + "\n"
