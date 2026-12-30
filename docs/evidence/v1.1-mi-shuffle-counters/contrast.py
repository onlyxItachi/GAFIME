"""Post-capture within-worker contrasts for the staged two-lane prefix experiment."""

from collections import defaultdict
from contextlib import redirect_stdout
import csv
from fractions import Fraction as F
from pathlib import Path
import runpy
from statistics import median
import sys


def values(series):
    return tuple(F(x) for x in series)


def half_noise(one):
    return abs(median(one[:4]) - median(one[4:]))


def contrasts(corpus):
    for key in sorted(corpus):
        group, cpu, compiler, k, launch = key
        _, panels = corpus[key]
        if group not in ("fill", "l2", "tlb", "div", "freq"):
            raise ValueError(group)
        for n, (empty, arms) in sorted(panels.items()):
            count = 4 * (n - 1)

            def field(row):
                cycles, retired, *events = row[4:]
                result = {
                    "cycles": cycles,
                    "instructions": retired,
                    **dict(
                        zip(
                            {
                                "l2": ("l2_access", "l2_miss"),
                                "fill": ("fills", "from_l2"),
                                "tlb": ("l1_dtlb_miss", "l2_dtlb_miss"),
                                "div": ("ex_div_count", "ex_div_busy"),
                                "freq": ("reference",),
                            }[group],
                            events,
                            strict=True,
                        )
                    ),
                }
                if group == "fill":
                    result["outside_l2"] = events[0] - events[1]
                return result

            def fields(series):
                columns = defaultdict(list)
                for row in series:
                    for name, val in field(row).items():
                        columns[name].append(val)
                return {k: values(v) for k, v in columns.items()}

            e, a, b = (fields(z) for z in (empty, arms[3], arms[4]))
            bad = 0
            if group in ("l2", "tlb", "fill"):
                bad = sum(
                    row[7] > row[6] for series in (empty, *arms) for row in series
                )
            for name in sorted(a):
                x, y = median(a[name]), median(b[name])
                noise = max(
                    max(e[name]) - min(e[name]),
                    half_noise(a[name]),
                    half_noise(b[name]),
                )
                yield (key, n, name, x, y, (y - x) / count, noise / count, bad)


def comparison(rows):
    buckets = defaultdict(dict)
    for (g, cpu, c, k, j), n, name, x, y, shift, noise, bad in rows:
        rid = (g, cpu, c, k, name)
        key = (j, n)
        if key in buckets[rid]:
            raise ValueError("duplicate")
        buckets[rid][key] = (x, y, shift, noise, bad)
    for rid, by in sorted(buckets.items()):
        if len(by) != 80:
            raise ValueError("incomplete")
        changes = []
        for j in range(8):
            short, tall = by[j, 8197], by[j, 131083]
            diff = tall[2] - short[2]
            margin = min(tall[2] - tall[3], diff - tall[3] - short[3])
            changes.append((short[2], tall[2], diff, margin))
        yield (rid, tuple(changes), sum(v[-1] for v in by.values()))


def render(rows, out):
    c = csv.writer(out, lineterminator="\n")
    c.writerow(
        "group cpu compiler tile field short_delta tall_delta contrast cleared min_margin subset_exceptions margins_per_launch".split()
    )
    for key, changes, bad in comparison(rows):
        short, tall, pair, margins = zip(*changes, strict=True)
        c.writerow(
            (
                *key,
                *(format(float(median(z)), ".8g") for z in (short, tall, pair)),
                sum(x > 0 for x in margins),
                format(float(min(margins)), ".8g"),
                bad,
                " ".join(format(float(x), ".8g") for x in margins),
            )
        )


def main():
    raw = Path(__file__).resolve().parent / "raw"
    expected = "bf99fa88bfdfe70d7993fc993f9191e631baaead9ef769797eb0242e34abcbba"
    api = runpy.run_path(str(raw / "replay.py"))
    with redirect_stdout(sys.stderr):
        _, corpus = api["verify"](raw, expected)
    if len(corpus) != 96:
        raise ValueError("need all 96 workers")
    rows = list(contrasts(corpus))
    render(rows, sys.stdout)
    for event in ("instructions", "cycles", "l2_miss"):
        control = [
            y - x
            for (group, _, _, k, _), n, name, x, y, *_ in rows
            if group == "l2" and k == 2048 and n == 2049 and name == event
        ]
        if len(control) != 8:
            raise ValueError("missing equal-task controls")
        print(event, "same tasks", *control, file=sys.stderr)
    instructions = [
        abs(d)
        for (group, _, _, _, _), n, name, _, _, d, *_ in rows
        if group == "l2" and n in (8197, 131083) and name == "instructions"
    ]
    print(
        "peak absolute L2 group instruction delta per swap",
        max(instructions),
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
