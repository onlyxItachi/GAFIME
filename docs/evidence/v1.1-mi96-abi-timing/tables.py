"""Render all contrasts, including both controls, transfers between positions and tails."""


def fmt(nums, digits=3):
    return " / ".join(f"{v:.{digits}f}" for v in nums)


def table(reports, pressure):
    lines = [
        "# Full resident timing results",
        "",
        "Each A/B wall ratio compares block medians before aggregation. Separate arm medians in microseconds need not divide to that ratio. A value above one favors B. The four launches are in acquisition order. The A/A columns use the same two positions with OFF on every worker. The CPU ratio covers the calling thread. The floor includes both A/A departures.",
        "",
        "Both relative order strata must agree with the median direction. On Radeon all six full orders must agree too. The tail flag is independent of the median classification. Pooled tails use 216 calls per A/B worker and 108 for each corresponding A/A position. A stall counts when it exceeds 1.5 times the arm’s own pooled median. First/rest compares each block’s first call with its remaining eight.",
        "",
    ]
    for be, rep in reports.items():
        env = pressure[be]
        lines += [
            "## " + rep["device"]["device"],
            "",
            f"{rep['calls']:,} calls in six launches. Recorded public entry point offsets modulo 4096 were "
            + ", ".join(
                f"{k.upper()} {v}" for k, v in sorted(rep["entry_mod4096"].items())
            )
            + ".",
            "",
            "| Launch | Guard s | Min free GiB | Min RAM GiB | Swap GiB start / finish | NVIDIA % start / finish | AMD % start / finish |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for p in ("ab0", "aa0", "ab1", "ab2", "aa1", "ab3"):
            log = rep["logs"][p]
            busy = [int(item.split(",")[0]) for item in log["cuda"]]
            lines.append(
                f"| {p} | {log['elapsed']:.3f} | {log['min_free']:.3f} | {log['min_ram']:.3f} | {fmt(env[p], 3)} | {fmt(busy, 0)} | {fmt(map(int, log['amd_busy']), 0)} |"
            )
        workers = [
            worker
            for data in rep["resources"].values()
            for row in data["workers"].values()
            for worker in row
        ]
        peaks = [c["estimated_device_bytes"] for c in rep["resources"].values()]
        lines += [
            "",
            f"The reported device memory estimates span {min(peaks):,} to {max(peaks):,} bytes. The largest cumulative process RSS reading was {max(w['maxrss_kib'] for w in workers):,} KiB. Of {len(workers) * 6:,} worker blocks, {sum(w['endpoint_migrations'] for w in workers):,} ended on a different CPU. The process counters recorded {sum(w['totals']['major_faults'] for w in workers):,} major faults and {sum(w['totals']['involuntary'] for w in workers):,} involuntary switches across the blocks. The observations cover more than the timed calls and cannot identify individual causes.",
            "",
        ]
        for pair, cells in rep["comparisons"].items():
            lines += [
                "### " + pair.upper(),
                "",
                "| Case | A µs | B µs | A/B | Four launch ratios | Two A/A ratios | Floor | CPU | Median screen | Tail flag |",
                "|---|---:|---:|---:|---|---|---:|---:|---|---|",
            ]
            for key, r in sorted(cells.items()):
                ab = fmt(x[2] for x in r["ab_wall"])
                aa = fmt(x[2] for x in r["aa_wall"])
                lines.append(
                    f"| {key} | {r['a_us']:.2f} | {r['b_us']:.2f} | {r['ratio']:.3f} | {ab} | {aa} | {r['bound']:.3f} | {r['cpu_ratio']:.3f} | {r['screen']} | {'adverse' if r['adverse'] else '—'} |"
                )
            lines += [
                "",
                "| Case | p95 A / B µs | Max A / B µs | Stalls A / B | First/rest A / B | p95 B/A | A/A p95 B/A | Tail floor | B > 1.05× A, launches |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for key, r in sorted(cells.items()):

                def col(name, digits=2):
                    return fmt((x[name] for x in r["tail_ab"]), digits)

                def ratio(phase):
                    a, b = r["tail_" + phase]
                    return b["p95_us"] / a["p95_us"]

                count = sum(
                    v[1] / v[0] > 1.05
                    for p, v in r["p95"].items()
                    if p.startswith("ab")
                )
                lines.append(
                    f"| {key} | {col('p95_us')} | {col('max_us')} | {col('above15', 0)} | {col('first_over_rest', 3)} | {ratio('ab'):.3f} | {ratio('aa'):.3f} | {r['tail_bound']:.3f} | {count} |"
                )
            keys = sorted(next(iter(cells.values()))["full_orders"])
            lines += [
                "",
                "Worker identifiers follow the order of arms in the protocol. An order such as 012 means worker 0, then 1, then 2. The A-first and B-first columns compare relative positions within each paired projection.",
                "",
                "| Case | A first | B first | " + " | ".join(keys) + " |",
                "|---|" + "---:|" * (2 + len(keys)),
            ]
            for key, r in sorted(cells.items()):
                series = [*r["first"], *[r["full_orders"][k] for k in keys]]
                lines.append(
                    "| " + key + " | " + " | ".join(f"{v:.3f}" for v in series) + " |"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def readout(report, seal, names):
    """Rebuild the historical controller's console summary in its original order."""
    out = [
        f"T96 {report['tag']} {report['backend']} {report['calls']} timed calls {seal} sealed",
        "Entry point mod 4096 " + str(report["entry_mod4096"]),
    ]

    def trio(sample):
        return "/".join(f"{item:.3f}" for item in sample)

    def tail(row):
        return (
            f"{row['p95_us']:.1f}/{row['max_us']:.1f}/"
            f"{row['above15']}/{row['first_over_rest']:.3f}"
        )

    for pair, cells in report["comparisons"].items():
        out.append(pair)
        for key in names:
            row = cells[key]
            aa = trio(stats[2] for stats in row["aa_wall"])
            left, right = map(tail, row["tail_ab"])
            orders = sorted(row["full_orders"].items())
            out += [
                f"{key:<16} {row['a_us']:8.1f} / {row['b_us']:8.1f} us "
                f"{row['ratio']:.3f}x [{trio(row['range'])}] AA {aa} "
                f"CPU {row['cpu_ratio']:.3f}x order {trio(row['first'])} "
                f"{row['screen']} tail_alert={row['adverse']}",
                f"  p95_us/max_us/count>1.5x/first: A {left} B {right}",
                "  order ratios " + " ".join(f"{k}={v:.3f}" for k, v in orders),
            ]
    return "\n".join(out) + "\n"
