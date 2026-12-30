"""Semantic mutation checks run by replay.py after byte authentication."""

from copy import deepcopy


def test(ledger, leases, bins, api):
    n = 0

    def reject(fn, *args):
        nonlocal n
        try:
            fn(*args)
        except ValueError:
            n += 1
            return
        raise AssertionError("mutation admitted")

    attempts = [r for _, r, _ in ledger]
    label, r, _ = ledger[0]

    def mutate(path, value):
        other = deepcopy(r)
        d = other
        *keys, end = path.split(".")
        for key in keys:
            d = d[key]
        d[end] = value
        reject(api["assess"], other, label, 0, bins)

    for field, value in (
        ("admit", False),
        ("group", "freq"),
        ("compiler", "clang"),
        ("tile", 2048),
        ("launch", 1),
        ("cpu", 6),
        ("quiet.core", 0.151),
        ("quiet.smt", 0.151),
        ("pressure.ram", 6.9),
        ("pressure.psi", "avg10=0.21"),
        ("pressure.free", 140.9),
        ("after.policy.SMT", "2,12"),
        ("before.policy.scaling_governor", "powersave"),
        ("after.clock", "0"),
        ("rusage.ru_majflt", 1),
        ("after.vm.pswpout", r["after"]["vm"]["pswpout"] + 1),
        ("cpu_fraction", 0.001),
        ("occupancy.smt", 0.999),
        ("rusage.ru_utime", 0),
        ("rc", 1),
        ("pregate", []),
        ("command", []),
        ("monitor", "0" * 64),
        ("executable", "0" * 64),
        ("reader", "0" * 64),
        ("baseline.at", r["after"]["at"]),
    ):
        mutate(field, value)
    for lab, item, cause in ledger:
        if cause:
            reject(api["assess"], dict(item, admit=True), lab, item["index"], bins)
    reject(api["timeline"], attempts[:-1], leases, bins)
    reject(api["timeline"], attempts[:2] + [r] + attempts[3:], leases, bins)
    fake = deepcopy(leases)
    a, b = fake[label]
    fake[label] = (a, b.replace("exterior True", "exterior False"))
    reject(api["timeline"], attempts, fake, bins)
    print("Rejected exterior mutations", n)
