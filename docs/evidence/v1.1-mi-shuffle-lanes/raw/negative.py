"""Semantic mutation checks run by replay.py after byte authentication."""

from copy import deepcopy


def test(ledger, leases, bins, reader, oracle, api):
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
    label, r, _ = ledger[1]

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
        ("cpu_fraction", 0.99999),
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
    # Fabricated clock values exercise the original reader separately.
    enc = reader["encoded"]
    name = api["leaf"](0)
    key = api["key"](0)
    lines = [dict(study="L34", launch=0, cpu=2, tile=512, reverse_copy=0, arms=reader["ARMS"])]
    for size in reader["ROWS"]:
        x, y = oracle[size]
        samples = [[(reader["ORDER"][i % 8] + i // 8) % 8, 5, 7] for i in range(64)]
        lines.append(dict(rows=size, draws=4, input_fnv=x, result_fnv=y, samples=samples))

    def accept():
        data = b"".join(enc(line) + b"\n" for line in lines)
        reader["worker"](api["Trace"](name, data), key, oracle)

    accept()  # A negative signed gap is legal.
    for d, k, bad in [
        (lines[0], "cpu", 6),
        (lines[0], "reverse_copy", 1),
        (lines[1], "result_fnv", 0),
        (lines[1], "draws", 5),
        (lines[1]["samples"][1], 0, 6),
        (lines[2]["samples"][0], 1, 0),
        (lines[3]["samples"][5], 2, False),
    ]:
        prior = d[k]
        d[k] = bad
        reject(accept)
        d[k] = prior
    lines.pop()
    reject(accept)
    print("Rejected semantic mutations", n)
