"""Exercise L36 negative controls on disposable bytes after archive authentication."""

from copy import deepcopy
import json


def test(path, ledger, receipts, bins, reader, api):
    reject_count = 0
    need = api["need"]

    def reject(fn, *args):
        nonlocal reject_count
        try:
            fn(*args)
        except ValueError:
            reject_count += 1
            return
        raise ValueError("altered record admitted")

    label, first, _ = ledger[0]
    original = path.read_bytes()
    worker, enc = reader["worker"], reader["encode"]

    def encode(docs):
        return b"".join(enc(obj) + b"\n" for obj in docs)

    # These are the 18 historical worker controls. Only a disposable copy
    # is modified. Verify the positive control again before proceeding.
    def reject_bytes(data):
        path.write_bytes(data)
        reject(worker, path)

    reject_bytes(original[:-1])
    reject_bytes(2 * original)
    for change in [
        lambda r: r[0].update(cpu=6),
        lambda r: r[0].update(compiler="clang"),
        lambda r: r[0].update(launch=1),
        lambda r: r[0]["arms"].reverse(),
        lambda r: r[1].update(result_fnv=r[1]["result_fnv"] + 1),
        lambda r: r[2].update(input_fnv=0),
        lambda r: r[1].update(draws=3),
        lambda r: r[1]["samples"].pop(0),
        lambda r: r[1]["samples"].reverse(),
        lambda r: r[2]["samples"][1].__setitem__(0, False),
        lambda r: r[2]["samples"][1].__setitem__(1, 0),
        lambda r: r[2]["samples"][1].__setitem__(1, 110000000001),
        lambda r: r[1]["empty"][3].__setitem__(1, 0),
        lambda r: r[2]["samples"][5].__setitem__(2, True),
        lambda r: r[1]["samples"][3].__setitem__(0, 99),
        lambda r: r.__setitem__(slice(1, 3), r[:0:-1]),
    ]:
        docs = list(map(json.loads, original.splitlines()))
        change(docs)
        reject_bytes(encode(docs))
    path.write_bytes(original)
    need(
        worker(path)[0] == first["sha256"] and reject_count == 18,
        "historical negatives",
    )
    need(reader["clocks"]([1, 110000000000]), "inclusive individual ceiling")

    # The historical comparisons use strict A/A and calibration gates
    # and the reciprocal A/A threshold in the reverse direction.
    plus, minus, none = (1, 0), (0, 1), (0, 0)
    for times, empty, expected in [
        ([300, 300, 280, 290], 9, [plus, plus, none, minus, minus, plus]),
        ([300, 300, 280, 290], 10, [plus, plus, none, none, none, none]),
        ([400, 200, 200, 200], 2, [none] * 6),
    ]:
        panel = [[[x, x]] * 16 for x in times], [[empty, empty]] * 8
        flags = [tuple(row[15:17]) for row in reader["comparisons"]([panel] * 8, 0)]
        need(flags == expected, "calibration or direction")

    # An otherwise legal primer or empty window can violate the whole
    # process clock bound. Neither window enters a measured arm median.
    for group, column in [("samples", 1), ("empty", 1)]:
        docs = list(map(json.loads, original.splitlines()))
        docs[1][group][0][column] = 110000000000
        data = encode(docs)
        path.write_bytes(data)
        worker(path)
        rows = list(api["windows"](data, reader["ARMS"]))
        reject(api["clock_budget"], rows, first)
    path.write_bytes(original)

    for field, bad in (
        ("admit", False),
        ("pressure.free", 141),
        ("pressure.ram", 6.99),
        ("pressure.psi", "avg10=0.21"),
        ("quiet.core", 0.151),
        ("quiet.smt", 0.151),
        ("before.policy.scaling_governor", "powersave"),
        ("after.policy.SMT", "2,12"),
        ("after.vm.pswpout", first["after"]["vm"]["pswpout"] + 1),
        ("after.clock", "0"),
        ("baseline.at", first["after"]["at"]),
        ("rusage.ru_majflt", 1),
        ("rusage.ru_utime", 0),
        ("cpu_fraction", 0.91),
        ("occupancy.smt", 0.9),
        ("rc", 1),
        ("command", []),
        ("pregate", []),
        ("executable", "0" * 64),
        ("monitor", "0" * 64),
        ("protocol", "0" * 64),
        ("reader", "0" * 64),
    ):
        changed = deepcopy(first)
        d = changed
        *keys, last = field.split(".")
        for key in keys:
            d = d[key]
        d[last] = bad
        reject(api["assess"], changed, label, 0, bins)
    for lease, item, why in ledger:
        if why:
            reject(api["assess"], dict(item, admit=True), lease, item["index"], bins)
    attempts = [item for _, item, _ in ledger]
    leases = receipts["leases"]
    reject(api["timeline"], attempts[:-1], leases, bins)
    reject(api["timeline"], [first, *attempts[:-1]], leases, bins)
    fake = deepcopy(leases)
    fake[label][1] = fake[label][1].replace("exterior True", "exterior False")
    reject(api["timeline"], attempts, fake, bins)
    print(
        "Rejected semantic mutations",
        reject_count,
        "and matched 18 historical flag controls",
    )
