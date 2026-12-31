"""Read linked Linux x86-64 bootstrap draw loops. Does not import the wheels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def lines(*args):
    return subprocess.check_output(args, env={**os.environ, "LC_ALL": "C"},
                                   text=True).splitlines()


def role(name):
    prefix = "gafime_cpu::significance::bootstrap_"
    if name == prefix + "pair_into::<f32>":
        return "pair32"
    if name == "<" + prefix + "order::Draw<f64>>::score":
        return "order64"
    if name.startswith("rayon::iter::plumbing::bridge_producer_consumer::helper::"):
        for suffix, tag in [
            ("all_f32<", "fp32_pair_caller"),
            ("all_f64_from_f32<", "mixed_pair_caller"),
            ("all_f64<", "pair64"),
            ("order::ordered<f32, f32, ", "order32"),
            ("order::ordered<f32, f64, ", "mixed_order_caller"),
            ("order::ordered<f64, f64, ", "fp64_order_caller"),
        ]:
            if prefix + suffix + "gafime_cpu::significance::SelectedCombos" in name:
                return tag


def read_body(path, start, size):
    ins = []
    for line in lines("objdump", "-d", "--no-show-raw-insn", "--start-address=" + hex(start),
                      "--stop-address=" + hex(start + size), path):
        m = re.match(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)", line)
        if m:
            a, op, arg = m.groups()
            ins.append((int(a, 16), op, arg.partition(" <")[0]))
    need(ins and ins[0][0] == start, "missing body")
    return ins


def loops(ins, names, ordered):
    addr, ops, args = zip(*ins)
    pos = {a: i for i, a in enumerate(addr)}
    dest = {i: int(arg, 16) for i, arg in enumerate(args)
            if re.fullmatch("[0-9a-f]+", arg) and (ops[i].startswith("j") or ops[i] == "call")}

    def offset(i):
        return hex(addr[i] - addr[0])

    def to_call(i):
        # Straight-line side exit, possibly joining a shared panic block.
        for _ in range(12):
            if i >= len(ops):
                break
            if ops[i] == "call":
                return names.get(dest.get(i), "")
            if ops[i] == "jmp" and dest.get(i) in pos:
                i = pos[dest[i]]
            elif ops[i].startswith("j") or ops[i] in ("ret", "ud2"):
                break
            else:
                i += 1
        return ""

    # Exclude the per-repeat seed mix and any unrelated allocator multiply.
    div = [i for i, op in enumerate(ops) if op == "div"]
    need(len(div) == 1, "unexpected division sites")
    setup = "$0xffffffffffffffff,%rax" == args[div[0] - 2]
    sites = div
    if setup:
        sites = [i for i, op in enumerate(ops) if op in ("mul", "mulq") and i > div[0]]
    need(len(sites) == (2 if setup and not ordered else 1), "unexpected draws")
    result = {}
    for n, k in enumerate(sites):
        need([a.split(",")[0] for op, a in zip(ops[k-15:k], args[k-15:k])
              if op == "shr"] == ["$0x1e", "$0x1b", "$0x1f"], "SplitMix64 shifts")
        # The ordered loop has a distinct earlier backedge for missing pairs.
        edges = [i for i in range(k, len(ops)) if ops[i] in ("je", "jne")
                 and dest.get(i) in pos and pos[dest[i]] < k][:2 if ordered else 1]
        need(len(edges) == 1 + ordered, "backedges")
        lo, hi = pos[dest[edges[-1]]], edges[-1]
        need(not setup or (lo > div[0] and ops[k+1] == "imul" and "cmovae" in ops[k:k+7]),
             "multiply and correction")
        bounds, push, reserve = [], [], []
        for i in range(lo, hi + 1):
            if ops[i] not in ("je", "jne", "jae", "jbe"):
                continue
            j = pos[dest[i]]
            if to_call(j).endswith("::panic_bounds_check"):
                bounds.append(offset(i))
            if any(to_call(x).endswith("::grow_one") for x in (i + 1, j)):
                push.append(offset(i))
            if ops[i] == "jne" and ops[i - 1] == "cmp" and any(
                names.get(dest.get(x), "").endswith("::finish_grow")
                for x in range(i + 1, j) if ops[x] == "call"
            ):
                reserve.append(offset(i))
        label = "ordered" if ordered else ("overwrite" if setup and n == 0 else "push")
        need(len(push) == (0 if label == "overwrite" else 2), "push edge shape")
        need(len(reserve) == 2 * ordered, "reserve edge shape")
        need(len(bounds) == (4 if ordered else int(setup)), "bounds edge shape")
        result[label] = dict(
            span=[offset(lo), offset(hi + 1)], bytes=addr[hi + 1] - addr[lo],
            instructions=hi + 1 - lo, backedges=[offset(i) for i in edges],
            draw=[offset(k), ops[k] + " " + args[k]],
            bounds=bounds, reserve=reserve, push=push,
        )
    return dict(address=hex(addr[0]), setup_div=offset(div[0]) if setup else None, paths=result)


def audit(path):
    data = path.read_bytes()
    need(data[:6] == b"\x7fELF\x02\x01" and data[18:20] == b"\x3e\x00", "ELF64 x86-64")
    sha = hashlib.sha256(data).hexdigest()
    names, symbols = {}, {}
    for line in lines("nm", "-C", "-S", "--defined-only", path):
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[2] in ("t", "T"):
            a, size, _, name = parts
            names[int(a, 16)] = name
            tag = role(name)
            if tag:
                need(tag not in symbols, "duplicate symbol")
                symbols[tag] = int(a, 16), int(size, 16)
    need(len(symbols) == 8, "expected eight bootstrap symbols")
    bodies, calls = {}, {}
    for tag, (a, size) in symbols.items():
        ins = read_body(path, a, size)
        if tag.endswith("_caller"):
            target = "order64" if "_order_" in tag else "pair32"
            site, = [i for i, op, arg in ins if op == "call" and arg == f"{symbols[target][0]:x}"]
            calls[tag] = [hex(site), target]
        else:
            bodies[tag] = dict(symbol_bytes=size, **loops(ins, names, tag.startswith("order")))
    return dict(sha256=sha, bodies=bodies, calls=calls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", nargs="+", type=Path)
    records = [audit(p.resolve()) for p in parser.parse_args().objects]
    print(json.dumps(records, sort_keys=True, indent=2))
