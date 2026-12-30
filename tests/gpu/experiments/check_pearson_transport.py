"""Offline checker for complete, individual CUDA Pearson transport workers."""

import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace


# Unchanged GP30A fixture and legacy receipt checker at 49b7b688, LF.
FIXTURE = "59cddf44f68289b406ce33f39f09610b8b26cc2b4588e495b1ff942c833865d5"
ROUTES = ("pageable", "pinned", "async", "graph", "mapped")
LIMIT = 512 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(root):
    path = root / "pearson_groups.py"
    source = path.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(source).hexdigest() == FIXTURE, "fixture source changed")
    ns = {"__file__": str(path), "__name__": "pearson_groups"}
    exec(compile(source, str(path), "exec"), ns)
    groups = SimpleNamespace(**ns)
    return groups, groups.fixture(root)[3]


def schedule(arms, mapped):
    routes = ROUTES if mapped else ROUTES[:-1]
    for i in range(13):
        for arm in arms:
            for route in routes:
                yield i, arm, route, -1
    cells = [(route, arm) for route in routes for arm in arms]
    n = len(cells)
    pending = deque(range(1, n))
    base = [0]
    while pending:
        base.append(pending.popleft())
        if pending:
            base.append(pending.pop())
    for i in (0, 1):
        for shift in range(n):
            for direction, order in enumerate((base, base[::-1])):
                for step in order:
                    route, arm = cells[(step + shift) % n]
                    yield i, arm, route, 2 * shift + direction


def expected(cases, item):
    i, arm, route, r = item
    row = {k: cases[i][k] for k in ("masks", "hits", "p")}
    return dict(row, case=i, arm=arm, route=route, round=r)


def exact(row, target):
    require(
        json.dumps(row, sort_keys=True, allow_nan=False)
        == json.dumps(target, sort_keys=True),
        "receipt fields, types, order or arithmetic",
    )


def check(rows, groups, cases, mapped):
    order = list(schedule(groups.ARMS, mapped))
    require(len(rows) == 40 + len(order), "partial or extra records")
    groups.check(rows[:39], cases, "verify")
    exact(rows[39], dict(transport=1, can_map=mapped, bytes=160))
    for row, item in zip(rows[40:], order, strict=True):
        require(type(row) is dict, "expected transport record")
        target = expected(cases, item)
        if item[-1] >= 0:
            plan, request = row.get("plan_ns"), row.get("request_ns")
            require(type(plan) is int and type(request) is int, "clock type")
            require(0 <= plan <= request < 2**63 and request > 0, "clock range")
            target.update(plan_ns=plan, request_ns=request)
        exact(row, target)


def self_test(groups, cases):
    # Synthetic parser inputs only. Never write them as measurement records.
    verify = []
    for i, case in enumerate(cases):
        for arm in groups.ARMS:
            row = {k: v for k, v in case.items() if k != "rn_mask"}
            if arm != "cut":
                row["cuts"] = []
            verify.append(dict(row, case=i, arm=arm, round=-1))
    for mapped in (False, True):
        rows = [*verify, dict(transport=1, can_map=mapped, bytes=160)]
        for item in schedule(groups.ARMS, mapped):
            row = expected(cases, item)
            if item[-1] >= 0:
                row.update(plan_ns=4, request_ns=20)
            rows.append(row)
        require(len(rows) == (1135 if mapped else 772), "unexpected schedule")
        check(rows, groups, cases, mapped)
        bad = [rows[:-1], rows + rows[:1], [*rows[:-2], rows[-1], rows[-2]]]
        for i, update in (
            (0, {"q": "3fb4f2ec413cb52a"}),
            (39, {"can_map": not mapped}),
            (40, {"round": 0}),
            (40, {"masks": [0, 1 << 16]}),
            (-1, {"hits": True}),
            (-1, {"p": "0000000000000000"}),
            (-1, {"route": "unknown"}),
            (-1, {"plan_ns": 21}),
            (-1, {"request_ns": 20.0}),
            (-1, {"extra": 0}),
        ):
            trial = rows.copy()
            trial[i] = trial[i] | update
            bad.append(trial)
        for trial in bad:
            try:
                check(trial, groups, cases, mapped)
            except ValueError:
                continue
            raise AssertionError("accepted malformed worker")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helpers", type=Path, default=Path(__file__).parent)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--mapped", choices=("yes", "no"))
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    if not args.self_test and not args.files:
        parser.error("provide worker files or --self-test")
    if args.files and args.mapped is None:
        parser.error("select the expected capability with --mapped yes or no")
    groups, cases = load(args.helpers)
    if args.self_test:
        self_test(groups, cases)
        print("PASS synthetic parser controls")
    for path in args.files:
        with path.open("rb") as f:
            data = f.read(LIMIT + 1)
        require(len(data) <= LIMIT and data.endswith(b"\n"), "size or ending")
        rows = [
            json.loads(line, object_pairs_hook=groups.unique)
            for line in data.splitlines()
        ]
        check(rows, groups, cases, args.mapped == "yes")
        print(f"PASS {len(rows)} records {path.name}")


if __name__ == "__main__":
    main()
