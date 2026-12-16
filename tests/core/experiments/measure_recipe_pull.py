"""Installed Core pull latency and equality against complete analysis."""

from time import perf_counter_ns, sleep

from gafime.recipes import RecipeAdmission, compile_recipes, generate_recipes

names = tuple(f"x{i}" for i in range(32))
recipes = generate_recipes(
    names, transforms=("identity", "log", "tanh", "square"), interaction_arities=()
)
rows = 8192
x = [[1 + ((r + 3) * (c + 7)) % 101 for c in range(32)] for r in range(rows)]
y = [(r * 19) % 83 for r in range(rows)]
budget = RecipeAdmission(rows * len(recipes))
print("trial,position,limit,pause_us,first_ns,complete_ns")
with compile_recipes(
    x, y, names, recipes, precision="mixed", admission=budget
) as handle:
    expected = handle.analyze()
    assert len(expected) == 128
    arms = [(0, 0), (1, 0), (16, 0), (64, 0), (16, 500)]
    for trial in range(10):
        for pos in range(len(arms)):
            limit, pause = arms[(pos + trial) % len(arms)]
            chunks = []
            start = perf_counter_ns()
            if limit:
                stream = handle.batches(limit)
                chunks.append(next(stream))
                first = perf_counter_ns()
                if pause:
                    while sum(map(len, chunks)) < len(expected):
                        assert budget.active_candidate_rows == 0
                        sleep(pause / 1e6)
                        chunks.append(next(stream))
                    assert next(stream, None) is None
                else:
                    chunks.extend(stream)
            else:
                chunks.append(handle.analyze())
                first = perf_counter_ns()
            end = perf_counter_ns()
            assert tuple(item for chunk in chunks for item in chunk) == expected
            assert budget.active_candidate_rows == 0
            print(trial, pos, limit, pause, first - start, end - start, sep=",")
