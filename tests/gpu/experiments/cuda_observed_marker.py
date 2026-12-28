r"""Check Nsight Systems node traces for cuda_observed_marker.cpp.

From a Linux checkout, set lib to the absolute path of the unmodified CUDA
payload. Run in a fresh directory for each build, under the GPU supervisor.

    set -euo pipefail
    src=tests/gpu/experiments/cuda_observed_marker
    out=$(mktemp -d)
    export LD_LIBRARY_PATH="$(dirname "$lib")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    test -z "${LD_PRELOAD:-}"
    c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -Isrc/common \
        "$src.cpp" "$lib" -o "$out/check"
    ldd "$out/check" | grep -F "$lib "
    sha256sum "$lib" "$out/check" "$src.cpp" "$src.py" > "$out/inputs"
    "$out/check" > "$out/direct"
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --stats=false \
        --cuda-graph-trace=node --export=sqlite --output="$out/graph" \
        "$out/check" > "$out/profiled"
    grep '^observed ' "$out/profiled" | cmp - "$out/direct"
    sha256sum -c "$out/inputs"
    python3 -IB "$src.py" "$out/graph.sqlite"

For the 6577d07f control only, append --historical-6577d07f. Compare the
two direct outputs byte for byte. Both should pass the score checks. The
old graph still uses cached ranks on the marked request. Its eager call
uses direct ranking, as does the new graph. No timings are inferred.
"""

import argparse
from pathlib import Path
import sqlite3


def verify(kernels, events, historical):
    # Only the initial eager call builds ranks. Each of the three states
    # then submits an eager score followed by two graph scores.
    cached = "spearman_kernelIfddLb1ELj1EE"
    direct = "spearman_kernelIfddLb0ELj0EE"
    expected = [("build_target_ranks_kernelIfEE", False)]
    for marker in (0, 1, 0):
        expected.append((direct if marker else cached, False))
        graph_score = direct if marker and not historical else cached
        expected.extend([(graph_score, True)] * 2)

    graphs = []
    for (name, graph, node), (symbol, captured) in zip(kernels, expected, strict=True):
        if symbol not in name or bool(graph) != captured or bool(node) != captured:
            raise ValueError(
                f"expected {symbol} graph={captured}, got {name} {graph} {node}"
            )
        if captured:
            graphs.append((graph, node))
    groups = 1 if historical else 3
    if (
        graphs[::2] != graphs[1::2]
        or len({g for g, _ in graphs}) != groups
        or len(set(graphs)) != groups
    ):
        raise ValueError(f"unexpected graph reuse {graphs}")
    launches = ["cudaGraphLaunch"] * (6 // groups)
    expected_calls = (["cudaGraphInstantiate"] + launches) * groups
    if events != expected_calls:
        raise ValueError(f"unexpected graph calls {events}")
    print("Verified one rank build, nine scores and", groups, "graph instantiation(s).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--historical-6577d07f", action="store_true")
    args = parser.parse_args()
    uri = args.trace.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as db:
        kernels = db.execute("""
            SELECT s.value, k.graphId, k.graphNodeId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.mangledName
            WHERE s.value LIKE '%spearman_kernel%' OR s.value LIKE '%build_target_ranks_kernel%'
            ORDER BY k.start
        """)
        events = db.execute("""
            SELECT s.value, r.returnValue
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
            WHERE s.value LIKE 'cudaGraphInstantiate%' OR s.value LIKE 'cudaGraphLaunch%'
            ORDER BY r.start
        """)
        calls = []
        for name, status in events:
            if status != 0:
                raise ValueError(f"{name} returned {status}")
            calls.append(name.split("_v")[0])
        verify(kernels, calls, args.historical_6577d07f)


if __name__ == "__main__":
    main()
