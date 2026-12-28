# CUDA graph replay across a permutation marker

One upload, one immutable descriptor generation, two continuous unary columns,
512 finite rows and one Spearman metric in ABI 1.1 mixed precision.
The [consumer](../../../tests/gpu/experiments/cuda_observed_marker.cpp)
changes the pending permutation count from zero to one and back to zero.
Each step calls observed scoring eagerly, then twice with graph execution.
There are no permutation draws in this probe. The expected scores are
exactly −1 and 0. Each build produced the same nine lines with and without
instrumentation, SHA-256
`1d541a8f20664c0a042bd4d51eb8d8dc85bacbba6f074579399a7725ad78df3d`.

| Payload | Eager dispatch | Graph dispatch | Instantiations | Graph launches |
|---|---|---|---:|---:|
| `6577d07f` | cached → direct → cached | cached → cached → cached | 1 | 6 |
| `aabd1482` | cached → direct → cached | cached → direct → cached | 3 | 6 |

Both traces have one target rank build. The old graph reused the initial
kernel when the marker changed, even though the eager scorer had switched.
Here that policy mismatch is invisible in score tolerances. The new graph
replays twice per state and keeps the original rank buffer available when
the unmarked request returns. Recapture on a transition has a cost. This
test establishes dispatch identity and makes no timing claim.

## Reproduction

Use Linux, a 4060 Laptop GPU (sm_89), CUDA 13.5.37, driver 620.70.10,
C++ 15.2.0 and Nsight Systems 2026.1.3.425. Configure `src/cuda` separately
at each recorded revision with Ninja, Release, `GAFIME_CUDA_ARCHITECTURES=89-real`,
`GAFIME_CUDA_RT_BUILD_MODE=off` and `GAFIME_CUDA_BUILD_TESTS=ON`. Build
the shared library. From probe revision `47105fcc` follow the
[node trace instructions](../../../tests/gpu/experiments/cuda_observed_marker.py)
for each absolute library path. The profiled processes ran on CPUs 2 and 3.
Use the historical option only for the first payload.

[events.json](events.json) records the selected SQLite rows in start order
(kernel symbol, graph ID and node ID), successful graph API calls stripped
of version suffixes, common stdout, source identities and artifact digests.
The original traces contain additional machine metadata and are excluded.
Replay the recorded dispatch assertions offline from the checkout root.

```bash
python3 -IB - <<'PY'
from pathlib import Path
import json, runpy

record = json.loads(Path("docs/evidence/v1.1-cuda-marker/events.json").read_bytes())
verify = runpy.run_path("tests/gpu/experiments/cuda_observed_marker.py")["verify"]
for trace, old in zip(record["traces"], [True, False], strict=True):
    verify(trace["kernels"], trace["calls"], old)
PY
```
