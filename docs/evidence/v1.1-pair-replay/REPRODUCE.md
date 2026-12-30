# Verifying and repeating pair30a

## Offline verification

Use CPython 3.11+ with standard-library LZMA from this directory. These
commands work without wheels, a checkout, network access or devices.
The verifier treats all archived files as data.

```bash
set -euo pipefail
sha256sum --check SHA256SUMS
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --tables | cmp - RESULTS.md
python3 -IB replay.py --json | sha256sum
python3 -IB replay.py --derived | sha256sum
```

The original controller recorded the protocol before fixing B. Its separate
arm receipt bound both sources before the measurement series. After both
validation phases, the controller recorded the 35-case proof digest before
starting timing. The independent analysis uses only primary worker records
to calculate comparisons. The public reader checks its output against the
separately recorded independent result. Hashes identify bytes and cannot
independently establish execution or the time of registration.

| Record | SHA-256 |
| --- | --- |
| Protocol manifest | `bf254d7f6a00062cc28b158f7a2580f599301fd1492a694d3869ca0ab4b2cd5a` |
| Frozen arms | `b28e66a94196d65a4b93292423cbeeee7924f116cca47f8a3f51f7914dc4b484` |
| Installation binding | `4a4789a3a9e61a2acbe85fa2f83e4a781f9b65af05c83583eeea33e9e810863c` |
| Before timing | `75b37b8367d87a40b5b15a532861198034d7ea1dc2c124dc5518bed980f24d3e` |
| Historical summary, `--json` | `65f732ae04055bc1382de2f2409ec4d9060d687ac0874cfb513cc4bf92609d81` |
| Independent analysis, `--derived` | `0595638955ad947102f262c1c6093069515c188c7db43695eeca773ac735b556` |

Both XZ files map relative names to original text in JSON. Use
`python3 -IB replay.py --extract NEW_DIRECTORY` to inspect them.
`raw/` contains the arm, installation and summary receipts plus the 24
original `rows/PHASE-ROLE.json` files. `runner/` preserves the frozen
manifest, README, plan, protocol, worker, controller and three helper
files. The additional `change.patch` gives the four-file source diff with
full blob IDs. No Git object availability on a particular remote is assumed.
With both commits in a trusted local checkout,
`python3 -IB replay.py --git LOCAL_CHECKOUT` also checks the trees, changed
paths and blob identities with lazy fetching disabled.

Each timed worker's `cases` array contains `ns` samples in
`[wall_ns, process_ns]` order. The clocks were `perf_counter_ns` and
`process_time_ns`. The public reader checks worker IDs, chronology,
launcher and installed artifact hashes, thread settings, case rotations,
validation identity and raw samples. It recomputes 14 cases × 2 clocks ×
6 call boundaries × 4 groups (A/B, both A/B order splits, X/Y).
`--derived` adds component sums, paired B minus A differences, omission
ranges and the phase 10 and matched-prefix diagnostics. `checks.py`
rejects mutations including internally rehashed worker records.

## Historical installation and host

The 12 phases ran on 29 December 2026 from 23:28:16 to 23:31:22 UTC.
These identifiers belong to the measured development revisions.

| Identity | A, X and Y | B |
| --- | --- | --- |
| Commit | `d1238961f1496d72489f715382d1f2817a944827` | `211055ac5c4e12d855a43819f77d97ef13d3c83b` |
| Tree | `7ccf65ea318d02be08c0f9f66db092e5023a8955` | `40047a8b70749743a29450e4ec2a8773d6a2825c` |
| Git export SHA-256 | `ca802ad489fe57f4ed4e6aa36f0db65eff5d44a2b12880a04ef468a3af0ede95` | `22f3c28c1380ec8faf2fa27acfd144ee919f0235abec7e9e34fbcdead2df0120` |
| Wheel SHA-256 | `ea77bedcc78ab7616da8906d13ccc9da592d741ec4d627205a80097f299bae05` | `a8573590654412198d22522864799aaa77199f97803bd05d5e4099315db41c96` |
| Native extension SHA-256 | `2c1ae2fead87bc38f642f90615f8509fb34ede7729dcf943549c10d3b5c8e305` | `e4a51d23e60093a063fd4c1d4ae3f0a3521b0d60415fa8c2cfcf616eb04cc63b` |

The common Python package file-list digest was
`1d32e2690dbdde1874d2595a5ab122ba70c3fbe82c66e2d1005b3e2d9d7a4d99`.
The installation binding preserves the two build and smoke receipt hashes
and tool versions. Workers checked installed Python and native bytes
against the wheel and the executable mappings against the installed
extension. The historical controller also checked source exports and
default-feature smoke results.

The host reported AMD Ryzen AI 9 HX 370, Linux `7.0.0-56-generic`,
CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0. Both builds used maturin
1.16.0 and rustc 1.100.1 with LLVM 23.1.5. Workers used CPU 2, niceness
at least 12 and one thread per numeric pool. The analyze cache size was
one. The frozen README's residency shorthand refers to
`keep_in_vram=False`. The compiled CPU handle retained the input matrix.

Each phase ran under exclusive workstation guards, requesting 0.008 GiB
extra disk, 1.85 GiB RAM and 85 seconds, with 36 seconds per worker.
The longest recorded phase took 4.162 seconds. Minimum sampled available
RAM and free disk were 8.278 and 141.697 GiB. The original private replay
checked all guard logs and worker lines. Public replay checks the pinned
aggregates, margins and time windows. Raw guard logs, wheels, host-specific
build scripts, smoke logs and installed environments are excluded. Offline
replay cannot observe hardware execution or verify those installations.

## Validation and model

Phase 00 ran the 14 measured cases on A then B. Phase 01 ran B then A
on 21 other cases. Eighteen cross FP32, mixed and FP64 with product
overflow, tied and signed-zero inputs, duplicate metric requests, and
nonfinite targets. Three check the last eligible slot, the first size
without that slot and a larger indexed case. Validation included retained
and fresh reports, target reversal and restoration. Each timed proof
matched the corresponding untimed proof.

A separate handle with significance disabled repeated adaptive screening
for each independently shuffled target. The worker compared finite
per-metric maxima inclusively, using absolute Pearson and Spearman
strengths. It checked profile-typed add-one p-values and the default
0.05 signal cutoff. The original 960 metric cells and 35 original decisions
can be checked from the retained hit counts, including the zero-draw
convention. Scoring used the same Core arithmetic. Full per-draw scores,
the native p-value row order and replacement-target hit matrices are
absent. Replay checks recorded digests and decisions within those limits.

For the x86-64 capacity model, let `q` be the row count times the
per-row rank bytes (four for FP32, eight otherwise, zero without ranks)
plus one byte **per row** for adaptive MI if requested. Reserve 32 bytes
from 16 MiB, then `min(draws,32) * q` for targets and `80 + q` per
physical column plus one extra such slot for ranks without labels.
Remaining whole slots are bounded by the 4,096 total slot limit and
the possible directed keys. The first-slot margins are +422 bytes at
12,097 rows and −964 at 12,098. This model excludes matrix caches and
scratch space.

The worker fixtures used NumPy seed 201. The ordinary planner and
significance seed was 201, with 62 for the wide cases. The reader verifies
the first matching sparse seed and common shortlist permutation
`[3, 2, 0, 1]`. Adaptive and fixed-width MI used a setting of 96 bins.
There was one repeat and no bootstrap.

The worker encoded directed pair `(a,b)` as
`a * (columns - 1) + b - int(b > a)`. A negative code stores
`-1 - key` for a filtered pair. The verifier decodes the schedules,
rejects wrong pools, duplicate unordered pairs and incorrect filtering,
then subtracts distinct eligible keys from eligible occurrences.
Only requests limited to Spearman or adaptive MI can use repeats. Zero or one draw, a nonfinite
target, a unary-only family or no order payload disables reuse.

## Repeating the workload

A new study requires its own artifact, resource and execution receipts.
Review the extracted code. Use fresh exports of the two commits and
separate clean Cargo targets. Build default Core with
`maturin build --locked --offline --release --interpreter "$PY" --out "$out/dist"`
on the recorded toolchain. Install one wheel in each arm's separate
`$out/env` with the versions above. Verify the source, wheel and installed
hashes, equal Python and toolchains, differing native modules and installed
smoke results. Rebuilt hashes may differ from the historical ones.

The private controller expects local operations infrastructure. The
portable unit of repetition is the extracted `worker.py`. Each invocation
uses the corresponding absolute wheel path, installation root and commit.
Set `runner` to the absolute extracted runner directory. Use a clean
environment without loader overrides or inherited `GAFIME_*` variables,
under local resource controls. One invocation has this form.

```bash
cd "$out"
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export POLARS_MAX_THREADS=1 MKL_NUM_THREADS=1 GAFIME_V1_ANALYZE_CACHE_SIZE=1
timeout 36s nice -n 12 taskset -c 2 env/bin/python -IB "$runner/worker.py" \
  "$phase" "$role" "$commit" "$wheel"
```

Use `plan.json` in order, with integer phases 0–11 and each role in
the listed order. Save stdout and launch times separately per worker.
Check both validation phases for exact agreement before any timing.
Use one exclusive guard per adjacent process pair. Follow `study.py`
for binding, comparison and failure checks. The archived data remain
the historical record. A fresh worker's JSON alone lacks launcher and
guard receipts.
