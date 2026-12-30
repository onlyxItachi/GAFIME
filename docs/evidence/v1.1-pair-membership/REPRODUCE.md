# Verifying and repeating pb30a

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

The frozen protocol names A and the expected relation to B. The separate
arm receipt identifies both measured commits. The controller recorded
the 37-case proof digest after two untimed phases and before the first
timed pair. The public reader recomputes the timing results from worker
samples and compares them with the original controller summary. The
analysis digest below was generated during offline reconstruction.
Hashes identify bytes. They cannot establish execution or independent
registration time.

| Record | SHA-256 |
| --- | --- |
| Protocol manifest | `278e7f21c98d9db4737c6c306b801749e5d88aae0b8b8bda3f3ed5f059019937` |
| Frozen arms | `599fcbda3f03219a488622a6086ef8c2658ed6106bd8c29f6259a876389598a3` |
| Installation binding | `2ed1c8ecb8528114c77b4ecd65f817ff8294bfc926a5e3a04ec819f89c471507` |
| Before timing | `3d1175ee713b9221ee22bda25c81e43459b37437f90c65d97497db62fa96021a` |
| Historical summary, `--json` | `b1f1d515f329a10b0e8b82353fec6476f00cd0133b700155005644731b9abbd7` |
| Offline analysis, `--derived` | `16387f549dc27380abd93175642f8248e5932ca3cdfbf007b64516eba970d5fc` |

Both XZ files map relative names to original text in JSON. Use
`python3 -IB replay.py --extract NEW_DIRECTORY` to inspect them.
`raw/` contains the controller log, arm, installation and summary receipts and 24
original `rows/PHASE-ROLE.json` files. `runner/` preserves the frozen
manifest, README, plan, protocol, worker, controller and three helper
files. The additional `change.patch` gives the four-file source diff with
full blob IDs. No Git object availability on a particular remote is assumed.
With both commits in a trusted local checkout,
`python3 -IB replay.py --git LOCAL_CHECKOUT` also checks the direct parent relationship,
trees, changed paths and blob identities with lazy fetching disabled.

Each timed worker's `cases` array contains `ns` samples in
`[wall_ns, process_ns]` order. The clocks were `perf_counter_ns` and
`process_time_ns`. The public reader checks worker IDs, chronology,
launcher and installed artifact hashes, thread settings, case rotations,
validation identity and raw samples. It recomputes 16 cases × 2 clocks ×
6 call boundaries × 4 groups (A/B, both A/B order splits, X/Y).
`--derived` adds component sums, paired B minus A differences, omission
ranges, same-wheel and clock diagnostics, membership caps and the
matched-prefix contrast. `checks.py` rejects 37 mutations including
internally rehashed worker records. It also checks strict wins,
within-pair aggregation and the headline table.

### Optional link to the earlier study

With both studies available, save `--json` from the earlier
`v1.1-pair-replay` reader as `prior.json` and this reader's `--json`
as `current.json` in a scratch directory. Run the following there to
verify the historical link without executing an archived worker.

```bash
python3 -IB - <<'PYTHON'
from hashlib import sha256
import json
from pathlib import Path
old, new = [Path(n + ".json").read_bytes() for n in ("prior", "current")]
assert sha256(old).hexdigest() == "65f732ae04055bc1382de2f2409ec4d9060d687ac0874cfb513cc4bf92609d81"
assert sha256(new).hexdigest() == "b1f1d515f329a10b0e8b82353fec6476f00cd0133b700155005644731b9abbd7"
old, new = map(json.loads, (old, new))
assert old["binding"]["wheels"]["B"] == new["binding"]["wheels"]["A"]
assert old["proof"]["fallback"] == new["proof"]["fallback"]
print(old["comparison"]["AB"]["all"]["fallback"]["wall"]["warm"])
PYTHON
```

## Historical installation and host

The 12 phases ran on 30 December 2026 from 00:11:08 to 00:11:46 UTC.
These identifiers belong to the measured development revisions.

| Identity | A, X and Y | B |
| --- | --- | --- |
| Commit | `211055ac5c4e12d855a43819f77d97ef13d3c83b` | `d0ebc67f65bdbcbd5e415d413e6a338ed68fd419` |
| Tree | `40047a8b70749743a29450e4ec2a8773d6a2825c` | `c30c47d56eb278c912771a7a7f88445ef277bb50` |
| Git export SHA-256 | `22f3c28c1380ec8faf2fa27acfd144ee919f0235abec7e9e34fbcdead2df0120` | `59d0969e1877e7e7fab072abb5475c44498bd4f16d152bbc01bc2bbf6ff79391` |
| Wheel SHA-256 | `a8573590654412198d22522864799aaa77199f97803bd05d5e4099315db41c96` | `4f6d09841de5afbde226d1752c38cd284fb7260421cd7cb49dea123c9b5e5339` |
| Native extension SHA-256 | `e4a51d23e60093a063fd4c1d4ae3f0a3521b0d60415fa8c2cfcf616eb04cc63b` | `ecd6dffd88bbf1fb5180dbf9eb0c6688d1826f99f76431452eabab686092333e` |
| Build and smoke receipt SHA-256 | `ca40dc0448f630dfb65894e821dd51a04d98048f99f902c89b38bb240216be4c` | `ca9212c5749db00fe8705dcafc5e61f53b395d54e06756af57be9f70affe0cfc` |

The common Python package file-list digest was
`1d32e2690dbdde1874d2595a5ab122ba70c3fbe82c66e2d1005b3e2d9d7a4d99`.
The installation binding preserves the two build and smoke receipt hashes
and tool versions. Workers checked installed Python and native bytes
against the wheel and the executable mappings against the installed
extension. The historical controller also checked source exports and
default-feature smoke results. Offline inspection at packaging matched
both local wheel files and smoke receipt hashes to the binding. For
each arm, all 26 Python files and the native extension matched the
installed copies byte for byte.

The host reported AMD Ryzen AI 9 HX 370, Linux `7.0.0-56-generic`,
CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0. Both builds used maturin
1.16.0 and rustc 1.100.1 with LLVM 23.1.5. Workers used CPU 2, niceness
at least 12 and one thread per numeric pool. The analyze cache size was
one. The frozen README's residency shorthand refers to
`keep_in_vram=False`. The compiled CPU handle retained the input matrix.

Each phase ran under an advisory workstation lock, requesting 0.008 GiB
extra disk, 1.85 GiB RAM and 85 seconds, with 36 seconds per worker.
The longest recorded phase took 4.515 seconds. Minimum sampled available
RAM and free disk were 7.529 and 141.583 GiB. Private reconstruction
checked all guard logs and worker lines. Public replay checks the pinned
aggregates, margins and time windows. The lock coordinates participating
jobs and leaves ambient activity possible. Raw guard logs, wheels, host-specific
build scripts, smoke logs and installed environments are excluded. Offline
replay cannot observe hardware execution or verify those installations.

## Validation and model

Phase 00 ran the 16 measured cases on A then B. Phase 01 ran B then A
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
0.05 signal cutoff. Offline replay checks the dimensions and bounds of 1,149
retained hit counts and reconstructs 37 original decisions, including
the zero-draw convention. It cannot regenerate the hits independently.
Scoring used the same Core arithmetic. Full per-draw scores,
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
For the recorded order-only schedules, `opportunities` counts possible
product bypasses shared by both arms. For a value-dependent schedule
with a rank or adaptive MI order, `membership_cap` takes the repeated
key count. Each descriptor counts once even when scoring both metrics.
Zero or one draw, a nonfinite target, a unary-only family or no order
payload disables pair reuse.

### Source interpretation at B

All paths below are relative to `crates/gafime-cpu/src/kernels` at
`d0ebc67f65bdbcbd5e415d413e6a338ed68fd419`. The archived diff includes
the changes and direct test. It is separate from the timing harness.

- `precision/draw.rs` lines 222–270 require enough space for every column
  and the full target window. Indexed orders cannot establish dense pair
  keys. Lines 329–348 exclude nonfinite targets. Lines 368–397 map
  directed pairs to their own native slots. Lines 628–649 distinguish
  order-only requests from value schedules.
- `score_descriptor` at lines 653–733 binds pairs to the exact matrix,
  profile and row count. Both arms can bypass product construction on an
  order-only request. Other schedules rebuild the centered product in
  FP32 for FP32 and mixed data, FP64 for FP64. `published_pair` at
  lines 736–749 requires a matching directed key and a populated native
  slot. Its read never initializes the slot.
- `signal_axis` at lines 846–884 requires the paired length to equal the
  full draw length before publishing. A product that overflowed or lost
  rows cannot establish membership. Finite operands alone are insufficient.
  A failed reservation or a return before ordering can prevent publication.
- `precision.rs` lines 437–443, 462–498, 671–709 and 971–1015 show the
  owner check, shared scoring, Spearman scan bypass and adaptive MI
  borrow. A constant input can cause adaptive MI to return early and
  leave Spearman to its standalone scorer. Fixed MI keeps its own path.
  The public interface and permutation schedule are unchanged.
- `precision/draw/tests/pairs.rs` lines 144–200 check first use,
  reversed keys, mismatched lengths, unary keys and the full pair.
  Panic closures guard against copying and scanning on the published
  mixed product. This is source evidence. Offline replay runs no Rust tests.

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
