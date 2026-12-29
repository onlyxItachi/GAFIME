# Replay and measurement design

[Interpretation](README.md) · [Generated tables](RESULTS.md) · [Pins](manifest.json) · [Follow-up plan](sw29b/PROTOCOL.md)

## Offline replay

Run from this directory with Python 3.11 or later. Only the standard
library is used. The commands do not compile code, load a payload,
access the network, write a cache or start a GPU.

```bash
python3 -IB replay.py
python3 -IB checks.py
```

With all three Git objects already present in a local clone, optionally run

```bash
python3 -IB replay.py --repo "$GAFIME_CHECKOUT"
```

The Git option reads the exact trees and verifies the path differences
under the selected backend, common headers and CMake inputs. It also
checks the ABI header digests. Current checkout contents are irrelevant.
Use `replay.py --table` to emit the regenerated Markdown to standard output.

The loader checks the pinned [manifest](manifest.json), bounded XZ
streams, original per-file seals, unmodified gzip receipts and canonical
JSON. It reconstructs case identities, order, launch windows, build
records, stored IEEE score words, corrected maxT decisions, paired trial
schedules, summary tables and small explicit row schedules. It verifies
the final decisions from the stored maxima. Per-prefix and per-call
assertions were executed live. Their intermediate score tables were
not retained. [Negative controls](checks.py) alter in-memory copies after
the integrity checks, including a planted tie, switched arms, protocol
drift and truncated trials. Synthetic timing examples test the screens.

## Source and build identity

| Role | Git commit | Tree |
|---|---|---|
| A · CUDA | `8741c80b615238910a020ecff42185e94037f9ef` | `fba4894682021b0f95231f75b62336fdc4c5a816` |
| A · HIP | `7f7c178c25e5236e092402dedf4e8697669f9d46` | `90ff5d6b9670750d8942350ebd291631569c7526` |
| B · both | `2d0980bd50dbde79e4856b442b68fc79566ec832` | `879ccf8f404a4c42d27dfa84d3e2103ed9fcef21` |

The native input differences for each comparison are
[src/common/gpu_abi_impl.hpp](../../../src/common/gpu_abi_impl.hpp)
and the corresponding [CUDA](../../../src/cuda/precision_launcher.cu) or
[HIP](../../../src/rocm/launcher.hip) launcher. Resolve those links at
the indicated commit for the measured version. The source revision also
contains a Metal change outside both builds.

For each reference the manifest `native` tuple gives tree ID, source
archive SHA-256, build checksum-list SHA-256 and payload SHA-256 in that
order. The gate includes actual file digests and the hashes of normalized
arguments, compiler information and exported symbol names. The matched
builds compared those three hashes, checked the binary before and after
each phase and resolved all ten public ABI 1.1 numeric functions in
the intended shared object. Process mappings checked device/inode and
path against the expected library. The packet includes the
[exact C++ client](sw29a/probe.cpp.txt) and header digests. Machine-local
launch scripts and binaries stay outside this packet. Their digests,
raw timings and case definitions provide provenance. Rechecking receipt
identities is distinct from independently reproducing a binary.

The workstation ran Linux on a Ryzen AI 9 HX 370. Workers had two
allowed logical CPUs. CMake 4.5.1, Ninja 1.13.2.git.kitware.jobserver-pipe-1
and GNU C++ 15.2.0 were common to both Release targets. The graph request
and hardware fields are explicit in the raw records.

| Backend | Device | Build specifics |
|---|---|---|
| CUDA | RTX 4060 Laptop, sm_89 | CUDA 13.5.37, `GAFIME_CUDA_ARCHITECTURES=89-real`, `GAFIME_CUDA_RT_BUILD_MODE=off` |
| HIP | Radeon 890M, gfx1150 | ROCm 10.2, AMD clang 24.0.0git, `CMAKE_HIP_ARCHITECTURES=gfx1150` |

## Two sibling studies

[sw29a](sw29a/samples.json.xz) holds the two original gates and twelve
timing phases. [sw29b](sw29b/samples.json.xz) holds twelve fresh timing
phases. Each follow-up references its original gate by canonical JSON
SHA-256. The protocol file SHA-256 is `89486e86267a795115f1d6ed6f977308adab073f7b51df241f7228d7ef84d908`.
The SHA-256 of the canonical filename-to-digest mapping for the protocol,
controller, wrapper and schedule is `a3b1e1ff9b12b77b215f98017e6b3498fc79379ff4ee2a705e76fdd5e1602acd`.

Each archive contains `checksums` and `raw` indexed by backend and phase.
The latter stores the exact original gzip bytes as Base64. No pickle,
native binary, private log or path-based extraction is involved. The
compact guard summary records outer UTC windows, minimum available
memory and storage, and before/after accelerator samples. CUDA samples
are utilization %, allocated MiB, W and °C. HIP samples are busy %.
These endpoints cannot resolve per-call activity. Within each phase,
`context` contains initial and final CPU frequencies in kHz for the two
allowed CPUs, one-minute load times 1,000 and integrated GPU busy %.

A schedule entry gives the case name, parameters, initial worker and
first-worker sequence. Parameters are profile (1 fp32, 2 mixed, 3 fp64),
rows, columns, draws, graph-request bit, workload, operation, 64-bit
seed and repetitions. The [replay](replay.py) reconstructs the exact
per-phase order. Seeds are 201 unless overridden below. Widths are
deliberately small enough to isolate host preparation and expose its
dilution under a wider score family.

| Workload | Rows × columns | Draws | Stimulus |
|---|---:|---:|---|
| 0 · narrow | 65,537 × 3 | 7 | Pearson, signed perfect anticorrelation, seed 2⁶⁴−1 |
| 0 · long / explicit | 131,077 × 2 | 5 | Pearson, same rows, values and permutations |
| 0 · short | 1,025 × 2 | 5 | Small-call control |
| 1 · tie | 256 × 3 | 3 | MI96. Columns 0–1 selected. Column 2 equals the first shuffled target |
| 2 · wide / complete | 65,537 × 8 | 3 | Pearson, R² and MI96 on unaries plus all unordered pairs |
| 2 · mixedfamily | 257 × 5 | 5 | Same metrics, all unaries and pairs, seed 2⁶³ |
| 3 · nonfinite | 67 × 3 | 5 | MI96 with NaN and both infinities in target, seed 2⁶⁴−2 |
| 4 · singleton | 1 × 2 | 3 | MI96 with negative zero, seed 0 |
| 5 · minority | 65,539 × 3 | 5 | MI96 with one late positive among signed zeros |

## Correctness and timing boundaries

The client uses an independent 64-bit row-index schedule and gathers
each target. It installs that target through a public update, scores
the entire family and computes one maximum per draw and metric.
Pearson uses absolute scores. R² and MI use their values directly.
Hits include equality. The corrected result is `(hits + 1) / (draws + 1)`
in the result precision. Balanced small integer targets with one final
zero in the odd-row covariance cases keep sums and sums of squares
exact through these input sizes. This protects the reference comparison
against reordering of those moments. It does not establish that
recomputing moments after an arbitrary shuffle preserves close ties.

The gate tests all draw prefixes against implicit and explicit
significance calls. Alternate gathers use one repeated source row on
the tie case and alternate repeated draws with bijections on the
mixed-metric cases. The target is restored and scored again. Gate
fingerprints cover feature bytes, target bytes and uint64 shuffle
indices using FNV-1a. They aid reproducibility. Integrity of the
archived files uses SHA-256. The replay rebuilds all 36 small case
schedules and the planted tie inputs. Large-case full permutations are
checked at collection time.

Each process opens exactly one trusted absolute library path. A/B
uses the baseline and candidate. A/A uses independent processes with
identical baseline bytes. Setup, upload, validation and two untimed
warmups precede the blocks. Operations 0 and 1 time the synchronous
permutation call with implicit and explicit offsets respectively.
Operation 2 includes the ordinary observation and passes its scores
directly into implicit significance. The interval includes small client
protocol assignments, internal scratch allocation, host shuffle or
gather, backend work, result return and restoration. Optional graph
capture or recapture in this sequence is inside the interval. Allocation
of client outputs, poisoning, comparisons, pipes and final verification
are outside.

Raw rounds are `[first, pair_wall_ns, left, right]`. The last two fields
always preserve arm order regardless of execution order. Each call is
`[CLOCK_MONOTONIC_RAW ns, CLOCK_THREAD_CPUTIME_ID ns]`. The outer pair
span includes communication. For each arm separately, reduce each
block by its median, each launch by its six block medians and the
four A/B launches by their median. For ratios, first divide the two
block medians, then take the launch and across-launch medians. A/A has
two launches. The initial study used two repetitions for long,
explicit, wide and complete, seven for short and three otherwise.
The [repeat](sw29b/PROTOCOL.md) used nine. Its rule considers both
worker orders, thread CPU and A/A variation. Tail p95 uses nearest
rank. No launch or long call was removed.

## Fresh physical investigation

Use trusted local source objects and a supported host with appropriate
resource and device isolation. Build one matched backend at a time from
clean source archives using `cmake -G Ninja -DCMAKE_BUILD_TYPE=Release`
and the settings above, selecting `src/cuda` or `src/rocm` as the CMake
source and `gafime_cuda_v1` or `gafime_rocm_v1` as the target. For HIP
point the HIP compiler and its ROCm root, library and HIP flags at the
same ROCm installation. Use a fresh scratch directory. Set `payload` to
the absolute path of one trusted built library and `packet` to this
evidence directory. From that scratch directory the client can be
built and exercised as follows.

```bash
set -eu
candidate=2d0980bd50dbde79e4856b442b68fc79566ec832
for header in gafime_gpu_abi.hpp gafime_gpu_internal_abi.hpp precision_abi_smoke_adapter.hpp
do
    git -C "$GAFIME_CHECKOUT" show "$candidate:src/common/$header" > "$header"
done
cp "$packet/sw29a/probe.cpp.txt" probe.cpp
g++ -std=c++20 -O2 -DNDEBUG -fno-fast-math -ffp-contract=off -frandom-seed=sw29 \
    -Wall -Wextra -Werror -I. probe.cpp -ldl -o probe
printf '%s\n' 'gate 2 256 3 3 0 1 0 201' end quit | ./probe "$payload"
```

This example exercises only the hidden tie. For a fresh paired run,
start two long-lived clients, consume their device records, issue
`gate` or `warm` followed by the first eight case parameters, and read
the resulting proof. The gate expects `end`. Warm cases accept
`time N` commands for each block, in the recorded order, followed by
`end`. Each command returns one line except `quit`. Wait for each
response before issuing the next command. Keep inputs, client bytes,
hardware, clocks policy and order matched, compare all proofs and keep
failed or adverse observations visible. Fresh runs have their own
provenance and must never replace these historical receipts.
