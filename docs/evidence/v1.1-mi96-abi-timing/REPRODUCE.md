# Independent replay of the resident MI96 measurements

## Running the reader

Copy this entire directory. The standard-library reader uses no installed
GAFIME package, GPU, compiler, account or network connection. Its default
path verifies the source and artifact identities, normalized capture
records, numerical controls, guard logs, chronological placement of
launches and reconstructed reports for CUDA `t96p3` and Radeon `t96p2`.
It also rebuilds the original console output for each. It compares the generated
Markdown with [RESULTS.md](RESULTS.md).

```sh
sha256sum --check SHA256SUMS
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --json
python3 -IB replay.py --tables
python3 -IB replay.py --readout cuda
python3 -IB replay.py --readout rocm
python3 -IB replay.py --schedule cuda ab0
python3 -IB replay.py --schedule rocm ab0
```

For an optional check against a local Git clone containing the historical
commit, use `python3 -IB replay.py --git "$repo"`. The check reads that
commit, its tree and the selected Git blob and SHA-256 identities in
[manifest.json](manifest.json). It disables lazy fetch and Git replacement
objects. It does not change the checkout. The historical source is
`e2f861ab53633b5b08c43a54c4f6c7c0de9d697b`, tree
`a53e5e68d8268aa0f4eff22447c3f8660e24b530`.

[checks.py](checks.py) tests the reader with copies of the records.
It bypasses the outer file digests in the semantic tests. Among the
corruptions are a missing worker call, an altered assignment, a different
loaded image, contaminated client counts, a nonempty compute list at
either endpoint, a signed MI zero, an incorrect permutation prefix after
rehashing all arms, an incorrect ABI estimate and a changed entry offset.
A missing study, a tag from an aborted trial and a missing failed start
are rejected. Synthetic contrasts test the gain, loss, A/A and tail rules.
Disagreement in one CUDA relative order or one Radeon triplet order
must veto an otherwise favorable comparison. A simulated extreme
sample must stay in the maximum.

## Measurement boundary and schedule

The [archived protocol](source/controller/PROTOCOL.md.txt) was part of the
hashed host inputs. Each backend has six fresh process groups in order
`ab0 aa0 ab1 ab2 aa1 ab3`. Each worker owns a separate process, one public
dynamic library and one matrix at a time. On CUDA the fixed positions
0, 1 use OFF, ON in A/B and OFF, OFF in A/A. Both startup orders occur
twice in A/B and once in A/A. On Radeon the fixed positions 0, 1, 2
use OFF, SKIP, FOLD in A/B and OFF, OFF, OFF in A/A. Radeon worker
startup cycles through all six permutations across launches. A hash of
the phase and case name determines case order. The first block determines
the order of worker setup within each case.

Every case has six blocks of nine calls on each worker. CUDA chooses
the first worker for each of the six blocks in the order 0, 1, 1, 0, 0, 1
or its complement, then runs the other worker. Radeon uses all
six permutations once per case, with each worker in each position twice.
For a two-position comparison in the three-worker study, both selected
workers come from the same original block. The third worker's calls stay
in that block for the other two comparisons. The invocation counts are
shared across these projections.

An observation in eager mode and two graph calls precede three warmups
on the measured route. The client poisons caller buffers and uses
`CLOCK_MONOTONIC_RAW` around one synchronous public `execute_v2`.
`CLOCK_THREAD_CPUTIME_ID` samples the calling thread around those wall
timestamps and includes polling. Poisoning, validation of returned words,
pipe traffic, setup, graph capture and teardown fall outside the wall
interval. Each measured result must match the original score words,
descriptor scatter, candidate IDs, output padding and flags. The client
checks the final eager result before freeing the matrix.

## Data and numerical checks

Each gate predates its timings and binds that backend's device and build
records. Both CUDA arms and all three Radeon arms agreed on the exact
native score and decision words exposed by their respective gates.

| Gate | Cases | Score snapshots | Mixed scalar checks | Largest absolute error | Significance prefixes |
|---|---:|---:|---:|---:|---:|
| CUDA [f96p4](cuda/gate.json.gz) | 47 | 116 | 614 | 3.33 × 10⁻¹⁶ | 78 |
| Radeon [hf96g1](rocm/gate.json.gz) | 56 | 127 | 667 | 1.11 × 10⁻¹⁶ | 138 |

The original mixed reference used a finite-pair scalar histogram and
long-double score. Only this diagnostic comparison permits an absolute
error up to 2 × 10⁻¹³. The reader compares stored scalar references and
native words. Each backend has its own reduction order. Nothing here
requires matching words between devices.

The [fixture checks](fixtures.py) rebuild seeded and explicit offset
fingerprints, masked label exchanges, the hidden-winner control and
inclusive prefix decisions. The Radeon record includes each separately
gathered observation and allows every full-family maximum to be rebuilt.
The older CUDA gate exposes maxima and prefix words. The reader can
recheck its comparisons against those maxima but cannot reconstruct
the individual gathered scores from that record.
A prefix uses `(1 + hits)/(1 + draws)` and includes exact ties. Some
explicit schedules repeat indices. The permutation calls belong to the
numerical gate and contribute no timing samples.

The original 13 timed cells carry the digest of their gate response.
Collection compared each fresh arm to that response before timing.
The additional short and triple cells carry one complete common proof
per launch. The replay checks their binary target fingerprints, sampled
histograms, graph flags and exact agreement across launches. The scalar
comparison covers every descriptor through 4,096 rows, then the first
two and last where present. It cannot certify all cells for all inputs.

| Case | Rows × features | Variation |
|---|---:|---|
| balanced | 81,923 × 48 | Binary target, one MI slot |
| balanced-eager | 81,923 × 48 | Same, with eager scoring |
| many | 81,923 × 48 | Many-valued target |
| interior | 81,923 × 48 | Three classes with centered middle |
| constant | 81,923 × 48 | One target value |
| fallback64 | 81,923 × 48 | Binary target, 64 bins |
| slots | 81,923 × 48 | Pearson, MI, R², MI |
| three-131 | 131,083 × 48 | Three classes with centered middle |
| hot-131 | 131,083 × 48 | Most feature values set to zero |
| rare-131 | 131,083 × 48 | A masked minority depends on descriptor |
| offcenter-131 | 131,083 × 48 | Third class away from middle bin |
| large | 1,048,583 × 8 | Binary target |
| large-many | 1,048,583 × 8 | Many-valued target |
| short | 1,025 × 8 | Binary target, overhead control |
| triples | 32,768 × 48 | 48 cyclic products of three centered columns |

The default configuration here is mixed, 96 bins and graph replay.
Each configuration in the plans lists profile, rows, columns, target
kind, feature mode, arity, metric count, bins and graph request. The
client files contain the deterministic input generator and implementation
of the timed region.

## Recomputing the screens

[paired.py](paired.py) implements the estimators independently of the
archived controller. For each block, divide the median of A's nine wall
samples by the median of B's nine. Take the median of the six block
ratios within each launch, then the median of the four A/B launch
ratios. Aggregate absolute times separately. Keep all calls, including
each block's first call. Compute the same ratios for thread CPU.

The screen starts with the larger of 1.02 and both symmetric A/A ratios
`max(r, 1/r)`. A gain requires every A/B launch to exceed that floor.
A loss requires every A/B launch below its reciprocal. In either case the
median CPU ratio and the two strata grouped by relative execution order
must agree in direction. On Radeon each of the six full order strata must
also agree. All other shifts are inconclusive. These descriptive screens
make no claim of statistical significance or independent repetitions.

Compute nearest-rank p95, maximum, stall count and first/rest ratio per
arm. The tail flag compares pooled B/A p95 against both 1.05 and the
symmetric pooled A/A p95 ratio. For exact binary64 replay, divide
the A/A p95s in microseconds as `r = B/A`, then take `max(r, 1/r)`.
Reversing the division directly changes the CUDA `interior` threshold
by one binary64 step, with the same decision. The tail flag also
requires a ratio above 1.05 in at least three A/B launches. The
machine-readable report includes each launch's p95s, absolute arm times,
paired wall and CPU ratios, the two A/A results, minima and maxima,
order strata and both tail profiles.

## Raw evidence and provenance

The compressed files contain compact, sorted-key ASCII JSON without a
terminal newline. A phase stores `runs[case].blocks` as lists of the form
`[execution_order, parent_span_ns, worker_0, worker_1, ...]`. Workers
are always stored in canonical position order. Each worker holds nine
`[wall_ns, thread_cpu_ns]` pairs and nine counters. In order these are
starting CPU number, ending CPU number, minor and major page faults,
voluntary and involuntary switches, user and system microseconds, and
cumulative maximum RSS in KiB. Resource counters include work around
the measured calls. Equal CPU endpoints cannot exclude migration.

Each placement row contains the ABI's estimated device peak bytes,
then host address residues modulo 4096 for the public function, opaque
matrix, X, Y, descriptors, score output and ID output. The function offset
must be stable per library and the estimate must agree for each shape.
These are neither physical addresses nor a measured allocation peak.
Each phase and case has two context samples. The host vector holds two
CPU clock readings in kHz, load average times 1,000 and AMD busy percent.
The AMD memory vector holds system-wide VRAM and GTT bytes. External
CUDA compute and KFD counts must be zero at every sampled point.

The start and finish records in each adjacent text file are the original
guard output. Its T96 line binds the original compressed and decompressed
digests, size and duration. The guard used a campaign lock and a shared
workstation lock. The collector also checked an ancestor held each lock.
The inner alarm was 70 seconds, outer guard limit 75 seconds and offline
ceiling 80 seconds. Guard starts required an additional 1 GiB above the
disk margin after the 0.01 GiB reservation, at least 3 GiB RAM after a
3.8 GiB reservation and ten-second memory pressure below 2%. Guard
measurements are sampled. Desktop graphics activity remains possible.

The two failed starts have separate summaries and original log hashes
in the manifest. The rejected `t96p1-rocm-ab0` and `t96p2-cuda-aa0`
launches returned 1 with zero timing samples. No phase from the
incomplete CUDA `t96p2` study contributes to the reported estimators.

Before packaging, the original reader verified each full capture against
its sealed report, matching device, payload files and common boot hash.
The only edit to each timing JSON and the corresponding replayed report
is replacing the boot hash with `within-study`. The original guard hashes
therefore differ from the public file hashes. The manifest records both
sets of digests. Its public report digest is computed directly from the
original sealed report after that one substitution. The public reader
must derive exactly this digest from the released observations. It
cannot independently recover the boot identity, authenticate an original
private log, inspect the original machine or certify a new execution.

Each manifest entry under `captures` binds three different SHA-256
digests. `original_report` identifies the complete private canonical JSON.
`public_report` covers the reconstructed canonical JSON after boot
redaction. `original_readout` covers the historical console output. The
reader reproduces the latter byte for byte using the original seal in
its first line. Use `--readout cuda` or `--readout rocm` to print it.
The `--json` option instead prints both public reports together,
indented for inspection. To hash either entry, serialize it with
`json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()`.
The command does not reproduce either private boot hash.

## Captured sources and future reproduction

The manifest identifies the public library bytes, normalized Release
commands, kernel and launcher build inputs, fixed source revision and
host translation units. CUDA used NVCC and ptxas 13.5.37 targeting
SM89 with `GAFIME_CUDA_LOCAL_MI_FOLD96` OFF or ON. Radeon used ROCm
10.2, AMD Clang 24.0.0git and gfx1150 with `GAFIME_ROCM_LOCAL_MI96`
off, skip or fold. Both clients used GNU C++ 15.2.0, no fast math and
no host contraction. GPU arithmetic follows the compiler recipe for
each library.

The controller files are inert source snapshots for provenance. The
reader reverses two generic prefixes in the path exclusion checks before
validating their original digests. The private environment, scheduler,
build directories, DSOs and helper modules are excluded. Their original
digests are retained. The archived controller snapshots remain inactive
during replay.

To reproduce the client on a reserved machine, use the matching historical
checkout and toolchain. Take the normalized argument arrays from
`pins[arm].recipe` in the CUDA gate or `builds[arm].recipe` in the
Radeon gate. Substitute the toolkit prefix for `<toolkit>` or `<hip>`,
preserve argument boundaries, and append `-S src/cuda` or `-S src/rocm`
and `-B` with a fresh build directory per arm. Build `gafime_cuda_v1`
or `gafime_rocm_v1`. The experimental builds also built and ran
`gafime_cuda_mi_fold96_test` or `gafime_rocm_mi96_test` through their
corresponding CTest tests `gafime_cuda_mi_fold96` and `gafime_rocm_mi96`.
Record the new commands and payload hashes.

Copy the [CUDA client](source/cuda.cpp.txt) or
[Radeon client](source/rocm.cpp.txt) to `client.cpp`. Copy
`swapi.hpp.txt` and `witness.hpp.txt` from `source` without the final
`.txt`. Radeon also needs `hip_order.hpp.txt` renamed the same way.
Supply the three pinned ABI headers from `src/common` in that checkout.
Use the host flags from the manifest in the listed order, including
the final output name `client`. The stored `probe` digest identifies
that executable after renaming. Check the original environment choices
in [run.sh](source/controller/run.sh.txt) before a new measurement.

The schedule option emits tab-separated worker position, action and
argument. Start a new process running the client with one absolute public
library path for each start action. Read the device JSON first. For
each send action write the indicated command and read one JSON response
before proceeding. Stop sends `quit` and expects successful exit. The
original launcher also checked affinity, mapped file identity, exact
answers, telemetry and guard admission. New output requires a fresh
admission decision and its own record.
