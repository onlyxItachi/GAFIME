# Direct target shuffling for GPU maxT

A copied host target can go through the same Fisher–Yates swaps as an
index array. This removes one index vector and the final indexed gather
on implicit draws. On two devices, the [primary workload](protocol.md)
favored this change in all four process pairs. **The explicit-offset
control on ROCm went the other way in all four pairs.** Keep that
counterexample when deciding which workloads to repeat.

[All cases and both clocks](summary.txt) · [Process pairs and tails](pairs.csv) ·
[Case definitions](design.py) · [Measured probe](probe.cpp) ·
[Original receipts](raw/hs31a) · [Attempt history](windows.json)

## Measured boundary

One synchronous, warm native ABI 1.1 maxT call on an uploaded matrix.
The primary case uses 65,537 rows, three unary Pearson candidates, seven
implicit draws, seed 2⁶⁴−1, mixed precision and no graph request.
Both arms include host preparation of all draws, target updates, scoring,
the full-family maximum per metric, inclusive correction, restoration and
return. Timings exclude initial matrix allocation and upload, compilation,
client startup, schedule construction by the test, result checks and I/O.
The `complete` variant adds ordinary native observation inside the clock.
This experiment measures neither individual kernels nor Python workflows.

Wall time in µs. Ratios above one favor B. In A/A each worker loads A.

| Device and case | A | B | Paired A/B | Range over four pairs | A/A 0, 1 | Blocks favoring B |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| RTX 4060 Laptop, primary | 2288.23 | 2054.11 | 1.113 | 1.076–1.116 | 1.007, 0.990 | 22/24 |
| Radeon 890M, primary | 3696.75 | 3507.92 | 1.051 | 1.023–1.073 | 1.014, 1.004 | 20/24 |
| RTX 4060 Laptop, explicit | 2124.38 | 2402.80 | 0.947 | 0.853–1.153 | 1.096, 1.002 | 7/24 |
| Radeon 890M, explicit | 3654.09 | 3704.31 | 0.961 | 0.953–0.977 | 1.071, 1.045 | 8/24 |

- The narrow FP32/FP64 comparisons also favored B in all four pairs on
  both devices. On the primary, even the smallest paired ratio exceeded
  both A/A ratios and their reciprocals. Individual blocks still reversed.
  CUDA primary block ratios ranged from 0.551 to 2.567. Radeon primary
  ranged from 0.918 to 1.137. The two control pairs give only a limited
  estimate of run-to-run variation.
- Explicit uses a different workload from primary. Its matched implicit
  counterpart is `long`, with 131,077 rows, two Pearson unaries, five
  draws and seed 201. Both receive the same target order. CUDA explicit
  excludes the new swaps. HIP explicit no longer allocates the otherwise
  unused order vector. The measured HIP loss warrants a fresh paired
  study. The A/A variation is large on this case, and these observations
  do not isolate the cause. CUDA explicit with a graph request also
  favored A at the median (0.990, range 0.937–1.055).
- The mixed `wide` case uses eight unaries and all 28 pairs with Pearson,
  R² and fixed-bin MI over 65,537 rows and three draws. Its ungraphed
  range crosses one on both devices. `complete` medians are close to 1.03
  with larger A/A excursions. The HIP `short` 1.020 ratio falls inside
  control variation. `minority` uses MI and a lone nonzero target. CUDA
  ungraphed includes a losing pair there. Avoid a universal speed claim.

Each timed phase starts a fresh pair of processes pinned to CPUs 2 and 3.
The [paired process excerpt](paired-process.txt) shows the separate
library checks, counterbalanced visits and two-way pipe protocol. Each
case has a fresh resident handle per arm. After correctness checks and two
warm calls, six blocks execute sequentially, three in each order. Each arm
contributes 2, 3 or 7 calls per block. Take each arm's median in a block,
divide left by right, then take the median of the six ratios and the median
of four A/B process-pair ratios. Absolute columns instead take medians
within arm at each level. Dividing the displayed times will generally give
a different result. Each A/A column is one pair's ratio. Blocks within a
pair share workers. No outlier filter or independent-trials assumption
applies to repeated calls.

The probe nests a raw monotonic wall clock inside the calling thread CPU
clock. The CPU clock includes the wall-clock calls and excludes CPU used
by other threads. The 27 timed cases give 5,832 requests, including the
controls. CUDA covers 18 cases with graph off/on, ROCm nine eager cases.
Graph rows describe a request. The ordinary execute check observes a graph
flag. The permutation ABI does not expose replay counts.

## Source and data identities

| Arm | CUDA | ROCm |
| --- | --- | --- |
| A | `e10da829c3a5b246286ac478e70c65730e72709c` | `3473dcd369140dbe737c840048c3b95a3ac57c4f` |
| B | `af9d2f24a828fd7686ca8487cacfa78f67b99793` | `af9d2f24a828fd7686ca8487cacfa78f67b99793` |

The implementation landed in `19bd8dedad6129bf2a3a7d5ceac51a8202b7508f`
on the ROCm A base. B adds a restoration regression. Their three native
subtrees match. CUDA A is an earlier **different build**. Its `src/common`
and `src/cuda` trees match those on the integrated A, including the native
CMake configuration. The two repository trees and their ROCm sources
differ. [Identities](identity.json) preserves the four tree identities.
Only the four measured library byte streams have timing evidence here.

Both payloads per backend used default Release CMake/Ninja builds with the
same normalized arguments, tool signatures and export sets. CUDA 13.5.37
targeted `89-real`, RT off. ROCm 10.2 used AMD clang 24.0.0git targeting
`gfx1150`. The machine reported a Ryzen AI 9 HX 370, GCC 15.2.0 and Linux
7.0.0-56-generic. Each gate receipt records device identity, runtime,
driver, host flags, client ELF and tool hashes, input fingerprints and the
ordered workload manifest. For each payload, `pins` lists the Git tree,
source archive SHA-256, build member list SHA-256 and DSO SHA-256 in
that order. The DSO, build directories and local launchers stay outside
this packet.

## What the correctness checks establish

Both workers first score ordinary full-family observations. The probe
independently shuffles integer indices, gathers the target, and calls
ordinary scoring on each draw. It takes absolute Pearson maxima and
raw R² and MI maxima across the full family. Per selected score the answer
is (1 + number of maxima at least as extreme) / (1 + draws) in the
result type. An exact hidden MI competitor ties the selected threshold
on the first draw, yielding 0.5. An all-repeated gather yields 0.25.
Pipeline controls alternate constant gathers and bijections. Repeated
offsets change the sample and generally do not form a permutation test.

CUDA can preserve original-order moments on finite unscaled unary
bijections. This makes an ordinary reordered-target oracle unsuitable
for arbitrary floating inputs. The finite covariance fixtures here use
small integer targets with exact sums and sums of squares in every profile.
Nonfinite and skew controls use MI. The new path copies the original target
on every draw, consumes every RNG step including self-swaps, and swaps
object bytes. For each swap the target at position i therefore stays equal
to the original value at shuffled index i. CUDA previously allocated an
8 × rows byte order vector per implicit draw, HIP one per request. This
is a source-level host storage difference. No peak-memory reduction was
measured.

The 42 CUDA and 21 ROCm gate cases cover all three profiles. The worker
checks implicit and explicit answers for 285 prefixes per arm in total,
plus zero draws and a bad final offset per case, restored scores and retries.
It compares output words after every timed call. The retained gate contains
one agreed proof per case with observation, null maxima and expected
p-value bits. Timing receipts store proof digests. Individual per-call
answers and per-candidate null score arrays were checked in process or
reduced, not recorded as independent traces. The two boards share input
fingerprints without requiring numerical equality across backends.
This scope excludes ABI 1.0 and general statistical or platform qualification.

## Retained and rejected runs

The two gates preceded the six timed phases per board, in the order
`ab0 aa0 ab1 ab2 aa1 ab3`. The leading board alternated. All retained
timings had unchanged host `pswpout` from before client setup through
teardown. Seven ROCm attempts failed that rule. Their positive page-counter
changes were 2,090 and 1,369 for ab0, then 2,738, 296, 124, 212 and 63
for ab3. The driver rejected each before writing a timing receipt. The
same plan ran again. The untimed ROCm correctness gate saw a 19,138-page
increase, allowed only for a gate. Its phase duration contributes no timing.
Six diagnostic warmup jobs also stay outside the timings. The first omitted
the per-case end command and failed. The corrected five completed.

The [attempt ledger](windows.json) retains log digests, start snapshots,
phase order, failed plan identities and diagnostic summaries. The
[original seal](raw/hs31a/checksums.json) binds each accepted receipt to
its outer guard window. Minimum recorded free storage was 141.291 GiB,
minimum available memory 8.353 GiB. A shared workstation lock serialized
participating heavy work. The quiet wrapper checks three consecutive
samples before acquisition and one more after locking. The inner launcher
checks a weaker 4.75 GiB tmpfs floor than the wrapper's 4.78 GiB.
The full preflight series, continuous power, clocks and other system
activity were not recorded. These are shared-workstation measurements
conditional on surviving the swap-out rule. They cannot exclude all
contention, warmup effects or differential retry bias.

## Offline reproduction

From this directory with Python 3.11 or later, use a clean checkout.

```bash
sha256sum --check --strict SHA256SUMS
python3 -IB replay.py
```

The replay checks the exact original compressed receipts, reconstructs
small shuffle fingerprints for 36 cases, verifies the hidden ties,
p-value words, phase order and exclusions, rejects 28 mutated records,
and checks both tables byte-for-byte. It preserves the original
[plan](protocol.md) and [probe](probe.cpp). In the offline copy of
`design.py`, only the script-hash lookup reads archived identities.
Reversing this change must recover the measured file digest. Replay
does not load an SDK, execute a library, or certify machine state beyond
these receipts. To check the scoped CUDA baseline directly in a clone
containing those commits, the following diff should be empty.

```bash
git diff --exit-code e10da829c3a5b246286ac478e70c65730e72709c \
  3473dcd369140dbe737c840048c3b95a3ac57c4f -- src/common src/cuda cmake CMakeLists.txt
```
