# Mixed MI96 on a resident GPU matrix

The folded histogram walk reduced median warm scoring time on both
primary cases in two separate laptop GPU studies. The paired OFF/folded
ratios for the balanced binary and centered three-class targets were
**2.106× and 2.198× on the GeForce RTX 4060 Laptop GPU**, and **1.204×
and 1.248× on the Radeon 890M**. On Radeon the experiment could not
distinguish folding from simply skipping empty cells on either primary.
CUDA had a median regression on a many-valued target. Each study also
flagged two adverse p95 comparisons.

These measurements cover synchronous calls to the native ABI 1.1
`execute_v2` on 29 December 2026 UTC. They include host dispatch,
synchronization and returning results on an already loaded matrix.
They exclude setup, upload, graph capture and permutation testing.
They cannot establish a kernel-only speedup, installed Python performance
or eligibility to enable the experiment by default.

[Full tables and resource readings](RESULTS.md) ·
[Reproduction and record format](REPRODUCE.md) ·
[Frozen measurement plan](source/controller/PROTOCOL.md.txt) ·
[Source and artifact identities](manifest.json)

## What changed

The default **OFF** walk traverses 9,216 joint cells per mixed 96-bin
candidate. The experimental builds inspect the completed target marginal
for that candidate's finite pairs. On 256-thread blocks with at most
2³² − 1 rows they probe 288 cells if both endpoint bins are present and
all target mass lies in bins 0, 48 and 95. Other inputs retain the
ordinary path. The two input passes and histogram atomics remain.
Radeon's **SKIP** keeps each original thread's stream. CUDA **ON** and
Radeon **FOLD** place the 24 selected streams in the first group of 32
threads while preserving term order and the backend's reduction order.
Mixed inputs are FP32 and scores are binary64.

All builds use the same source commit
`e2f861ab53633b5b08c43a54c4f6c7c0de9d697b`. Only the experimental
option and its required include path differ in the matched kernel and
launcher compile commands within each backend. Earlier kernel screening
informed the workloads. The results describe these specific Release
binaries and this laptop. Each comparison stays within its own backend.
The data cover the original fixed-column experiment only.

The primary cases use graph replay, 48 unary features, one MI slot and
a single resident target. Each table also shows a supplementary small
case. Times are microseconds. A/B compares paired block medians,
aggregated separately from the absolute arm medians. The A/A floor
is the larger of 1.02 and the worst symmetric ratio in two launches
using OFF at every position.

## NVIDIA GeForce RTX 4060 Laptop GPU

| Input | OFF | ON | OFF/ON | Four launch range | A/A floor |
|---|---:|---:|---:|---:|---:|
| 81,923 × 48 binary | 303.67 | 144.19 | 2.106× | 2.102–2.126 | 1.020 |
| 131,083 × 48 three-class | 452.92 | 205.91 | 2.198× | 2.196–2.210 | 1.020 |
| 1,025 × 8 binary | 106.57 | 29.36 | 3.631× | 3.610–3.665 | 1.020 |

Nine of 15 cases cleared the median gain screen, including eager binary
at 2.110×. Five were inconclusive. One crossed the loss threshold.
On 81,923 × 48 many-valued data, OFF took **414.58 µs** and ON took
**424.17 µs**. All four ratios fell between 0.975× and 0.979×, with a
paired median of 0.976×. Its pooled p95 rose from 1,075.98 to 1,534.63 µs,
but only two launches crossed 1.05×. This missed the tail flag.

Two other cases met the adverse tail rule despite inconclusive medians.

- On the 64-bin binary control p95 rose from **351.51 to 636.04 µs**.
  Three of four launches exceeded 1.05×. The median ratio rounded to 1.000×.
- On 1,048,583 × 8 many-valued data p95 rose from **5,116.84 to
  5,654.90 µs**. All four launches exceeded 1.05×. The median ratio
  was 0.997×.

Both controls should use their ordinary paths. OFF and ON had the same
public entry offset of 2176 modulo 4096. The records cannot attribute
the observed changes to a particular instruction or memory location.

## Radeon 890M

| Input | OFF | SKIP | FOLD | OFF/FOLD | Four launch range | A/A floor | SKIP/FOLD |
|---|---:|---:|---:|---:|---:|---:|---:|
| 81,923 × 48 binary | 1,549.29 | 1,337.37 | 1,369.90 | 1.204× | 1.120–1.266 | 1.107 | 1.030×, inconclusive |
| 131,083 × 48 three-class | 2,088.26 | 1,754.00 | 1,691.35 | 1.248× | 1.132–1.310 | 1.046 | 1.047×, inconclusive |
| 1,025 × 8 binary | 79.73 | 53.49 | 35.93 | 2.224× | 2.081–2.296 | 1.020 | 1.438×, gain |

Six of 15 OFF/FOLD cases cleared the median gain screen. Nine were
inconclusive, including the eager binary case. For that case the
paired median ratio of 1.253× was below the 1.274× floor from runs
with identical payloads. OFF/SKIP cleared four cases. The small case
alone cleared SKIP/FOLD. Those three views reuse the same triplets.

Two adverse p95 flags remain in the evidence.

- OFF/FOLD on 1,048,583 × 8 many-valued data rose from **5,544.14 to
  5,848.89 µs**. This target should take the ordinary path. Its median
  ratio was 0.958× with launch ratios on both sides of one.
- OFF/SKIP on the constant target rose from **25.83 to 28.14 µs**.
  The median comparison was inconclusive. The first call after a worker
  switch was particularly variable on this control.

For each flag, three of four launches exceeded a p95 ratio of 1.05×.
Neither identifies the mechanism. Even with an identical source tree
and matched toolchains, code placement can change latency. For example,
the public entry points for OFF, SKIP and FOLD began at offsets 784,
3344 and 2576 modulo 4096. These offsets cannot locate individual hot
loops. Identical-payload controls do not isolate a placement effect.

## Conditions and exclusions

The Radeon study `t96p2` retained 14,580 wall and caller CPU pairs.
The CUDA study `t96p3` retained 9,720. Each used six launches, run
serially under a workstation lock. None of the 24,300 calls was trimmed.
Every phase started with both GPUs at or below 25% utilization. NVIDIA
compute lists were empty at guard boundaries and external NVIDIA compute
and AMD KFD client counts were zero at sampled phase and cell boundaries.
This was a shared graphical laptop. Xwayland, GNOME Shell and other
graphics clients could remain active. During one Radeon phase the
NVIDIA utilization reading rose from 25% at start to 43% at finish.
During the last CUDA phase it rose from 21% to 48%. Finish utilization
was recorded separately from the start limit.
The checks do not capture every intervening client, stall or clock
change. These are descriptive comparisons under sampled conditions.

An earlier Radeon attempt, `t96p1`, stopped before collecting samples when
NVIDIA utilization was 27%. The CUDA attempt under `t96p2` stopped at
the next launch's preflight after one completed phase. The preflight
read 62% on NVIDIA. The whole incomplete CUDA study is excluded.
Only complete, separately admitted six-launch studies enter the tables.
The [manifest](manifest.json) preserves the failed start records as
summaries and original log digests.

The reader checks both numerical gates and each timed cell's proof.
It recomputes every contrast from the raw intervals and verifies the
report digests, historical console summaries and full tables. Run these
commands here with Python 3.11 or newer and its standard library.

```sh
python3 -IB replay.py
python3 -IB checks.py
```
