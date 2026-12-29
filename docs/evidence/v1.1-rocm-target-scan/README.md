# ROCm target scans on the host

Why did replacing a **varying** FP64 target get faster in the
[constant-target study](../v1.1-rocm-constant-mi/README.md)?
The direct ABI control points to the generated host magnitude scan.
The equality shortcut does more useful work on constant and nearly
constant inputs. A separate FP32 upload regression remains visible.

[All paired results and counters](RESULTS.md) ·
[Matched layout follow-up](PLACEMENT.md) ·
[Source recipe and evidence format](REPRODUCE.md)

## Six arms on one Radeon 890M

Each arm used the same Release flags and precision ABI 1.1 probe.
B, C and D each change the two scan call sites relative to A, with
a small out-of-line helper where indicated. All keep the existing
target snapshot. C and D read it instead of rereading the caller's
target. E includes the complete HM3 change. F is an independent
process loading the same library as A.

| Arm | Commit | Magnitude scan |
|---|---|---|
| A, F | `4749185335e6c4c42d72e940a3028f11a61ddccd` | Original, inline on caller input |
| B | `7acc0bf1edbe3d155aaeb988da6e0dd81b29eec1` | Out of line on caller input |
| C | `78a84ebf45e024983f3910923bc69c351fd18c30` | Inline on owned snapshot |
| D | `c989fd4bdd950358818fce84f60b182e8989ca89` | Out of line on owned snapshot |
| E | `7f7c178c25e5236e092402dedf4e8697669f9d46` | HM3 checks equal prefixes of the owned snapshot |

We measured repeated typed target replacement or full two-column
matrix upload at 81,923 rows. The clock surrounds each host API call
through its return, including the adapter and any copies or waits it
performs. Allocation, data generation, scoring and graph execution
are outside those times. This is a different fixture from the earlier
installed Python pilot. Neither ratio estimates a kernel speedup.

## What changed

**Dense FP64 update.** A took 193.39 µs, B 50.01, C 192.70, D 49.38
and E 49.35. In all 12 paired launches the out-of-line control was
faster at either read location. Median paired A/B was 3.866 and C/D
3.907. Switching the source pointer alone had little effect. D/E was
0.999. E declines the prefix check on these inputs. In the grouped
counter runs A and E both retired about 1.17 million instructions per
call but used 994,363 and 253,964 host cycles respectively.

The x86-64 disassembly is consistent with a loop-carried stack
dependency. At `0x28346c` A executes `maxsd xmm1,[rsp+0x8]` followed
by a store to that slot. C has the same pattern at `0x2834a2` with
`[rsp]`. B and D call a helper using `maxsd xmm2,xmm0` at `0x283f5b`.
E's scan also keeps the maximum in a register at `0x28e92f`. The
baseline full FP64 upload already uses a register maximum. Its median
was 148.28 µs against 148.16 in E. The controls isolate a code
generation effect well enough to reject attributing the dense gain to
mathematical pruning. They do not measure a specific store-forwarding
penalty or establish that forcing a call always helps.

**Equal prefixes.** For flat and last-element-only target changes E
took 22.70 and 22.71 µs in FP64, against 49.32 and 49.14 in D.
The analogous FP32 times were 9.70 and 9.65 µs against 39.02 and
38.92. E certifies equal adjacent spans in blocks of at most 4 KiB.
The magnitude scan retains a prefix representative and processes the
whole unproved suffix. A change at the final row still needs exact
handling. Dense FP32 update moved little, from 39.70 to 39.08 µs.

**Adverse FP32 full upload.** A took 137.19 µs and E 168.92.
E was slower than A in 11 of 12 blocks and slower than D in all 12.
A and E retired 3,925,233 and 3,925,278 instructions per call while
cycles rose from 703,894 to 866,219. Replaying A as F gave a median
A/F ratio of 1.001 but individual ratios ranged from 0.985 to 1.519.
All blocks are included. This shared-machine pilot cannot establish a
portable regression magnitude.

With two columns the host feature packer runs its scalar tail loop.
All five libraries have the same 61 bytes at function offset `+0x910`.
The 18-instruction finite path predicts roughly 2,949,228 instructions
for two columns. Subtracting the dense-update instruction median from
the full-upload median gives 2,949,782 in A and 2,949,781 in E.
These subtractions are estimates because the two APIs have different
overheads. The loop address modulo 64 is 0 for A, 48 for B, C and D,
and 16 for E. This first study varied entire libraries. The
[matched follow-up](PLACEMENT.md) isolated a host code placement
effect. It also exposed slower FP64 uploads in every relink and
leaves the specific microarchitectural mechanism open.

## Correctness and limits

All six arms returned identical metadata and metric words on 192
rows each. A separate check covers eager execution and two graph
requests for each same-pointer replacement, including a restored
constant, mixed signs of zero, a one-ULP final row, a large finite
exponent, infinity and NaN. The singleton's two-bin MI stays positive
and agrees with an independent count calculation. Constant MI is
positive zero. The replay verifies both checks directly.

This gate uses unary continuous candidates, FP64 and FP32 only.
The live timings contain no scoring calls. Other shapes, mixed
precision, significance, long pipelines, ABI 1.0, discrete GPUs and
other compilers need their own evidence. B–D are measurement controls.
Their presence here proposes no new dispatch rule.
