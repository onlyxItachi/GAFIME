# Grouped binary Pearson permutation decisions

This standalone CUDA experiment asks whether precomputing the inclusive
integer cutoff saves work beyond sharing one denominator per support and
normalizing only each group's largest magnitude. It consumes a **prepacked
fixed family**. The driver has no runtime input paths, engine linkage,
ABI dispatch, installed scoring, schedule generation or eligibility timing.

## Reproduction

Use Python 3.11+ with IEEE binary64 and a CUDA C++17 toolchain. From the
repository root set `build` to a fresh private build directory. The
generator binds both helper sources from
`b3172e41a7ad5be6a4afd4862ce0d307f7e911ca` after CRLF to LF conversion.
Use `--helpers DIR` on the Python commands if the helpers are elsewhere.

```sh
p=tests/gpu/experiments
python3 -IB "$p/test_pearson_groups.py" -v
python3 -IB "$p/pearson_groups.py"
python3 -IB "$p/pearson_groups.py" --header > "$build/pearson_groups_fixture.cuh"
nvcc --threads 1 -std=c++17 -O3 -arch=sm_89 --prec-div=true --prec-sqrt=true \
  --ftz=false -I "$build" "$p/cuda_pearson_groups.cu" -o "$build/groups"
"$build/groups" verify > "$build/verify.jsonl"
python3 -IB "$p/pearson_groups.py" --check verify "$build/verify.jsonl"
```

The optional timing mode uses `bench` instead of `verify` in the last two
commands. Use a distinct output file. The expected generated LF header
SHA-256 is `ce53775d032c3415af8f8f05c16c41729c2273db11756cd030d1e9b02e1d59a5`.
Preserve compiler flags, device, generated inputs, executable digest,
exit status and stdout for any execution. The checker verifies the recorded
values and order. It cannot attest to hardware execution or recover
intermediate arrays discarded after comparison.

## Arithmetic

All 1,024 inputs on each axis are exactly zero or one. Each target has
256 ones. Even and odd feature indices have 128 and 448 respectively.
The [inverse-cut proof](../../../docs/evidence/v1.1-pearson-inverse-cut.md)
covers the lane, tree and serial arithmetic on this binary lattice.
With overlap h and feature support k define

```text
a = 1024*h - k*256
D = RN(sqrt(RN((k*(1024-k)/1024)*192)))
S = 1024*D
```

Multiplication by 1,024 is exact. Hold D fixed within each group. For a
finite observed magnitude q in [0,1], clamping does not change the inclusive
decision. The three arms have identical packed inputs, launches, output
shape and host aggregation.

* `cell` computes each signed binary64 quotient `RN((a/1024)/D)`, clamps,
  takes its magnitude and reduces by maximum.
* `group` reduces integer `abs(a)` to M and tests `RN(M/S) >= q`. Division
  by the same positive scale and nearest rounding are monotone.
* `cut` compares M with a precomputed inclusive threshold T. Its unused
  floating-point arguments are NaNs. It never recovers a signed score.

To prepare T, set `B = floor(RN(q*S))`. The first hitting integer is
`B + (RN(B/S) < q)`. Zero q gives zero directly. For positive q in the
fixture the exact quotient boundary is the midpoint below q times S.
Since `S <= 2^18`, product rounding and the distance from q to its lower
midpoint times S are each below `2^-33`. Thus B−1, if nonnegative, must
miss. B+1 is exactly representable and exceeds the rounded product. By
monotonicity of rounding it exceeds the exact product as well, so it hits.
The probe resolves B without assuming that multiplying q by S in nearest
mode preserves equality. Python checks both the existing inverse oracle
and exact rational midpoints, then checks every attainable h in each group.

All raw products, differences and magnitudes here fit signed 32 bits. This
bound is specific to 1,024 rows. A 65,536-row adaptation would need wider
intermediates. Comparisons apply even when T itself is unattainable.
For X0 the integer cuts 12,288 and 18,433 become 12 and 19 in units of
whole centered overlaps, since both `k*256/1024` are integers. The second
group's h of 130 misses by one unit of the finer lattice.

## Fixture and checks

The [generator](pearson_groups.py) defines X by zero-based row sets. Y is
one on [0,256). The permutation oracle supplies 20 ABI 1.1 bijections with
seed 201 and no offsets. Packing places the lowest row in bit zero. The
first two cases compare a single actual X0 threshold with the complete
8- or 32-feature family. These are constructed controls. On draw index 16,
X5 ties X0 at exact squared correlation 3/448. Its predicted quotient
is one binary64 step smaller. Modeled counts are 0 and 6, whereas exact
squared comparisons give 1 and 7. The first pair gives corrected p-values
1/21 and 2/21. Other cases exercise supplied levels, including both
rounded-product mistakes, thresholds on adjacent words, signs, repetition,
odd feature widths and inactive draw slots.

One block owns a group and draw. Each active warp reads 32 words per axis.
Audit launches check all active intersections, signed cell words or group
maxima, and untouched canaries. Separate uninstrumented launches verify
the group decisions again. The host ORs both masks, counts each draw once
and applies the binary64 correction `(hits+1)/(draws+1)`. Bit zero denotes
the first draw. All 39 verification records precede any timing records.

## Timing limits

The 36 optional samples run all six arm orders for width 8, then width 32.
`plan_ns` covers host plan construction inside `request_ns`, which also
covers one launch, blocking download, output checks for active slots and
tails, mask aggregation and p correction. Comparing with the expected
answer is outside the clock. These short host intervals include clock
overhead and may have limited resolution. `batch_ns` covers CUDA events
around **32 launches total** with the same prepared plan and distinct
outputs, checked separately afterward. Event time can include host feeding
gaps. Poisoning, input generation, packing, transfers of the inputs,
support checks, allocations, audit launches and compilation are excluded.
No speedup, qualification, transfer to HIP or end-to-end inference follows
from the operation counts. The three arms share resident packed inputs
and avoid every per-cell square root, unlike the old packed CUDA control.
