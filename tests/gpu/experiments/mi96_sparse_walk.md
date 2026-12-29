# Ordered mixed CUDA and HIP MI over sparse target bins

This experiment changes the walk over a completed joint histogram. On an
endpoint-only target, the ordinary 96-bin walk inspects 9,216 cells and
only two lanes per 32 consecutive threads can see nonempty cells. A target
with an additional middle bin has three such lanes. In either case, 24
threads can instead inspect 288 cells. The histogram, active marginal counts, bias
correction, normalization and output layout stay unchanged. The two full
input passes and all histogram atomics still run.

Enable only in a local development build. Each flag is off by default,
requires the experimental header in this checkout and changes the behavior
of that **whole test payload**, including graph and permutation calls.
Keep the two build directories and the two loaded libraries separate.
The [mask variant](#target-occupancy-masks) below has wider eligibility.

```sh
cmake -S src/cuda -B /tmp/gafime-mi96-on -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGAFIME_CUDA_BUILD_TESTS=ON \
  -DGAFIME_CUDA_LOCAL_MI_FOLD96=ON -DGAFIME_CUDA_ARCHITECTURES=89-real
cmake --build /tmp/gafime-mi96-on --target gafime_cuda_v1 gafime_cuda_mi_fold96_test
ctest --test-dir /tmp/gafime-mi96-on -R '^gafime_cuda_mi_fold96$' --output-on-failure
```

For the reference, configure a fresh directory with the same compiler,
architecture, flags and source revision, set the experiment to OFF and
build only `gafime_cuda_v1`. The example targets SM 8.9. The fixture is a
host test of the traversal and a model of the reduction order. It gives
no hardware performance or device arithmetic qualification.

The HIP control `skip` removes the empty probes while retaining the original
thread for every stream. The `fold` arm packs those streams into the first
32 threads. Configure each arm and `off` in a fresh directory, using the
same HIP compiler and architecture throughout. For example, on gfx1150
with a configured HIP installation,

```sh
cmake -S src/rocm -B /tmp/gafime-mi96-fold -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGAFIME_ROCM_BUILD_TESTS=ON \
  -DGAFIME_ROCM_LOCAL_MI96=fold -DCMAKE_HIP_ARCHITECTURES=gfx1150
cmake --build /tmp/gafime-mi96-fold --target gafime_rocm_v1 gafime_rocm_mi96_test
ctest --test-dir /tmp/gafime-mi96-fold -R '^gafime_rocm_mi96$' --output-on-failure
```

Build only `gafime_rocm_v1` in the off arm. No host-side binary classifier
is required. Target eligibility is determined from the final on-device
counts even for transformations that change the set of finite row pairs.

## Exactness boundary

The special case requires mixed precision, a fixed 96-bin kernel, 256
threads, at most 2³² − 1 rows and positive counts at target bins 0 and 95.
The wide sum of counts at 0, 48 and 95 must equal the number of valid pairs
for that candidate and draw. This condition implies zero counts everywhere
else. Reevaluate it inside each invocation, including graph replay.

For one original CUDA warp, the three possible column streams start on lanes
0, 16 and 31. A stride of eight x bins preserves every stream's increasing
order. Descending shuffle distances first add the middle stream to the
low stream, then add the high one. The next distances reduce the eight
warp roots.

HIP uses a different tree for floating-point contributions. Original
indices `32*w + s` with s in {0, 16, 31} move to `4*w + d` with d in
{0, 2, 3}, respectively. The block halves its stride from 128 down to 1.
Strides 16, 8, 4 now combine the groups in the same order as 128, 64, 32,
before 2 adds the middle column to the low column and 1 adds the high one.
The model does not assume a particular hardware wave width. All 256
threads still participate in the reductions of marginal counts, with the
existing wave policy, and in all block barriers.

Changing the warp or block reduction, bin mapping, contract
for invalid pairs or arithmetic contraction requires rechecking the proof
and device comparisons. Never qualify significance by a score tolerance.

Before interpreting a timing, compare observed scores at the bit level,
permutation exceedances including ties, hidden-winner reductions, ordinary
fallbacks and graph execution against the matching default build. Include
off-center three-bin inputs, dense targets and invalid pairs. Report time
for the complete public call separately from native device event time.

## Target occupancy masks

Use a fresh build tree with the same commands above, substituting
`-DGAFIME_CUDA_LOCAL_MI_MASK96=ON` for the CUDA fold option or
`-DGAFIME_ROCM_LOCAL_MI96=mask` for the HIP fold option. The two CUDA
experiments are mutually exclusive. The same host targets then also check
mask admission, collision order and incompatible shapes. The default build
has neither experiment enabled. No library name or public capability bit
distinguishes the experimental binaries. Keep hashes and options with each
result and leave these binaries out of distributions.

For a fixed 96-bin mixed launch of 256 threads, use three ballots over the
completed finite-pair target counts. Bit `r` of word `q` means that column
`32*q + r` is occupied. Each CUDA warp computes all three words. The lower
32 lanes of every HIP wave do the same, with duplicated votes in the upper
half on wave64. The decision is local to this candidate and this draw.
No host observation or fact survives a target replacement.

Require both actual endpoint columns (0 and 95), at most 2³² − 1 rows,
and at most one extra even and one extra odd residue modulo 32.
All other cases take the original walk. This admits every three-column
histogram with both endpoints, plus some larger supports. For example,
`{0, 1, 2, 32, 95}` qualifies while `{0, 2, 4, 95}` does not.

Original thread `32*g + r` sees only columns of residue `r`. With a single
occupied column in this residue, the first X bin solves
`3*x + q = g (mod 8)`. Its multiplicative inverse is 3, so start at
`x = 3*(g − q) mod 8` and advance by eight rows of the joint table.
If multiple columns share a residue, keep the original starting index and
stride 256. Splitting that stream by column could reorder additions.
This examines 12 cells per live stream without a collision and 36 with
one. Even the fully occupied four-residue case inspects at most 1,152
cells. Histogram construction and the active marginal counts are unchanged.

Each original halving tree groups even and odd lanes separately until the
last addition. Lane zero precedes any other even lane and lane 31 follows
any other odd lane. Map slots 0, 1, 2, 3 to zero, extra odd, extra even, 31
respectively. Missing slots contribute positive zero. CUDA thread
`8*slot + g` combines the two parities before reducing the eight group
roots. HIP thread `4*g + slot` combines the groups first in the full LDS
tree. All 256 threads continue to participate in barriers and reductions.

This is a traversal and tree argument. Device qualification must separately
check bin placement, arithmetic contraction, raw score words and inclusive
decisions against a matched ordinary build. Time the added ballots on dense
and short controls as well as sparse inputs before considering dispatch.
