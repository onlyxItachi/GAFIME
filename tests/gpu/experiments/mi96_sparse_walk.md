# Mixed CUDA and HIP MI with two or three occupied target bins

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
