# Mixed CUDA MI with two or three occupied target bins

This experiment changes the walk over a completed joint histogram. On an
endpoint-only target, the ordinary 96-bin walk inspects 9,216 cells and
only two lanes per warp can see nonempty cells. A target with an additional
middle bin has three such lanes. For either case, 24 threads in one warp
can instead inspect 288 cells. The histogram, active marginal counts, bias
correction, normalization and output layout stay unchanged. The two full
input passes and all histogram atomics still run.

Enable only in a local development build. The flag is off by default,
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

## Exactness boundary

The special case requires mixed precision, a fixed 96-bin kernel, 256
threads, at most 2³² − 1 rows and positive counts at target bins 0 and 95.
The wide sum of counts at 0, 48 and 95 must equal the number of valid pairs
for that candidate and draw. This condition implies zero counts everywhere
else. Reevaluate it inside each invocation, including graph replay.

For one original warp, the three possible column streams start on lanes
0, 16 and 31. A stride of eight x bins preserves every stream's increasing
order. Descending shuffle distances first add the middle stream to the
low stream, then add the high one. The next distances reduce the eight
warp roots. Changing the warp or block reduction, bin mapping, contract
for invalid pairs or arithmetic contraction requires rechecking the proof
and device comparisons. Never qualify significance by a score tolerance.

Before interpreting a timing, compare observed scores at the bit level,
permutation exceedances including ties, hidden-winner reductions, ordinary
fallbacks and graph execution against the matching default build. Include
off-center three-bin inputs, dense targets and invalid pairs. Report time
for the complete public call separately from native device event time.
