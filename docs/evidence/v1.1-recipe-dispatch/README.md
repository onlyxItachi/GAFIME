# Does unary operator specialization pay for a resident recipe?

On an RTX 4060 Laptop, the most repeatable large-input improvement was for
the **FP32** pointwise kernel. Specializing the whole unary recipe reduced
the median for 4,194,307 rows from 68.75 to 46.78 µs for square and from
82.43 to 58.77 µs for softplus. Knowing only the shape already captured
part of that gain. Large FP64 cases gave little consistent reason to
specialize the operator itself.

This is a source-only experiment. Discovery, fitted replay, package
contents and defaults are unchanged.

## What the three arms isolate

The [harness](../../../tests/gpu/experiments/device_recipe_dispatch.cu)
uses the [resident pointwise implementation](../../../tests/gpu/experiments/device_recipe_pointwise.cuh)
at `3fdbb7418f143d7d857044121a5790b2907cee7c`. Each arm has the same
256-thread launch geometry, one descriptor per grid, contiguous input
and output, first-invalid reduction, finite checks and storage precision.

* **Original** invokes the existing `materialize<T>` kernel with its normal
  runtime arity, fold and output transform.
* **Shape** fixes the arity to one and output transform to identity.
  The input operation still comes from the device descriptor and uses
  the existing `transform` function. Its result has already been checked
  for finiteness, so identity needs no further operation.
* **Fixed** also gives that same function the compile-time input operation.
  The column, centering flag and fitted mean remain device loads.

Each case reads column 1 of a two-column resident matrix with column 0 a
decoy. Row i has value `((73*i) % 4093 - 2046)/256` before subtracting
the exactly representable fitted mean 0.125. Both lengths exercise a
partial block. Before timing, the harness checks every output byte against
Original on both valid and invalid inputs. It also checks a host long-double
oracle with exact dyadic squares and eight storage-lane epsilons of relative
error for the stable softplus expression. The invalid controls require the
first rejected row to be 17, with a finite square overflow or positive
infinity, a NaN in another block and negative infinity in the final block.
Rejected lanes must write zero. Each finite batch requires the no-error
sentinel. The checks cover these inputs only.

## Timing boundary

One warm-up batch per arm precedes 12 rounds, with all six orders repeated
twice. Device events enclose 128 launches per small batch or eight per large
batch against the same buffers. The numbers include possible launch gaps
and warm-cache effects. They exclude initial setup, allocation, descriptor
lowering, transfers, sentinel reset, output validation, fitting, statistical
scoring and public API work. The source-only resident payload currently
creates scratch and a stream on each call, so these ratios cannot predict
complete discovery performance.

Times are medians of 36 batch means across three separate processes per
device. Ratios are medians of matched durations within each round. A ratio
above 1 favors the denominator. Independent time medians can give a different
ordering in noisy cases. No samples were trimmed and no clock was locked.
FP32 also represents the pointwise storage width used for mixed precision.
No mixed accumulation is measured here.

## CUDA on sm_89

NVIDIA GeForce RTX 4060 Laptop GPU, 24 SMs, reported L2 32 MiB, driver
620.70.10, CUDA 13.5.37 with GCC 15.2.0. All process checks passed.
[Trace 1](sm89-run1.csv) · [Trace 2](sm89-run2.csv) · [Trace 3](sm89-run3.csv)

| Rows | Bits | Op | Original µs | Shape µs | Fixed µs | O/S | S/F | O/F | O/F by run |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 65,539 | 32 | square | 3.26 | 2.93 | 2.75 | 1.115 | 1.064 | 1.187 | 1.186, 1.186, 1.192 |
| 65,539 | 32 | softplus | 3.69 | 3.25 | 3.01 | 1.135 | 1.077 | 1.223 | 1.224, 1.229, 1.204 |
| 65,539 | 64 | square | 8.70 | 5.61 | 5.56 | 1.548 | 1.011 | 1.562 | 1.563, 1.566, 1.546 |
| 65,539 | 64 | softplus | 45.29 | 49.95 | 49.97 | 1.045 | 1.000 | 1.046 | 1.047, 0.952, 1.047 |
| 4,194,307 | 32 | square | 68.75 | 54.66 | 46.78 | 1.258 | 1.170 | 1.468 | 1.475, 1.460, 1.463 |
| 4,194,307 | 32 | softplus | 82.43 | 66.76 | 58.77 | 1.234 | 1.138 | 1.404 | 1.361, 1.407, 1.403 |
| 4,194,307 | 64 | square | 313.86 | 314.37 | 298.75 | 1.003 | 1.011 | 1.026 | 1.020, 1.013, 1.111 |
| 4,194,307 | 64 | softplus | 2557.50 | 2413.82 | 2433.47 | 1.060 | 1.000 | 1.051 | 1.036, 1.140, 1.060 |

FP64 softplus on 65,539 rows even reverses sign in one process. The FP64
square result at that size is more stable, with most of the difference
coming from the shape alone. At the larger size, the active feature and
output span just over 32 MiB in FP32 and 64 MiB in FP64. Those are logical
byte counts. Cache hit rate and actual DRAM transactions were not measured.

## HIP on gfx1150

Physical AMD Radeon 890M Graphics, reported L2 2 MiB, isolated ROCm
10.2.0, HIP 7.17.26434 and AMD Clang 24.0.0git
(`bdc35841c97ff51400273b91d7bc05c96e19c2d9`). All process checks passed.
[Trace 1](gfx1150-run1.csv) · [Trace 2](gfx1150-run2.csv) · [Trace 3](gfx1150-run3.csv)

| Rows | Bits | Op | Original µs | Shape µs | Fixed µs | O/S | S/F | O/F | O/F by run |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 65,539 | 32 | square | 6.60 | 5.37 | 4.56 | 1.241 | 1.169 | 1.451 | 1.437, 1.451, 1.450 |
| 65,539 | 32 | softplus | 10.08 | 9.13 | 8.74 | 1.107 | 1.039 | 1.154 | 1.153, 1.157, 1.152 |
| 65,539 | 64 | square | 8.01 | 7.11 | 6.43 | 1.128 | 1.106 | 1.244 | 1.241, 1.241, 1.248 |
| 65,539 | 64 | softplus | 99.85 | 99.24 | 98.79 | 1.006 | 1.005 | 1.011 | 1.010, 1.011, 1.011 |
| 4,194,307 | 32 | square | 527.46 | 534.18 | 474.58 | 1.009 | 1.128 | 1.119 | 1.134, 1.145, 1.023 |
| 4,194,307 | 32 | softplus | 565.55 | 544.25 | 541.13 | 1.050 | 1.013 | 1.055 | 1.057, 1.065, 1.038 |
| 4,194,307 | 64 | square | 971.49 | 955.50 | 989.33 | 1.032 | 0.965 | 1.011 | 1.011, 1.002, 1.009 |
| 4,194,307 | 64 | softplus | 5952.79 | 5900.66 | 5821.22 | 1.006 | 1.012 | 1.023 | 1.029, 1.023, 1.011 |

On the iGPU, fixed square benefits the smaller workload much more. For
large FP64 square, Fixed loses to Shape in the matched median and takes
longer than Original in the unpaired time medians. That cell provides no
convincing reason to select Fixed. The FP64 softplus gains are also small.

## Instruction evidence

The operation tag is shared by the active lanes of a block, so switching
on it has no inherent lane-to-lane disagreement. The row guard, input
domain and mathematical branches can still differ across lanes. The
compiled instruction sequences show why even a uniform tag can have a cost.

* For FP32 Shape, NVCC emits a PTX `ld.global.u8` and a compare tree with
  `setp.gt.s16` against 7, 3 and 1 followed by conditional jumps. Ada SASS
  retains `LDG.E.U8` at descriptor offset 8, `ISETP.GT.AND` and predicated
  `BRA`. Fixed square instead keeps the centering flag load at offset 20,
  finite checks and predicated `FMUL`. Fixed softplus still uses
  `MUFU.EX2` and additional math. Neither fixed kernel loads the op tag.
* For gfx1150, FP32 Shape loads the tag word with `s_load_b32` at offset 8
  and uses scalar comparisons and `s_cbranch_scc*`. Compiler metadata and
  ptxas report zero spills for all eight kernels per target.

| Target / compiler measure | Storage | Original | Shape | Fixed square | Fixed softplus |
|---|---|---:|---:|---:|---:|
| sm_89 registers per thread | FP32 | 25 | 19 | 16 | 16 |
| sm_89 registers per thread | FP64 | 36 | 31 | 18 | 31 |
| gfx1150 VGPR count | FP32 | 22 | 18 | 7 | 17 |
| gfx1150 VGPR count | FP64 | 37 | 32 | 8 | 28 |

These are static measurements from the actual CUDA executable and the
matching HIP device-only compile. They do not measure dynamic instruction
counts, occupancy or divergence. Shape and Fixed change code layout and
register allocation as well as branching. The timing difference cannot
be attributed solely to the cost of a switch.

Prioritize a bounded unary-shape fast path for a **complete** resident
measurement before considering per-operator variants. Retain the general
kernel and include scratch, transfer, dispatch and scoring in that test.
These two centered fixtures cannot justify a universal scheduling rule
or changes to supported arithmetic.

## Reproduction

Use separate build directories and an idle device. Both runs used Linux
7.0.0-48-generic. Set `CUDA_HOME` and `ROCM_PATH` to the corresponding
compiler prefixes. The CUDA inspection used cuobjdump 13.3.73. All paths
below are relative to the repository root. Keep the process logs to verify
device identity, successful controls and completion before summarizing.

```bash
set -euo pipefail
src=tests/gpu/experiments/device_recipe_dispatch.cu
summary=tests/gpu/experiments/summarize_device_recipe_dispatch.py
out=$(mktemp -d)
(
  export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib"
  nvcc -ccbin=/usr/bin/g++ --threads=1 -std=c++20 -arch=sm_89 -O3 \
    --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
    --keep --keep-dir="$out" -Xptxas=-v "$src" -o "$out/dispatch" 2>"$out/ptxas.log"
  cuobjdump --dump-sass "$out/dispatch" >"$out/sass.txt"
  for i in 1 2 3; do
    "$out/dispatch" >"$out/sm89-run$i.csv" 2>"$out/sm89-run$i.log"
  done
  python3 "$summary" "$out"/sm89-run*.csv
)
(
  export PATH="$ROCM_PATH/lib/llvm/bin:$ROCM_PATH/bin:$PATH"
  export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/llvm/lib:$ROCM_PATH/lib/rocm_sysdeps/lib"
  opts=(-x hip --rocm-path="$ROCM_PATH" --hip-path="$ROCM_PATH" --offload-arch=gfx1150
        -std=c++20 -O3 -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee,ieee)
  clang++ "${opts[@]}" --offload-device-only -S "$src" -o "$out/gfx1150.s"
  clang++ "${opts[@]}" "$src" -L"$ROCM_PATH/lib" -lamdhip64 -o "$out/dispatch-hip"
  ldd "$out/dispatch-hip"
  for i in 1 2 3; do
    "$out/dispatch-hip" >"$out/gfx1150-run$i.csv" 2>"$out/gfx1150-run$i.log"
  done
  python3 "$summary" "$out"/gfx1150-run*.csv
)
```

For a CPU-only reconstruction of the tables, run the following from the root.

```bash
for target in sm89 gfx1150; do
  python3 tests/gpu/experiments/summarize_device_recipe_dispatch.py \
    docs/evidence/v1.1-recipe-dispatch/"$target"-run*.csv
done
```

SHA-256 identities from these builds, with no byte-identical rebuild claim.

| Input or artifact | SHA-256 |
|---|---|
| Harness | `5465b5655b200ef8fe852845c8c95595e16d7cd2b5eef8f7c273eb0bb5aeee29` |
| Pointwise header | `2849115f18a8cbc5291aab99f81bddfb60781ba0b342294a77cd790e3aab08ce` |
| CUDA executable | `a908b44be18e5689e7abc9cef15ea45289ccf9152e51d4fa6d2db17889d01220` |
| sm_89 CUBIN | `f958fd21a9da86164a5372a9382e885d0eaa43cd5c5c6a0280b6ea82a5033203` |
| PTX | `d2c164e3c00df21dd74581713cc2e749102a706bb8c40d0c35b12d180b334587` |
| HIP executable | `fc4c042aeba9ba724f5030b73149e94758d49c468a73269b1dfc84996d4f64fb` |
| gfx1150 assembly | `fd61aabbd74738f5c1d3544cfd304c0a6d877c5903270fda22edf19ce24ad571` |
| Loaded libamdhip64.so.7 | `3eb7b537d2a45ca1337afd1e9fa3b9106789dc3070087ffb3e36ca5967609f99` |
