# CUDA experiment for exact MI count probabilities

The fixed-width scorer divides the joint count and two marginal counts by
the same population at each occupied cell. This experiment asks how much
work can be shared across those divisions while keeping their binary64
bits. It does not change the estimator or the definition of a valid pair.

This is an **off-by-default Linux repository experiment**. Build the
ordinary CUDA payload twice from one source revision. Use one native
architecture supported by the local toolkit. Keep RT off and set
`GAFIME_CUDA_LOCAL_MI_COUNT_RATIO=ON` only in the second build.

The test replaces three divisions in the parallel score loop only.
The mixed and FP64 paths use binary64 probabilities. Mixed retains
binary32 bin placement. FP32 still divides in binary32. Bins 2 through
4 retain the serial scorer. Each block uses its **own valid_count**
after excluding nonfinite pairs. Counts and ranges, binning, the final
`pxy / (px * py)`, logarithm, reduction order, bias correction and
normalizer are unchanged. Controls for a degenerate range or insufficient
pairs run first. Each participating thread computes the reciprocal before
checking for empty cells. Only occupied cells use the three quotients.

## Why a corrected quotient agrees with division

Let 1 ≤ c ≤ n ≤ 2³²−1 be a nonzero count and its population. Both are
exact binary64 integers. Write RN for IEEE nearest-even binary64 rounding,
t = c/n for the exact quotient, u = 2⁻⁵³ and v = 2u + u². Compute

~~~text
r = RN(1/n)
q = RN(c r)
e = RN(c − q n)   via one fused multiply-add
p = RN(q + e r)   via one fused multiply-add
~~~

The reciprocal can be shared across all occupied cells in one lane.
The first two roundings give |q−t| ≤ vt. Since 2⁻³³ < q < 2,
q is an integer multiple of 2⁻⁸⁵. A nonzero exact residual is at least
2⁻⁸⁵ in magnitude. Thus the usual relative error bounds apply to r,
q and e, with zero residual handled exactly. For the real value w = q + er,

~~~text
w − t = (q − t) [1 − (1 + δe)(1 + δr)]
|w − t| ≤ v² t < 2⁻¹⁰³ t
~~~

Here δe and δr are the relative errors of e and r. To justify the
**last rounding**, take 2ᵃ ≤ t < 2ᵃ⁺¹, −32 ≤ a ≤ 0. A rounding midpoint
in this range has the form (2j+1)·2^(a−53). Its reduced denominator
exceeds n, so t cannot equal it. Clearing denominators gives a separation
of at least 2^(a−53)/n > 2^(a−85) > 2⁻⁸⁶ t. The closest midpoint outside
the range is at least 2^(a−54) away. Therefore w and t round alike.

This argument relies on the integer range, binary64 precision, correctly
rounded reciprocal and two single-rounding FMAs. It does not justify a
bare reciprocal multiply, a split residual or a reciprocal approximation.
It does not apply to arbitrary inputs of the same dtype, to FP32
probabilities or to the final quotient with a rounded denominator px·py.

## Standalone arithmetic check

From the repository root on a matching CUDA host, substitute the device's
actual architecture in the following command. This example targets sm_89.

~~~sh
d=tests/gpu/experiments
out="$(mktemp -d)"
nvcc -std=c++20 -O3 -arch=sm_89 --prec-div=true --ftz=false \
    "$d/cuda_mi_count_ratio.cu" -o "$out/check"
"$out/check"
compute-sanitizer --tool memcheck --error-exitcode 93 "$out/check"
~~~

[The probe](cuda_mi_count_ratio.cu) uses the same
[device function](mi_count_ratio.cuh) as the local scorer. An integer
long-division oracle independently supplies the expected bits. It checks
all positive c ≤ n through n = 1024, powers of two and their neighbors,
near-midpoint cases, full-width denominators and reproducible sampled
ratios. It also requires failures of a bare reciprocal multiply on 3/5
and a split residual on 5/6. A mismatch stops the check.

The arithmetic check cannot establish the generated code's resource
cost, full estimator parity, performance, graph behavior or significance
decisions. Use matched ordinary and experimental libraries for those
questions. Do not install the experimental payload in a standard package.
Rollback consists of rebuilding with the option off.

The [Ada evidence](../../../docs/evidence/v1.1-cuda-mi-count-ratio/README.md)
records both failed shortcuts, the installed-library comparisons, maxT
decision checks and an offline replay. No latency claim follows from the
static instruction counts.
