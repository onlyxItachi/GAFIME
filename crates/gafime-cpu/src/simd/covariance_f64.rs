//! Binary64-only Pearson reduction kernels.
//!
//! The public fp64 profile reaches this module with binary64 resident values.
//! Every SIMD rung loads, reduces, and finalizes those values as `f64`; there is
//! no narrower staging type and no fused multiply-add arithmetic.

use super::{
    covariance_common::{finalize_correlation_f64, EqualVectorParts},
    isa::finite_dispatch_isa,
};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PearsonMomentsF64 {
    n: usize,
    variance_x: f64,
    variance_y: f64,
    covariance: f64,
}

impl PearsonMomentsF64 {
    #[inline]
    fn finish(self) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        finalize_correlation_f64(self.variance_x, self.variance_y, self.covariance)
    }
}

/// Computes Pearson correlation entirely in binary64 arithmetic.
///
/// Finite equal-length inputs use the widest supported ISA rung. If either
/// input contains a non-finite value, the scalar implementation preserves the
/// established pair-filtering behavior.
#[inline]
pub fn pearson_corr_f64(x: &[f64], y: &[f64]) -> f64 {
    pearson_moments_f64(x, y).finish()
}

// A tie replaces consecutive positions by their average, preserving the
// total and reducing the sum of squares about the mean. Twice the raw
// midranks are nonnegative integers with sum n(n-1), so all first-pass
// partial sums are exact throughout the guarded range.
//
// The stronger guard certifies every centered moment as well. For doubled
// centered ranks the untied sum of squares is n(n²-1)/3. Cauchy-Schwarz
// bounds even the sum of absolute cross products by that same quantity.
// With the bound <= 2^53 every product and partial sum of integer units
// is exact under all supported SIMD groupings. Actual units are quarters.
// Preserve the existing two-pass route outside this proof.
const EXACT_MIDRANK_ROWS: usize = 300_079;

fn exact_midrank_mean(n: usize) -> Option<f64> {
    if (1..=EXACT_MIDRANK_ROWS).contains(&n) {
        Some((n - 1) as f64 * 0.5)
    } else {
        None
    }
}

/// Both inputs must be complete zero-based midrank vectors on the same
/// paired population. The rank constructor, permutation replay and
/// multiplicity-based bootstrap reranking establish this invariant.
/// Raw features still require Pearson's first pass.
#[inline]
pub(crate) fn midrank_corr_f64(x: &[f64], y: &[f64]) -> f64 {
    let Some(mean) = exact_midrank_mean(x.len()) else {
        return pearson_corr_f64(x, y);
    };
    if x.len() != y.len() {
        return 0.0;
    }
    // Catch accidental use on a raw or filtered-after-ranking slice in
    // debug builds. The producer is still responsible for true midranks.
    debug_assert!([x, y]
        .iter()
        .all(|ranks| { ranks.iter().copied().sum::<f64>() == x.len() as f64 * mean }));
    // Reuse the very same centered reduction, including its SIMD grouping
    // and scalar tail. A constant rank vector equals the exact mean in
    // every lane, so finish() returns the original zero-variance result.
    let moments = match finite_dispatch_isa() {
        #[cfg(target_arch = "x86_64")]
        super::isa::IsaLevel::Avx512 => EqualVectorParts::new(x, y).map(|parts| {
            // SAFETY: The selector checked AVX-512F. The constructor
            // establishes both vector and tail bounds.
            unsafe { centered_moments_avx512(parts, mean, mean) }
        }),
        #[cfg(target_arch = "x86_64")]
        super::isa::IsaLevel::Avx2 => EqualVectorParts::new(x, y).map(|parts| {
            // SAFETY: AVX2 is present and both bounds are checked above.
            unsafe { centered_moments_avx2(parts, mean, mean) }
        }),
        #[cfg(target_arch = "x86_64")]
        super::isa::IsaLevel::Sse42 => EqualVectorParts::new(x, y).map(|parts| {
            // SAFETY: SSE4.2 is present and both bounds are checked above.
            unsafe { centered_moments_sse42(parts, mean, mean) }
        }),
        #[cfg(target_arch = "aarch64")]
        super::isa::IsaLevel::Neon => EqualVectorParts::new(x, y).map(|parts| {
            // SAFETY: NEON is baseline on AArch64. Both bounds are checked.
            unsafe { centered_moments_neon(parts, mean, mean) }
        }),
        _ => Some(centered_moments_scalar_f64(x, y, x.len(), mean, mean)),
    };
    moments.unwrap_or_default().finish()
}

#[inline]
fn pearson_moments_f64(x: &[f64], y: &[f64]) -> PearsonMomentsF64 {
    if x.len() != y.len() || x.is_empty() {
        return PearsonMomentsF64::default();
    }
    if let Some(axes) = finite_variance_axes_f64(x, y) {
        if axes.n == 0 {
            return PearsonMomentsF64::default();
        }
        if axes.x_constant || axes.y_constant {
            return constant_axis_moments_f64(x, y, axes);
        }
    }

    match finite_dispatch_isa() {
        #[cfg(target_arch = "x86_64")]
        super::isa::IsaLevel::Avx512 => {
            // SAFETY: The shared selector returns this rung only after its
            // matching runtime feature check. The implementation validates
            // shape and vector bounds before raw pointer use.
            unsafe { pearson_moments_avx512(x, y) }
        }
        #[cfg(target_arch = "x86_64")]
        super::isa::IsaLevel::Avx2 => {
            // SAFETY: As above, the selected target feature is present and
            // the callee validates every raw vector load.
            unsafe { pearson_moments_avx2(x, y) }
        }
        #[cfg(target_arch = "x86_64")]
        super::isa::IsaLevel::Sse42 => {
            // SAFETY: As above, the selected target feature is present and
            // the callee validates every raw vector load.
            unsafe { pearson_moments_sse42(x, y) }
        }
        #[cfg(target_arch = "aarch64")]
        super::isa::IsaLevel::Neon => {
            // SAFETY: NEON is part of the AArch64 baseline. The callee
            // validates shape and vector bounds before raw pointer use.
            unsafe { pearson_moments_neon(x, y) }
        }
        _ => pearson_moments_scalar_f64(x, y),
    }
}

// The 16 MiB budget must fit at least one binary64 target. The true
// ceiling is lower because the retained column and headers share it.
// A separate bound keeps the proof valid even if the budget changes.
const MAX_COMPACT_ROWS: usize = 1 << 21;

fn compact_center(n: usize) -> Option<i32> {
    // Even doubled first-pass sums fit exactly (n*(n-1) < 2^42).
    (1..=MAX_COMPACT_ROWS).contains(&n).then(|| (n - 1) as i32)
}

/// X and Y must be complete zero-based midranks on the same paired
/// population. X is stored doubled, Y in the ordinary reduction type.
/// Product sums may round, so retain the typed rung's grouping.
pub(crate) fn compact_midrank_corr_f64(x: &[u32], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() {
        return None;
    }
    let center = compact_center(x.len())?;
    let moments = match finite_dispatch_isa() {
        #[cfg(target_arch = "x86_64")]
        super::isa::IsaLevel::Avx512 => {
            // SAFETY: The dispatch guard checks AVX-512F on this machine.
            unsafe { compact_wide(x, y, center) }
        }
        #[cfg(target_arch = "x86_64")]
        super::isa::IsaLevel::Avx2 => {
            // SAFETY: The dispatch guard checks AVX2 on this machine.
            unsafe { compact_medium(x, y, center) }
        }
        #[cfg(target_arch = "x86_64")]
        super::isa::IsaLevel::Sse42 => compact_pair(x, y, center),
        #[cfg(target_arch = "aarch64")]
        super::isa::IsaLevel::Neon => compact_pair(x, y, center),
        // Without a matching vector schedule, regroup only within the
        // exact quarter-unit domain. Otherwise expand and use row order.
        _ => {
            exact_midrank_mean(x.len())?;
            compact_pair(x, y, center)
        }
    };
    Some(moments.finish())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn compact_wide(x: &[u32], y: &[f64], center: i32) -> PearsonMomentsF64 {
    use std::arch::x86_64::*;
    compact_moments::<16, 8>(x, y, center, |v| {
        // SAFETY: Exactly eight readable lanes and AVX-512F.
        unsafe { _mm512_reduce_add_pd(_mm512_loadu_pd(v.as_ptr())) }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn compact_medium(x: &[u32], y: &[f64], center: i32) -> PearsonMomentsF64 {
    use std::arch::x86_64::*;
    compact_moments::<8, 4>(x, y, center, |v| {
        // SAFETY: Exactly four readable lanes and AVX2.
        unsafe { horizontal_sum_avx2_pd(_mm256_loadu_pd(v.as_ptr())) }
    })
}

#[inline]
fn compact_pair(x: &[u32], y: &[f64], center: i32) -> PearsonMomentsF64 {
    compact_moments::<4, 2>(x, y, center, |[lo, hi]| lo + hi)
}

// Match centered_moments_*: a pair of vectors, an optional last
// full vector in the first accumulator, lane-wise combine, the same
// horizontal fold, then the scalar tail in row order. The sign-extended
// deviation is twice the typed one. Its magnitude is < 2^21. All products
// are exact and every nonzero partial sum has magnitude between 1/4 and
// 2^63. Scaling by powers of two commutes with each rounded addition in
// this range. Undo it before the original square root, divide and clamp.
#[inline(always)]
fn compact_moments<const DOUBLE: usize, const LANES: usize>(
    x: &[u32],
    y: &[f64],
    center: i32,
    horizontal: impl Fn([f64; LANES]) -> f64,
) -> PearsonMomentsF64 {
    assert!(DOUBLE == 2 * LANES && LANES > 0);
    debug_assert_eq!(x.len(), y.len());
    // A subrange must use its original population's center on both axes.
    let mean = f64::from(center) * 0.5;
    let mut xx = [0.; DOUBLE];
    let mut xy = [0.; DOUBLE];
    let mut yy = [0.; DOUBLE];
    let (xs, xt) = x.as_chunks::<DOUBLE>();
    let (ys, yt) = y.as_chunks::<DOUBLE>();
    for (a, b) in xs.iter().zip(ys) {
        for j in 0..DOUBLE {
            let u = f64::from(a[j] as i32 - center);
            let v = b[j] - mean;
            xx[j] += u * u;
            yy[j] += v * v;
            xy[j] += u * v;
        }
    }
    let mut start = 0;
    if xt.len() >= LANES {
        for j in 0..LANES {
            let u = f64::from(xt[j] as i32 - center);
            let v = yt[j] - mean;
            xx[j] += u * u;
            yy[j] += v * v;
            xy[j] += u * v;
        }
        start = LANES;
    }
    let fold = |a: [f64; DOUBLE]| horizontal(std::array::from_fn(|j| a[j] + a[j + LANES]));
    let mut xx = fold(xx);
    let mut yy = fold(yy);
    let mut xy = fold(xy);
    for (&r, &s) in xt[start..].iter().zip(&yt[start..]) {
        let u = f64::from(r as i32 - center);
        let v = s - mean;
        xx += u * u;
        yy += v * v;
        xy += u * v;
    }
    PearsonMomentsF64 {
        n: x.len(),
        variance_x: xx * 0.25,
        variance_y: yy,
        covariance: xy * 0.5,
    }
}

#[inline(never)]
fn pearson_moments_scalar_f64(x: &[f64], y: &[f64]) -> PearsonMomentsF64 {
    if x.len() != y.len() || x.is_empty() {
        return PearsonMomentsF64::default();
    }
    if let Some(axes) = finite_variance_axes_f64(x, y) {
        if axes.n == 0 {
            return PearsonMomentsF64::default();
        }
        if axes.x_constant || axes.y_constant {
            return constant_axis_moments_f64(x, y, axes);
        }
    }
    let mut n = 0usize;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    for (&x_value, &y_value) in x.iter().zip(y) {
        if x_value.is_finite() && y_value.is_finite() {
            n += 1;
            sum_x += x_value;
            sum_y += y_value;
        }
    }
    if n == 0 {
        return PearsonMomentsF64::default();
    }
    centered_moments_scalar_f64(x, y, n, sum_x / n as f64, sum_y / n as f64)
}

struct FiniteVarianceAxesF64 {
    n: usize,
    x_constant: bool,
    y_constant: bool,
}

#[inline]
fn finite_variance_axes_f64(x: &[f64], y: &[f64]) -> Option<FiniteVarianceAxesF64> {
    let mut n = 0usize;
    let mut first_x = 0.0f64;
    let mut first_y = 0.0f64;
    let mut x_constant = true;
    let mut y_constant = true;
    for (&x_value, &y_value) in x.iter().zip(y) {
        if x_value.is_finite() && y_value.is_finite() {
            if n == 0 {
                first_x = x_value;
                first_y = y_value;
            } else {
                if x_constant && x_value != first_x {
                    x_constant = false;
                }
                if y_constant && y_value != first_y {
                    y_constant = false;
                }
                if !x_constant && !y_constant {
                    return None;
                }
            }
            n += 1;
        }
    }
    Some(FiniteVarianceAxesF64 {
        n,
        x_constant,
        y_constant,
    })
}

#[inline(never)]
fn constant_axis_moments_f64(
    x: &[f64],
    y: &[f64],
    axes: FiniteVarianceAxesF64,
) -> PearsonMomentsF64 {
    debug_assert!(axes.n > 0);
    debug_assert!(axes.x_constant || axes.y_constant);
    let mut out = PearsonMomentsF64 {
        n: axes.n,
        ..PearsonMomentsF64::default()
    };
    if axes.x_constant && axes.y_constant {
        return out;
    }

    if axes.x_constant {
        let mut sum_y = 0.0f64;
        for (&x_value, &y_value) in x.iter().zip(y) {
            if x_value.is_finite() && y_value.is_finite() {
                sum_y += y_value;
            }
        }
        let mean_y = sum_y / axes.n as f64;
        for (&x_value, &y_value) in x.iter().zip(y) {
            if x_value.is_finite() && y_value.is_finite() {
                let dy = y_value - mean_y;
                out.variance_y += dy * dy;
            }
        }
    } else {
        let mut sum_x = 0.0f64;
        for (&x_value, &y_value) in x.iter().zip(y) {
            if x_value.is_finite() && y_value.is_finite() {
                sum_x += x_value;
            }
        }
        let mean_x = sum_x / axes.n as f64;
        for (&x_value, &y_value) in x.iter().zip(y) {
            if x_value.is_finite() && y_value.is_finite() {
                let dx = x_value - mean_x;
                out.variance_x += dx * dx;
            }
        }
    }
    out
}

#[inline(never)]
fn centered_moments_scalar_f64(
    x: &[f64],
    y: &[f64],
    n: usize,
    mean_x: f64,
    mean_y: f64,
) -> PearsonMomentsF64 {
    let mut out = PearsonMomentsF64 {
        n,
        ..PearsonMomentsF64::default()
    };
    for (&x_value, &y_value) in x.iter().zip(y) {
        if x_value.is_finite() && y_value.is_finite() {
            let dx = x_value - mean_x;
            let dy = y_value - mean_y;
            out.variance_x += dx * dx;
            out.variance_y += dy * dy;
            out.covariance += dx * dy;
        }
    }
    out
}

/// Computes f64 Pearson moments with AVX-512F lanes.
///
/// # Safety
///
/// The caller must ensure the current CPU supports AVX-512F. Input shape and
/// vector-load bounds are validated before any raw pointer is dereferenced.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn pearson_moments_avx512(x: &[f64], y: &[f64]) -> PearsonMomentsF64 {
    use std::arch::x86_64::*;

    let Some(parts) = EqualVectorParts::<f64, 8>::new(x, y) else {
        return PearsonMomentsF64::default();
    };
    let mut sum_x0 = _mm512_setzero_pd();
    let mut sum_x1 = _mm512_setzero_pd();
    let mut sum_y0 = _mm512_setzero_pd();
    let mut sum_y1 = _mm512_setzero_pd();
    for chunk in 0..parts.chunks() {
        let offset = chunk * 8;
        let xv = _mm512_loadu_pd(parts.x_prefix.as_ptr().add(offset));
        let yv = _mm512_loadu_pd(parts.y_prefix.as_ptr().add(offset));
        if !all_finite_avx512_pd(xv, yv) {
            return pearson_moments_scalar_f64(x, y);
        }
        if chunk & 1 == 0 {
            sum_x0 = _mm512_add_pd(sum_x0, xv);
            sum_y0 = _mm512_add_pd(sum_y0, yv);
        } else {
            sum_x1 = _mm512_add_pd(sum_x1, xv);
            sum_y1 = _mm512_add_pd(sum_y1, yv);
        }
    }

    let mut sum_x = _mm512_reduce_add_pd(_mm512_add_pd(sum_x0, sum_x1));
    let mut sum_y = _mm512_reduce_add_pd(_mm512_add_pd(sum_y0, sum_y1));
    for (&x_value, &y_value) in parts.x_tail.iter().zip(parts.y_tail) {
        if !x_value.is_finite() || !y_value.is_finite() {
            return pearson_moments_scalar_f64(x, y);
        }
        sum_x += x_value;
        sum_y += y_value;
    }
    let n = parts.len();
    centered_moments_avx512(parts, sum_x / n as f64, sum_y / n as f64)
}

/// Checks two AVX-512F vectors for finite values.
///
/// # Safety
///
/// The caller must ensure the current CPU supports AVX-512F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn all_finite_avx512_pd(
    x: std::arch::x86_64::__m512d,
    y: std::arch::x86_64::__m512d,
) -> bool {
    use std::arch::x86_64::*;

    let upper = _mm512_set1_pd(f64::INFINITY);
    let lower = _mm512_set1_pd(f64::NEG_INFINITY);
    let x_mask =
        _mm512_cmp_pd_mask(x, upper, _CMP_LT_OQ) & _mm512_cmp_pd_mask(x, lower, _CMP_GT_OQ);
    let y_mask =
        _mm512_cmp_pd_mask(y, upper, _CMP_LT_OQ) & _mm512_cmp_pd_mask(y, lower, _CMP_GT_OQ);
    x_mask == u8::MAX && y_mask == u8::MAX
}

/// Accumulates centered f64 moments with AVX-512F lanes.
///
/// # Safety
///
/// The caller must ensure the current CPU supports AVX-512F. The two prefixes
/// must have equal lengths divisible by 8, and the tails must have equal
/// lengths. `EqualVectorParts::new` establishes those bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn centered_moments_avx512(
    parts: EqualVectorParts<'_, f64, 8>,
    mean_x: f64,
    mean_y: f64,
) -> PearsonMomentsF64 {
    use std::arch::x86_64::*;

    let mean_x_vec = _mm512_set1_pd(mean_x);
    let mean_y_vec = _mm512_set1_pd(mean_y);
    let mut xx0 = _mm512_setzero_pd();
    let mut xx1 = _mm512_setzero_pd();
    let mut yy0 = _mm512_setzero_pd();
    let mut yy1 = _mm512_setzero_pd();
    let mut xy0 = _mm512_setzero_pd();
    let mut xy1 = _mm512_setzero_pd();
    for chunk in 0..parts.chunks() {
        let offset = chunk * 8;
        let dx = _mm512_sub_pd(
            _mm512_loadu_pd(parts.x_prefix.as_ptr().add(offset)),
            mean_x_vec,
        );
        let dy = _mm512_sub_pd(
            _mm512_loadu_pd(parts.y_prefix.as_ptr().add(offset)),
            mean_y_vec,
        );
        if chunk & 1 == 0 {
            xx0 = _mm512_add_pd(xx0, _mm512_mul_pd(dx, dx));
            yy0 = _mm512_add_pd(yy0, _mm512_mul_pd(dy, dy));
            xy0 = _mm512_add_pd(xy0, _mm512_mul_pd(dx, dy));
        } else {
            xx1 = _mm512_add_pd(xx1, _mm512_mul_pd(dx, dx));
            yy1 = _mm512_add_pd(yy1, _mm512_mul_pd(dy, dy));
            xy1 = _mm512_add_pd(xy1, _mm512_mul_pd(dx, dy));
        }
    }

    let mut out = PearsonMomentsF64 {
        n: parts.len(),
        variance_x: _mm512_reduce_add_pd(_mm512_add_pd(xx0, xx1)),
        variance_y: _mm512_reduce_add_pd(_mm512_add_pd(yy0, yy1)),
        covariance: _mm512_reduce_add_pd(_mm512_add_pd(xy0, xy1)),
    };
    accumulate_centered_tail_f64(&mut out, parts.x_tail, parts.y_tail, mean_x, mean_y);
    out
}

/// Computes f64 Pearson moments with AVX2 lanes.
///
/// # Safety
///
/// The caller must ensure the current CPU supports AVX2. Input shape and
/// vector-load bounds are validated before any raw pointer is dereferenced.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn pearson_moments_avx2(x: &[f64], y: &[f64]) -> PearsonMomentsF64 {
    use std::arch::x86_64::*;

    let Some(parts) = EqualVectorParts::<f64, 4>::new(x, y) else {
        return PearsonMomentsF64::default();
    };
    let mut sum_x0 = _mm256_setzero_pd();
    let mut sum_x1 = _mm256_setzero_pd();
    let mut sum_y0 = _mm256_setzero_pd();
    let mut sum_y1 = _mm256_setzero_pd();
    for chunk in 0..parts.chunks() {
        let offset = chunk * 4;
        let xv = _mm256_loadu_pd(parts.x_prefix.as_ptr().add(offset));
        let yv = _mm256_loadu_pd(parts.y_prefix.as_ptr().add(offset));
        if !all_finite_avx2_pd(xv, yv) {
            return pearson_moments_scalar_f64(x, y);
        }
        if chunk & 1 == 0 {
            sum_x0 = _mm256_add_pd(sum_x0, xv);
            sum_y0 = _mm256_add_pd(sum_y0, yv);
        } else {
            sum_x1 = _mm256_add_pd(sum_x1, xv);
            sum_y1 = _mm256_add_pd(sum_y1, yv);
        }
    }

    let mut sum_x = horizontal_sum_avx2_pd(_mm256_add_pd(sum_x0, sum_x1));
    let mut sum_y = horizontal_sum_avx2_pd(_mm256_add_pd(sum_y0, sum_y1));
    for (&x_value, &y_value) in parts.x_tail.iter().zip(parts.y_tail) {
        if !x_value.is_finite() || !y_value.is_finite() {
            return pearson_moments_scalar_f64(x, y);
        }
        sum_x += x_value;
        sum_y += y_value;
    }
    let n = parts.len();
    centered_moments_avx2(parts, sum_x / n as f64, sum_y / n as f64)
}

/// Checks two AVX2 vectors for finite values.
///
/// # Safety
///
/// The caller must ensure the current CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn all_finite_avx2_pd(x: std::arch::x86_64::__m256d, y: std::arch::x86_64::__m256d) -> bool {
    use std::arch::x86_64::*;

    let upper = _mm256_set1_pd(f64::INFINITY);
    let lower = _mm256_set1_pd(f64::NEG_INFINITY);
    let x_mask = _mm256_and_pd(
        _mm256_cmp_pd(x, upper, _CMP_LT_OQ),
        _mm256_cmp_pd(x, lower, _CMP_GT_OQ),
    );
    let y_mask = _mm256_and_pd(
        _mm256_cmp_pd(y, upper, _CMP_LT_OQ),
        _mm256_cmp_pd(y, lower, _CMP_GT_OQ),
    );
    _mm256_movemask_pd(x_mask) == 0b1111 && _mm256_movemask_pd(y_mask) == 0b1111
}

/// Accumulates centered f64 moments with AVX2 lanes.
///
/// # Safety
///
/// The caller must ensure the current CPU supports AVX2. The two prefixes must
/// have equal lengths divisible by 4, and the tails must have equal lengths.
/// `EqualVectorParts::new` establishes those bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn centered_moments_avx2(
    parts: EqualVectorParts<'_, f64, 4>,
    mean_x: f64,
    mean_y: f64,
) -> PearsonMomentsF64 {
    use std::arch::x86_64::*;

    let mean_x_vec = _mm256_set1_pd(mean_x);
    let mean_y_vec = _mm256_set1_pd(mean_y);
    let mut xx0 = _mm256_setzero_pd();
    let mut xx1 = _mm256_setzero_pd();
    let mut yy0 = _mm256_setzero_pd();
    let mut yy1 = _mm256_setzero_pd();
    let mut xy0 = _mm256_setzero_pd();
    let mut xy1 = _mm256_setzero_pd();
    for chunk in 0..parts.chunks() {
        let offset = chunk * 4;
        let dx = _mm256_sub_pd(
            _mm256_loadu_pd(parts.x_prefix.as_ptr().add(offset)),
            mean_x_vec,
        );
        let dy = _mm256_sub_pd(
            _mm256_loadu_pd(parts.y_prefix.as_ptr().add(offset)),
            mean_y_vec,
        );
        if chunk & 1 == 0 {
            xx0 = _mm256_add_pd(xx0, _mm256_mul_pd(dx, dx));
            yy0 = _mm256_add_pd(yy0, _mm256_mul_pd(dy, dy));
            xy0 = _mm256_add_pd(xy0, _mm256_mul_pd(dx, dy));
        } else {
            xx1 = _mm256_add_pd(xx1, _mm256_mul_pd(dx, dx));
            yy1 = _mm256_add_pd(yy1, _mm256_mul_pd(dy, dy));
            xy1 = _mm256_add_pd(xy1, _mm256_mul_pd(dx, dy));
        }
    }

    let mut out = PearsonMomentsF64 {
        n: parts.len(),
        variance_x: horizontal_sum_avx2_pd(_mm256_add_pd(xx0, xx1)),
        variance_y: horizontal_sum_avx2_pd(_mm256_add_pd(yy0, yy1)),
        covariance: horizontal_sum_avx2_pd(_mm256_add_pd(xy0, xy1)),
    };
    accumulate_centered_tail_f64(&mut out, parts.x_tail, parts.y_tail, mean_x, mean_y);
    out
}

/// Reduces four f64 AVX2 lanes.
///
/// # Safety
///
/// The caller must ensure the current CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn horizontal_sum_avx2_pd(values: std::arch::x86_64::__m256d) -> f64 {
    let mut lanes = [0.0f64; 4];
    std::arch::x86_64::_mm256_storeu_pd(lanes.as_mut_ptr(), values);
    lanes.into_iter().sum()
}

/// Computes f64 Pearson moments with SSE4.2 lanes.
///
/// # Safety
///
/// The caller must ensure the current CPU supports SSE4.2. Input shape and
/// vector-load bounds are validated before any raw pointer is dereferenced.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
#[inline(never)]
unsafe fn pearson_moments_sse42(x: &[f64], y: &[f64]) -> PearsonMomentsF64 {
    use std::arch::x86_64::*;

    let Some(parts) = EqualVectorParts::<f64, 2>::new(x, y) else {
        return PearsonMomentsF64::default();
    };
    let mut sum_x0 = _mm_setzero_pd();
    let mut sum_x1 = _mm_setzero_pd();
    let mut sum_y0 = _mm_setzero_pd();
    let mut sum_y1 = _mm_setzero_pd();
    for chunk in 0..parts.chunks() {
        let offset = chunk * 2;
        let xv = _mm_loadu_pd(parts.x_prefix.as_ptr().add(offset));
        let yv = _mm_loadu_pd(parts.y_prefix.as_ptr().add(offset));
        if !all_finite_sse_pd(xv, yv) {
            return pearson_moments_scalar_f64(x, y);
        }
        if chunk & 1 == 0 {
            sum_x0 = _mm_add_pd(sum_x0, xv);
            sum_y0 = _mm_add_pd(sum_y0, yv);
        } else {
            sum_x1 = _mm_add_pd(sum_x1, xv);
            sum_y1 = _mm_add_pd(sum_y1, yv);
        }
    }

    let mut sum_x = horizontal_sum_sse_pd(_mm_add_pd(sum_x0, sum_x1));
    let mut sum_y = horizontal_sum_sse_pd(_mm_add_pd(sum_y0, sum_y1));
    for (&x_value, &y_value) in parts.x_tail.iter().zip(parts.y_tail) {
        if !x_value.is_finite() || !y_value.is_finite() {
            return pearson_moments_scalar_f64(x, y);
        }
        sum_x += x_value;
        sum_y += y_value;
    }
    let n = parts.len();
    centered_moments_sse42(parts, sum_x / n as f64, sum_y / n as f64)
}

/// Checks two SSE4.2 vectors for finite values.
///
/// # Safety
///
/// The caller must ensure the current CPU supports SSE4.2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
#[inline]
unsafe fn all_finite_sse_pd(x: std::arch::x86_64::__m128d, y: std::arch::x86_64::__m128d) -> bool {
    use std::arch::x86_64::*;

    let upper = _mm_set1_pd(f64::INFINITY);
    let lower = _mm_set1_pd(f64::NEG_INFINITY);
    let x_mask = _mm_and_pd(_mm_cmplt_pd(x, upper), _mm_cmpgt_pd(x, lower));
    let y_mask = _mm_and_pd(_mm_cmplt_pd(y, upper), _mm_cmpgt_pd(y, lower));
    _mm_movemask_pd(x_mask) == 0b11 && _mm_movemask_pd(y_mask) == 0b11
}

/// Accumulates centered f64 moments with SSE4.2 lanes.
///
/// # Safety
///
/// The caller must ensure the current CPU supports SSE4.2. The two prefixes
/// must have equal lengths divisible by 2, and the tails must have equal
/// lengths. `EqualVectorParts::new` establishes those bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
#[inline(never)]
unsafe fn centered_moments_sse42(
    parts: EqualVectorParts<'_, f64, 2>,
    mean_x: f64,
    mean_y: f64,
) -> PearsonMomentsF64 {
    use std::arch::x86_64::*;

    let mean_x_vec = _mm_set1_pd(mean_x);
    let mean_y_vec = _mm_set1_pd(mean_y);
    let mut xx0 = _mm_setzero_pd();
    let mut xx1 = _mm_setzero_pd();
    let mut yy0 = _mm_setzero_pd();
    let mut yy1 = _mm_setzero_pd();
    let mut xy0 = _mm_setzero_pd();
    let mut xy1 = _mm_setzero_pd();
    for chunk in 0..parts.chunks() {
        let offset = chunk * 2;
        let dx = _mm_sub_pd(
            _mm_loadu_pd(parts.x_prefix.as_ptr().add(offset)),
            mean_x_vec,
        );
        let dy = _mm_sub_pd(
            _mm_loadu_pd(parts.y_prefix.as_ptr().add(offset)),
            mean_y_vec,
        );
        if chunk & 1 == 0 {
            xx0 = _mm_add_pd(xx0, _mm_mul_pd(dx, dx));
            yy0 = _mm_add_pd(yy0, _mm_mul_pd(dy, dy));
            xy0 = _mm_add_pd(xy0, _mm_mul_pd(dx, dy));
        } else {
            xx1 = _mm_add_pd(xx1, _mm_mul_pd(dx, dx));
            yy1 = _mm_add_pd(yy1, _mm_mul_pd(dy, dy));
            xy1 = _mm_add_pd(xy1, _mm_mul_pd(dx, dy));
        }
    }

    let mut out = PearsonMomentsF64 {
        n: parts.len(),
        variance_x: horizontal_sum_sse_pd(_mm_add_pd(xx0, xx1)),
        variance_y: horizontal_sum_sse_pd(_mm_add_pd(yy0, yy1)),
        covariance: horizontal_sum_sse_pd(_mm_add_pd(xy0, xy1)),
    };
    accumulate_centered_tail_f64(&mut out, parts.x_tail, parts.y_tail, mean_x, mean_y);
    out
}

/// Reduces two f64 SSE4.2 lanes.
///
/// # Safety
///
/// The caller must ensure the current CPU supports SSE4.2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
#[inline]
unsafe fn horizontal_sum_sse_pd(values: std::arch::x86_64::__m128d) -> f64 {
    let mut lanes = [0.0f64; 2];
    std::arch::x86_64::_mm_storeu_pd(lanes.as_mut_ptr(), values);
    lanes.into_iter().sum()
}

/// Computes f64 Pearson moments with NEON lanes.
///
/// # Safety
///
/// The caller must ensure the current CPU supports NEON. Input shape and
/// vector-load bounds are validated before any raw pointer is dereferenced.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline(never)]
unsafe fn pearson_moments_neon(x: &[f64], y: &[f64]) -> PearsonMomentsF64 {
    use std::arch::aarch64::*;

    let Some(parts) = EqualVectorParts::<f64, 2>::new(x, y) else {
        return PearsonMomentsF64::default();
    };
    let mut sum_x0 = vdupq_n_f64(0.0);
    let mut sum_x1 = vdupq_n_f64(0.0);
    let mut sum_y0 = vdupq_n_f64(0.0);
    let mut sum_y1 = vdupq_n_f64(0.0);
    for chunk in 0..parts.chunks() {
        let offset = chunk * 2;
        let xv = vld1q_f64(parts.x_prefix.as_ptr().add(offset));
        let yv = vld1q_f64(parts.y_prefix.as_ptr().add(offset));
        if !all_finite_neon_f64(xv, yv) {
            return pearson_moments_scalar_f64(x, y);
        }
        if chunk & 1 == 0 {
            sum_x0 = vaddq_f64(sum_x0, xv);
            sum_y0 = vaddq_f64(sum_y0, yv);
        } else {
            sum_x1 = vaddq_f64(sum_x1, xv);
            sum_y1 = vaddq_f64(sum_y1, yv);
        }
    }

    let mut sum_x = vaddvq_f64(vaddq_f64(sum_x0, sum_x1));
    let mut sum_y = vaddvq_f64(vaddq_f64(sum_y0, sum_y1));
    for (&x_value, &y_value) in parts.x_tail.iter().zip(parts.y_tail) {
        if !x_value.is_finite() || !y_value.is_finite() {
            return pearson_moments_scalar_f64(x, y);
        }
        sum_x += x_value;
        sum_y += y_value;
    }
    let n = parts.len();
    centered_moments_neon(parts, sum_x / n as f64, sum_y / n as f64)
}

/// Checks two NEON vectors for finite values.
///
/// # Safety
///
/// The caller must ensure the current CPU supports NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn all_finite_neon_f64(
    x: std::arch::aarch64::float64x2_t,
    y: std::arch::aarch64::float64x2_t,
) -> bool {
    use std::arch::aarch64::*;

    let upper = vdupq_n_f64(f64::INFINITY);
    let lower = vdupq_n_f64(f64::NEG_INFINITY);
    let x_mask = vandq_u64(vcltq_f64(x, upper), vcgtq_f64(x, lower));
    let y_mask = vandq_u64(vcltq_f64(y, upper), vcgtq_f64(y, lower));
    vgetq_lane_u64(x_mask, 0) == u64::MAX
        && vgetq_lane_u64(x_mask, 1) == u64::MAX
        && vgetq_lane_u64(y_mask, 0) == u64::MAX
        && vgetq_lane_u64(y_mask, 1) == u64::MAX
}

/// Accumulates centered f64 moments with NEON lanes.
///
/// # Safety
///
/// The caller must ensure the current CPU supports NEON. The two prefixes must
/// have equal lengths divisible by 2, and the tails must have equal lengths.
/// `EqualVectorParts::new` establishes those bounds.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline(never)]
unsafe fn centered_moments_neon(
    parts: EqualVectorParts<'_, f64, 2>,
    mean_x: f64,
    mean_y: f64,
) -> PearsonMomentsF64 {
    use std::arch::aarch64::*;

    let mean_x_vec = vdupq_n_f64(mean_x);
    let mean_y_vec = vdupq_n_f64(mean_y);
    let mut xx0 = vdupq_n_f64(0.0);
    let mut xx1 = vdupq_n_f64(0.0);
    let mut yy0 = vdupq_n_f64(0.0);
    let mut yy1 = vdupq_n_f64(0.0);
    let mut xy0 = vdupq_n_f64(0.0);
    let mut xy1 = vdupq_n_f64(0.0);
    for chunk in 0..parts.chunks() {
        let offset = chunk * 2;
        let dx = vsubq_f64(vld1q_f64(parts.x_prefix.as_ptr().add(offset)), mean_x_vec);
        let dy = vsubq_f64(vld1q_f64(parts.y_prefix.as_ptr().add(offset)), mean_y_vec);
        if chunk & 1 == 0 {
            xx0 = vaddq_f64(xx0, vmulq_f64(dx, dx));
            yy0 = vaddq_f64(yy0, vmulq_f64(dy, dy));
            xy0 = vaddq_f64(xy0, vmulq_f64(dx, dy));
        } else {
            xx1 = vaddq_f64(xx1, vmulq_f64(dx, dx));
            yy1 = vaddq_f64(yy1, vmulq_f64(dy, dy));
            xy1 = vaddq_f64(xy1, vmulq_f64(dx, dy));
        }
    }

    let mut out = PearsonMomentsF64 {
        n: parts.len(),
        variance_x: vaddvq_f64(vaddq_f64(xx0, xx1)),
        variance_y: vaddvq_f64(vaddq_f64(yy0, yy1)),
        covariance: vaddvq_f64(vaddq_f64(xy0, xy1)),
    };
    accumulate_centered_tail_f64(&mut out, parts.x_tail, parts.y_tail, mean_x, mean_y);
    out
}

#[inline]
fn accumulate_centered_tail_f64(
    out: &mut PearsonMomentsF64,
    x: &[f64],
    y: &[f64],
    mean_x: f64,
    mean_y: f64,
) {
    for (&x_value, &y_value) in x.iter().zip(y) {
        let dx = x_value - mean_x;
        let dy = y_value - mean_y;
        out.variance_x += dx * dx;
        out.variance_y += dy * dy;
        out.covariance += dx * dy;
    }
}

#[cfg(test)]
mod tests {
    use std::{hint::black_box, time::Instant};

    use super::super::covariance_common::{finalize_r2_f64, FP64_SIMD_REGROUPING_TOLERANCE};
    use super::*;

    #[test]
    fn exact_center_is_bounded_by_binary64_centered_moments() {
        let n = EXACT_MIDRANK_ROWS as u128;
        let limit = 1u128 << f64::MANTISSA_DIGITS;
        assert!(n * (n - 1) <= limit);
        let squares = |rows: u128| rows * (rows * rows - 1) / 3;
        assert!(squares(n) <= limit);
        assert!(squares(n + 1) > limit);
        assert_eq!(exact_midrank_mean(0), None);
        assert_eq!(exact_midrank_mean(1), Some(0.0));
        assert_eq!(exact_midrank_mean(2), Some(0.5));
        assert_eq!(exact_midrank_mean(300_079), Some(150_039.0));
        assert_eq!(exact_midrank_mean(300_080), None);
        assert_eq!(exact_midrank_mean(usize::MAX), None);
    }

    #[test]
    fn compact_subranges_use_the_same_population_center_on_both_axes() {
        // A one-row subrange of the untied pair [0, 1]. Centering
        // locally on either axis would give a zero cross product.
        let first = compact_pair(&[0], &[0.0], 1);
        assert_eq!(first.variance_x, 0.25);
        assert_eq!(first.variance_y, 0.25);
        assert_eq!(first.covariance, 0.25);
        let head = [0, 2, 4, 6, 8];
        let reflected = [6.0, 5.0, 4.0, 3.0, 2.0];
        let part = compact_pair(&head, &reflected, 6);
        assert_eq!(part.n, 5);
        assert_eq!(part.variance_x, 15.0);
        assert_eq!(part.variance_y, 15.0);
        assert_eq!(part.covariance, -15.0);
    }

    #[test]
    fn compact_ranks_decline_missing_or_incompatible_inputs() {
        assert_eq!(compact_midrank_corr_f64(&[], &[]), None);
        assert_eq!(compact_midrank_corr_f64(&[0], &[]), None);
        assert_eq!(compact_midrank_corr_f64(&[0, 2], &[0.0]), None);
        assert_eq!(compact_midrank_corr_f64(&[0], &[0.0, 1.0]), None);
        assert_eq!(compact_midrank_corr_f64(&[0], &[0.0]), Some(0.0));
    }

    #[test]
    fn compact_guard_includes_only_positive_lengths_within_the_order_bound() {
        assert_eq!(compact_center(0), None);
        assert_eq!(compact_center(1), Some(0));
        assert_eq!(compact_center(1 << 21), Some(2_097_151));
        assert_eq!(compact_center((1 << 21) + 1), None);
        assert_eq!(compact_center(usize::MAX), None);
    }

    #[test]
    fn long_compact_constant_axis_keeps_zero_score() {
        let n = 350_115;
        let constant = vec![((n - 1) as f64) * 0.5; n];
        let varying = (0..n).map(|i| i as f64).collect::<Vec<_>>();
        for (a, b) in [
            (&constant, &varying),
            (&varying, &constant),
            (&constant, &constant),
        ] {
            let codes = a.iter().map(|v| (2.0 * v) as u32).collect::<Vec<_>>();
            let typed = midrank_corr_f64(a, b);
            assert_eq!(typed.to_bits(), 0f64.to_bits());
            // Only the score is observable. The general dispatcher may
            // bypass SIMD for the other axis when one rank is constant.
            if let Some(direct) = compact_midrank_corr_f64(&codes, b) {
                assert_eq!(direct.to_bits(), typed.to_bits());
            }
        }
    }

    #[test]
    fn long_ties_retain_the_existing_grouping_and_clamp() {
        for n in [300_080, 350_115, 524_291] {
            let x = (0..n).map(f64::from).collect::<Vec<_>>();
            let mut y = x.clone();
            for pair in y.as_chunks_mut::<2>().0 {
                let rank = pair[0] + 0.5;
                pair.fill(rank);
            }
            let codes = (0..n).map(|r| (2 * r) as u32).collect::<Vec<_>>();
            let direct = compact_midrank_corr_f64(&codes, &y);
            if matches!(finite_dispatch_isa(), super::super::isa::IsaLevel::Scalar) {
                assert_eq!(direct, None);
            } else {
                assert_eq!(
                    direct.unwrap().to_bits(),
                    pearson_corr_f64(&x, &y).to_bits()
                );
            }
            assert_eq!(
                midrank_corr_f64(&x, &y).to_bits(),
                pearson_corr_f64(&x, &y).to_bits()
            );
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn compact_paired_lanes_preserve_tails_outside_the_exact_domain() {
        // Check even vectors, an odd vector and unequal scalar tails.
        // The correlation alone can hide moment differences after clamping.
        for n in [
            350_112usize,
            350_113,
            350_119,
            350_120,
            350_125,
            350_127,
            1_048_575,
        ] {
            let mut x: Vec<_> = (0..n).map(|v| v as f64).collect();
            let mut y = x.clone();
            for pair in y.as_chunks_mut::<2>().0 {
                let rank = pair[0] + 0.5;
                pair.fill(rank);
            }
            x.swap(n - 1, 0);
            let codes: Vec<_> = x.iter().map(|&r| (r * 2.0) as u32).collect();
            let center = compact_center(n).unwrap();
            let bits = |v: PearsonMomentsF64| {
                (
                    v.n,
                    v.variance_x.to_bits(),
                    v.variance_y.to_bits(),
                    v.covariance.to_bits(),
                )
            };
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx512f") {
                    // SAFETY: Checked ISA. Both inputs have n elements.
                    unsafe {
                        assert_eq!(
                            bits(compact_wide(&codes, &y, center)),
                            bits(pearson_moments_avx512(&x, &y))
                        );
                    }
                }
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: Checked ISA. Both inputs have n elements.
                    unsafe {
                        assert_eq!(
                            bits(compact_medium(&codes, &y, center)),
                            bits(pearson_moments_avx2(&x, &y))
                        );
                    }
                }
                if std::is_x86_feature_detected!("sse4.2") {
                    // SAFETY: Checked ISA. Both inputs have n elements.
                    unsafe {
                        assert_eq!(
                            bits(compact_pair(&codes, &y, center)),
                            bits(pearson_moments_sse42(&x, &y))
                        );
                    }
                }
            }
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is baseline and both vectors have n elements.
            unsafe {
                assert_eq!(
                    bits(compact_pair(&codes, &y, center)),
                    bits(pearson_moments_neon(&x, &y))
                );
            }
        }
    }

    #[test]
    fn exact_center_matches_the_public_pearson_reduction_bit_for_bit() {
        // The even neighbor retains quarter units near the bound.
        for n in (1..=65).chain([255, 256, 257, 4097, 65_537, 300_078, 300_079]) {
            let x = (0..n).map(|i| i as f64).collect::<Vec<_>>();
            let mut y = x.clone();
            for block in y.chunks_mut(7) {
                let mid = (block[0] + block[block.len() - 1]) * 0.5;
                block.fill(mid);
            }
            y.reverse();
            y.rotate_left(n / 3);
            let constant = vec![(n - 1) as f64 * 0.5; n];
            for (a, b) in [
                (&x, &y),
                (&y, &x),
                (&y, &y),
                (&x, &constant),
                (&constant, &y),
            ] {
                assert_eq!(
                    midrank_corr_f64(a, b).to_bits(),
                    pearson_corr_f64(a, b).to_bits(),
                    "n={n}"
                );
                // Within the guarded domain every rung must match both
                // its own two-pass predecessor and the scalar result.
                let mean = exact_midrank_mean(n).unwrap();
                let scalar = pearson_moments_scalar_f64(a, b);
                let check = |m: PearsonMomentsF64| {
                    assert_eq!(m.n, scalar.n);
                    assert_eq!(m.variance_x.to_bits(), scalar.variance_x.to_bits());
                    assert_eq!(m.variance_y.to_bits(), scalar.variance_y.to_bits());
                    assert_eq!(m.covariance.to_bits(), scalar.covariance.to_bits());
                    assert_eq!(m.finish().to_bits(), scalar.finish().to_bits());
                };
                check(centered_moments_scalar_f64(a, b, n, mean, mean));
                let codes: Vec<_> = a.iter().map(|v| (2.0 * v) as u32).collect();
                assert_eq!(
                    compact_midrank_corr_f64(&codes, b).unwrap().to_bits(),
                    scalar.finish().to_bits()
                );
                let center = compact_center(n).unwrap();
                check(compact_pair(&codes, b, center));
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                {
                    macro_rules! check_rung {
                        ($centered:ident, $ordinary:ident) => {{
                            let parts = EqualVectorParts::new(a, b).unwrap();
                            // SAFETY: Checked ISA or AArch64 baseline, bounds
                            // proven for both vectors by EqualVectorParts.
                            unsafe {
                                check($centered(parts, mean, mean));
                                check($ordinary(a, b));
                            }
                        }};
                    }
                    #[cfg(target_arch = "x86_64")]
                    {
                        if std::is_x86_feature_detected!("avx512f") {
                            // SAFETY: The AVX-512F feature was detected above.
                            check(unsafe { compact_wide(&codes, b, center) });
                            check_rung!(centered_moments_avx512, pearson_moments_avx512);
                        }
                        if std::is_x86_feature_detected!("avx2") {
                            // SAFETY: The AVX2 feature was detected above.
                            check(unsafe { compact_medium(&codes, b, center) });
                            check_rung!(centered_moments_avx2, pearson_moments_avx2);
                        }
                        if std::is_x86_feature_detected!("sse4.2") {
                            check_rung!(centered_moments_sse42, pearson_moments_sse42);
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    check_rung!(centered_moments_neon, pearson_moments_neon);
                }
            }
        }
    }

    fn dataset(len: usize) -> (Vec<f64>, Vec<f64>) {
        let x = (0..len)
            .map(|index| {
                let value = index as f64 + 1.0;
                value.sin() * 0.25 + value * 0.001
            })
            .collect::<Vec<_>>();
        let y = (0..len)
            .map(|index| {
                let value = index as f64 + 3.0;
                value.cos() * 0.15 + value * 0.002
            })
            .collect::<Vec<_>>();
        (x, y)
    }

    fn assert_close(left: PearsonMomentsF64, right: PearsonMomentsF64) {
        assert_eq!(left.n, right.n);
        let scale_x = left.variance_x.abs().max(right.variance_x.abs()).max(1.0);
        let scale_y = left.variance_y.abs().max(right.variance_y.abs()).max(1.0);
        let scale_xy = left.covariance.abs().max(right.covariance.abs()).max(1.0);
        assert!(
            (left.variance_x - right.variance_x).abs() <= FP64_SIMD_REGROUPING_TOLERANCE * scale_x
        );
        assert!(
            (left.variance_y - right.variance_y).abs() <= FP64_SIMD_REGROUPING_TOLERANCE * scale_y
        );
        assert!(
            (left.covariance - right.covariance).abs() <= FP64_SIMD_REGROUPING_TOLERANCE * scale_xy
        );
        assert!((left.finish() - right.finish()).abs() <= FP64_SIMD_REGROUPING_TOLERANCE);
    }

    #[test]
    fn dispatched_binary64_matches_scalar_across_vector_tails() {
        for len in 1..=65 {
            let (x, y) = dataset(len);
            assert_close(
                pearson_moments_scalar_f64(&x, &y),
                pearson_moments_f64(&x, &y),
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn every_available_x86_binary64_rung_matches_scalar() {
        let (x, y) = dataset(4099);
        let scalar = pearson_moments_scalar_f64(&x, &y);
        // SAFETY: Each call is guarded by its exact runtime feature check and
        // receives equal, initialized input slices.
        unsafe {
            if std::is_x86_feature_detected!("sse4.2") {
                assert_close(scalar, pearson_moments_sse42(&x, &y));
            }
            if std::is_x86_feature_detected!("avx2") {
                assert_close(scalar, pearson_moments_avx2(&x, &y));
            }
            if std::is_x86_feature_detected!("avx512f") {
                assert_close(scalar, pearson_moments_avx512(&x, &y));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn every_available_x86_rung_filters_nonfinite_vectors_and_tails() {
        let (base_x, base_y) = dataset(67);
        let cases = [
            (true, 0, f64::NAN),
            (false, 17, f64::INFINITY),
            (true, 66, f64::NEG_INFINITY),
        ];
        // SAFETY: Each call is guarded by its exact runtime feature check and
        // all mutated inputs retain equal initialized slice lengths.
        unsafe {
            for (mutate_x, index, value) in cases {
                let mut x = base_x.clone();
                let mut y = base_y.clone();
                if mutate_x {
                    x[index] = value;
                } else {
                    y[index] = value;
                }
                let scalar = pearson_moments_scalar_f64(&x, &y);
                if std::is_x86_feature_detected!("sse4.2") {
                    assert_eq!(scalar, pearson_moments_sse42(&x, &y));
                }
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(scalar, pearson_moments_avx2(&x, &y));
                }
                if std::is_x86_feature_detected!("avx512f") {
                    assert_eq!(scalar, pearson_moments_avx512(&x, &y));
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn every_available_x86_rung_rejects_mismatched_shapes_before_loading() {
        let x = [1.0, 2.0];
        let y = [1.0];
        // SAFETY: Calls are guarded by their exact runtime feature check. The
        // invalid shape verifies validation occurs before any raw load.
        unsafe {
            if std::is_x86_feature_detected!("sse4.2") {
                assert_eq!(pearson_moments_sse42(&x, &y), PearsonMomentsF64::default());
            }
            if std::is_x86_feature_detected!("avx2") {
                assert_eq!(pearson_moments_avx2(&x, &y), PearsonMomentsF64::default());
            }
            if std::is_x86_feature_detected!("avx512f") {
                assert_eq!(pearson_moments_avx512(&x, &y), PearsonMomentsF64::default());
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_binary64_rung_matches_scalar() {
        let (mut x, y) = dataset(4099);
        // SAFETY: NEON is an AArch64 baseline feature and the inputs are equal,
        // initialized slices. The second call verifies non-finite fallback.
        unsafe {
            assert_close(
                pearson_moments_scalar_f64(&x, &y),
                pearson_moments_neon(&x, &y),
            );
            x[4098] = f64::NAN;
            assert_eq!(
                pearson_moments_scalar_f64(&x, &y),
                pearson_moments_neon(&x, &y)
            );
            assert_eq!(
                pearson_moments_neon(&[1.0, 2.0], &[1.0]),
                PearsonMomentsF64::default()
            );
        }
    }

    #[test]
    fn nonfinite_filter_zero_variance_and_overflow_match_scalar_contract() {
        let x = [1.0, 2.0, f64::NAN, 4.0, f64::INFINITY, 6.0];
        let y = [1.0, 2.0, 3.0, 4.0, 5.0, f64::NEG_INFINITY];
        assert_eq!(
            pearson_moments_f64(&x, &y),
            pearson_moments_scalar_f64(&x, &y)
        );
        assert_eq!(pearson_corr_f64(&[2.0; 64], &[1.0; 64]), 0.0);
        assert_eq!(pearson_corr_f64(&[0.1; 259], &[0.3; 259]), 0.0);
        assert_eq!(pearson_corr_f64(&[], &[]), 0.0);
        assert_eq!(pearson_corr_f64(&[1.0], &[]), 0.0);

        let overflow_x = [1.0e200, -1.0e200, 1.0e200, -1.0e200];
        let overflow_y = [1.0, -1.0, -1.0, 1.0];
        assert!(pearson_corr_f64(&overflow_x, &overflow_y).is_nan());
        assert!(finalize_r2_f64(pearson_corr_f64(&overflow_x, &overflow_y)).is_nan());
    }

    #[test]
    fn constant_axis_does_not_mask_symmetric_binary64_overflow() {
        let varying = (0..512)
            .map(|index| if index % 2 == 0 { 1.0e200 } else { -1.0e200 })
            .collect::<Vec<_>>();
        let constant = vec![2.0f64; varying.len()];
        assert!(pearson_corr_f64(&constant, &varying).is_nan());
        assert!(pearson_corr_f64(&varying, &constant).is_nan());

        let finite = (0..varying.len())
            .map(|index| index as f64)
            .collect::<Vec<_>>();
        assert_eq!(pearson_corr_f64(&constant, &finite), 0.0);
        assert_eq!(pearson_corr_f64(&finite, &constant), 0.0);
    }

    #[test]
    fn binary64_dynamic_range_survives_values_that_collapse_in_binary32() {
        let x = (0..4099)
            .map(|index| 1.0f64 + (index % 97) as f64 * 5.0e-10)
            .collect::<Vec<_>>();
        let y = (0..4099)
            .map(|index| {
                let centered = (index % 97) as f64 - 48.0;
                centered * 0.25 + ((index * 13 % 17) as f64 - 8.0) * 0.01
            })
            .collect::<Vec<_>>();
        assert!(x
            .iter()
            .map(|&value| value as f32)
            .all(|value| value == 1.0));

        let scalar = pearson_moments_scalar_f64(&x, &y).finish();
        let dispatched = pearson_corr_f64(&x, &y);
        assert!(scalar.abs() > 0.9);
        assert!((scalar - dispatched).abs() <= FP64_SIMD_REGROUPING_TOLERANCE);
        assert!((finalize_r2_f64(dispatched) - dispatched * dispatched).abs() <= f64::EPSILON);
    }

    #[test]
    #[ignore = "supplemental single-core leaf diagnostic; run with --release --ignored --nocapture"]
    fn binary64_pearson_release_leaf_diagnostic() {
        fn scalar(x: &[f64], y: &[f64]) -> f64 {
            pearson_moments_scalar_f64(x, y).finish()
        }

        fn measure(kernel: fn(&[f64], &[f64]) -> f64, x: &[f64], y: &[f64], reps: u32) -> u128 {
            let started = Instant::now();
            for _ in 0..reps {
                black_box(kernel(black_box(x), black_box(y)));
            }
            started.elapsed().as_nanos() / u128::from(reps)
        }

        let (x, y) = dataset(1 << 20);
        for _ in 0..10 {
            black_box(scalar(black_box(&x), black_box(&y)));
            black_box(pearson_corr_f64(black_box(&x), black_box(&y)));
        }
        let blocks = 6;
        let repetitions_per_block = 10;
        let mut scalar_samples = Vec::with_capacity(blocks);
        let mut simd_samples = Vec::with_capacity(blocks);
        for block in 0..blocks {
            if block & 1 == 0 {
                scalar_samples.push(measure(scalar, &x, &y, repetitions_per_block));
                simd_samples.push(measure(pearson_corr_f64, &x, &y, repetitions_per_block));
            } else {
                simd_samples.push(measure(pearson_corr_f64, &x, &y, repetitions_per_block));
                scalar_samples.push(measure(scalar, &x, &y, repetitions_per_block));
            }
        }
        scalar_samples.sort_unstable();
        simd_samples.sort_unstable();
        let scalar_ns = scalar_samples[blocks / 2];
        let simd_ns = simd_samples[blocks / 2];
        eprintln!(
            "supplemental_fp64_leaf rows={} blocks={} reps_per_block={} scalar_median_ns={} simd_median_ns={} speedup={:.3} scalar_samples_ns={:?} simd_samples_ns={:?}",
            x.len(),
            blocks,
            repetitions_per_block,
            scalar_ns,
            simd_ns,
            scalar_ns as f64 / simd_ns as f64,
            scalar_samples,
            simd_samples,
        );
    }
}
