#[test]
fn binary64_simd_source_uses_only_f64_vector_arithmetic() {
    let source = include_str!("../src/simd/covariance_f64.rs");
    let implementation = source
        .split_once("#[cfg(test)]")
        .map_or(source, |(implementation, _)| implementation);

    for required in [
        "_mm512_loadu_pd",
        "_mm512_mul_pd",
        "_mm256_loadu_pd",
        "_mm256_mul_pd",
        "_mm_loadu_pd",
        "_mm_mul_pd",
        "vld1q_f64",
        "vmulq_f64",
    ] {
        assert!(
            implementation.contains(required),
            "binary64 SIMD ladder must retain {required}"
        );
    }

    for forbidden in [
        "_ps(",
        "cvtps",
        " as f32",
        "Vec<f32>",
        "&[f32]",
        "_fmadd",
        "vfmaq_f64",
        "vmlaq_f64",
        ".mul_add(",
    ] {
        assert!(
            !implementation.contains(forbidden),
            "binary64 SIMD source must not contain narrower operation {forbidden}"
        );
    }

    assert!(implementation.contains("covariance_common::"));
    assert!(implementation.contains("isa::finite_dispatch_isa"));
    assert!(
        !implementation.contains("struct EqualVectorParts"),
        "fp64 SIMD must reuse the shared non-floating vector partition scaffold"
    );
}

#[test]
fn public_fp64_pearson_is_only_a_binary64_simd_adapter() {
    let source = include_str!("../src/kernels/precision.rs");
    let (_, body) = source
        .split_once("pub fn pearson_f64")
        .expect("public fp64 Pearson function");
    let (body, _) = body
        .split_once("pub fn spearman_f32")
        .expect("public fp64 Pearson function end");

    assert!(body.contains("crate::simd::pearson_corr_f64(x, y)"));
    for forbidden in [" as f32", "Vec<f32>", "pearson_corr_f32", "pearson_sums("] {
        assert!(
            !body.contains(forbidden),
            "public fp64 Pearson adapter must not contain {forbidden}"
        );
    }
}

// Keep each check local to the implementation it guards. An unrelated
// occurrence elsewhere in the file must not satisfy a routing assertion.
fn precision_item(begin: &str) -> &'static str {
    let source = include_str!("../src/kernels/precision.rs");
    source
        .split_once(begin)
        .unwrap_or_else(|| panic!("missing {begin}"))
        .1
        .split_once("\n}")
        .expect("top-level item end")
        .0
}

#[test]
fn fp64_r2_reuses_the_binary64_pearson_result() {
    let lane = precision_item("fn score_f64(");
    let shared = precision_item("fn score_metrics<R: Reduction>(");
    let reduction = precision_item("impl Reduction for f64 {");
    assert!(lane.contains("score_metrics("));
    assert!(lane.contains("|| pearson_f64(signal, target)"));
    assert!(
        shared.contains("MetricKernel::Pearson => *cached_pearson.get_or_insert_with(&pearson)")
    );
    assert!(
        shared.contains("MetricKernel::R2 => R::r2(*cached_pearson.get_or_insert_with(&pearson))")
    );
    assert!(reduction.contains("crate::simd::finalize_r2_f64(correlation)"));
    for body in [lane, shared, reduction] {
        for forbidden in ["pearson_f32", "pearson_mixed", "finalize_r2_f32", " as f32"] {
            assert!(
                !body.contains(forbidden),
                "fp64 R2 must not contain {forbidden}"
            );
        }
    }
}

#[test]
fn binary64_finalization_and_tolerance_have_one_shared_contract() {
    let common = include_str!("../src/simd/covariance_common.rs");
    let precision = include_str!("../src/kernels/precision.rs");

    assert!(common.contains("pub(crate) const FP64_SIMD_REGROUPING_TOLERANCE: f64 = 2.0e-12"));
    assert!(common.contains("pub(crate) fn finalize_correlation_f64"));
    assert!(common.contains("pub(crate) fn finalize_r2_f64"));
    assert!(precision.contains("crate::simd::finalize_correlation_f64"));
    assert!(precision.contains("crate::simd::finalize_r2_f64"));
}

#[test]
fn mixed_and_fp64_spearman_finalize_through_binary64_pearson() {
    for entry in ["pub fn spearman_mixed(", "pub fn spearman_f64("] {
        let body = precision_item(entry);
        assert!(body.contains("-> f64 {"));
        assert!(body.contains("standalone_spearman(x, y,"));
    }
    for lane in ["fn score_mixed(", "fn score_f64("] {
        let body = precision_item(lane);
        assert!(body.contains("out: &mut Vec<f64>"));
        assert!(body.contains("standalone_spearman("));
        assert!(body.contains("adaptive_scores("));
    }
    let standalone = precision_item("fn standalone_spearman<");
    let shared = precision_item("fn adaptive_scores<");
    let reduction = precision_item("impl Reduction for f64 {");
    assert!(standalone.contains("R::rank_correlation(&x_ranks, &y_ranks)"));
    assert!(standalone.contains("draw.signal_axis::<_, R>(key, x)"));
    assert!(standalone.contains("return x_ranks.correlation(y_ranks)"));
    let axis = precision_item("fn axis_parts<");
    assert!(axis.contains("Cow::Borrowed(axis.ranks.as_slice())"));
    assert!(axis.contains("ordered_axis::<_, R>(values, bins, with_spearman)"));
    assert!(axis.contains("Cow::Owned(axis.ranks)"));
    assert!(shared.contains("draw.signal_axis::<_, R>(key, x)"));
    assert!(shared.contains("cached_x.unwrap_or_else(||"));
    assert!(shared.contains("axis_parts(x, bins, with_spearman, None)"));
    assert!(shared.contains("ColumnRanks::Native(ranks)"));
    assert!(shared.contains("axis_parts(y, bins, with_spearman, cached)"));
    assert!(shared.contains("scores.spearman = Some(x_ranks.correlation(&y_ranks))"));
    let draw = include_str!("../src/kernels/precision/draw.rs")
        .split_once("fn signal_axis<")
        .expect("shared column ranks")
        .1
        .split_once("\n    }")
        .expect("end of column order adapter")
        .0;
    assert!(draw.contains("Cow::Borrowed(&axis.ranks)"));
    assert!(draw.contains("ColumnOrder::Twice(axis)"));
    assert!(draw.contains("ColumnRanks::Twice(&axis.ranks)"));
    let column = precision_item("impl<R: Reduction> ColumnRanks<'_, R> {");
    assert!(column.contains("Self::Native(x) => R::rank_correlation(x, target)"));
    assert!(column.contains("R::compact_correlation(codes, target).unwrap_or_else(||"));
    assert!(column.contains("R::from_twice_rank(u64::from(r))"));
    assert!(column.contains("R::rank_correlation(&x, target)"));
    let conversion = precision_item("impl RankValue for f64 {");
    assert!(conversion.contains("position as f64 * 0.5"));
    let midrank = precision_item("impl Midrank for f64 {");
    assert!(midrank.contains("crate::simd::midrank_corr_f64(x, y)"));
    assert!(include_str!("../src/kernels/precision.rs").contains("trait Reduction: Midrank {"));
    let order = include_str!("../src/significance/bootstrap_order.rs");
    let slots = order
        .split_once("impl RankSlot for f64 {")
        .expect("binary64 scratch slots")
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(slots.contains("Self::from_bits(") && slots.contains("self.to_bits()"));
    let axis_scratch = order
        .split_once("impl<R: RankSlot> Axis<R> {")
        .expect("rank scratch")
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(axis_scratch.contains("self.ranks.push(R::store_group(group))"));
    assert!(axis_scratch.contains("let group = slot.load_group()"));
    assert!(axis_scratch.contains("*slot = R::from_twice_rank(u64::from(self.counts[group]))"));
    let bootstrap = order
        .split_once("fn score(&mut self, y: &Labels, seed: u64)")
        .expect("multiplicity-based bootstrap scorer")
        .1
        .split_once("\n    }")
        .expect("end of bootstrap scorer")
        .0;
    assert!(bootstrap.contains("R::rank_correlation(&left.ranks, &right.ranks)"));
    assert!(reduction.contains("crate::simd::compact_midrank_corr_f64(x, y)"));
    let simd = include_str!("../src/simd/covariance_f64.rs");
    let item = |name| {
        simd.split_once(name)
            .expect("binary64 rank adapter or guard")
            .1
            .split_once("\n}")
            .expect("top-level item end")
            .0
    };
    let guard = item("fn exact_midrank_mean(");
    assert!(guard.contains("(1..=EXACT_MIDRANK_ROWS).contains(&n)"));
    assert!(guard.contains("Some((n - 1) as f64 * 0.5)"));
    let ranks = item("fn midrank_corr_f64(");
    assert!(ranks.contains("let Some(mean) = exact_midrank_mean(x.len()) else"));
    assert!(ranks.contains("return pearson_corr_f64(x, y);"));
    assert!(ranks.contains("match finite_dispatch_isa()"));
    for rung in ["avx512", "avx2", "sse42", "neon"] {
        assert!(ranks.contains(&format!("centered_moments_{rung}(parts, mean, mean)")));
    }
    assert!(ranks.contains("centered_moments_scalar_f64(x, y, x.len(), mean, mean)"));
    assert!(ranks.contains("moments.unwrap_or_default().finish()"));
    let compact = item("fn compact_midrank_corr_f64(");
    let compact_center = item("fn compact_center(");
    assert!(compact_center.contains("1..=MAX_COMPACT_ROWS"));
    assert!(compact_center.contains("(n - 1) as i32"));
    assert!(compact.contains("compact_center(x.len())?"));
    assert!(compact.contains("exact_midrank_mean(x.len())?"));
    assert!(compact.contains("match finite_dispatch_isa()"));
    assert!(compact.contains("Some(moments.finish())"));
    let fold = item("fn compact_moments<");
    assert!(fold.contains("f64::from(center) * 0.5"));
    assert!(fold.contains("DOUBLE == 2 * LANES"));
    assert!(fold.contains("if xt.len() >= LANES"));
    assert!(fold.contains("a[j] + a[j + LANES]"));
    assert!(fold.contains("variance_x: xx * 0.25"));
    assert!(fold.contains("covariance: xy * 0.5"));
    for body in [
        standalone,
        axis,
        shared,
        draw,
        column,
        conversion,
        midrank,
        slots,
        axis_scratch,
        bootstrap,
        reduction,
        guard,
        ranks,
        compact_center,
        compact,
        fold,
    ] {
        for forbidden in ["pearson_f32", "pearson_mixed", " as f32", "Vec<f32>"] {
            assert!(
                !body.contains(forbidden),
                "binary64 ranks must not use {forbidden}"
            );
        }
    }
}
