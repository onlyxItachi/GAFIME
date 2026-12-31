// Spliced into the pinned rank72.rs in place of its fixtures and plans.
pub(crate) fn visit(combo: &[u32], skipped: bool) {
    let &[col] = combo else { panic!("not unary") };
    CALLS[5 + usize::from(skipped)].fetch_or(1 << col, SeqCst);
    if !skipped {
        CALLS[7].fetch_add(1, SeqCst);
    }
}

pub(crate) fn filter_rows(rows: usize) {
    CALLS[8].fetch_add(rows, SeqCst);
}

fn fixture(profile: PrecisionProfile, case: &str) -> CpuPrecisionMatrix {
    let varying = match case {
        "variable" | "adaptive" => 8,
        "mixed" | "warm" | "crossed" => 4,
        _ => 0,
    };
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..ROWS {
        let z = ((i * 17) % 67) as f64 - 33.0;
        let zero = if i % 2 == 0 { -0.0 } else { 0.0 };
        let mut row = [3.0, -3.0, 1.0, -1.0, 0.1, -0.1, zero, -zero];
        for (col, v) in row.iter_mut().enumerate() {
            if col < varying {
                *v = if col % 2 == 0 { z } else { -z };
            }
            if case == "empty" || (matches!(case, "filtered" | "crossed" | "joint-mask")
                                    && i == 47 + col / 2) {
                *v = if col % 2 == 0 { f64::NAN } else { f64::INFINITY };
            }
        }
        x.extend(row);
        y.push(if matches!(case, "bad-y" | "crossed") && i == 47 { f64::NAN } else { z });
    }
    let m = CpuPrecisionMatrix::from_row_major_f64(profile, ROWS as u64, 8, x, y).unwrap();
    assert!(m.can_reuse_projection());
    if case == "warm" {
        let metrics = &[MetricKernel::Spearman, MetricKernel::MutualInfo];
        score_precision_continuous_combo(&m, &[0], metrics, 8, false).unwrap();
        assert!(m.adaptive_target().get().is_some());
    }
    m
}

fn plan(case: &str, ranked: bool) -> CompiledPlan {
    let mut metrics = vec![GAFIME_METRIC_SPEARMAN];
    match case {
        "joint" | "joint-mask" | "adaptive" | "fixed" => metrics.push(GAFIME_METRIC_MUTUAL_INFO),
        "raw" | "empty" => metrics.extend([GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2]),
        _ => (),
    }
    let chunk = GafimeArityChunk {
        family: GAFIME_FAMILY_CONTINUOUS, arity: 1, combo_count: 8, descriptor_count: 8,
        ..Default::default()
    };
    let mut shape = default_shape_hint(GAFIME_BACKEND_CPU, 1);
    shape.vendor_hint = 8;
    let rank = GafimeRankSpec {
        top_k: if ranked { 5 } else { 0 }, primary_metric: metrics[0], descending: 1,
        ..Default::default()
    };
    let p = CompiledPlan::from_parts(
        GAFIME_BACKEND_CPU, ROWS as u64, 8, 1, (0..8).collect(), metrics,
        vec![chunk], vec![shape], rank, Default::default(),
    ).with_flags(if case == "fixed" { GAFIME_LAUNCH_FLAG_MI_APPROX } else { 0 });
    p.validate().unwrap();
    p
}
