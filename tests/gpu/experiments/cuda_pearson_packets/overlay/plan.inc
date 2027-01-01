// Call only after protocol and matrix validation. This same read-only
// decision runs on a cold forecast and on the actual selected row count.
struct Packet99Plan {
    uint64_t targets = 0;
    uint64_t scores = 0;
    uint64_t bytes = 0;
};

Packet99Plan packet99_plan(const PrecisionCudaMatrix* m,
                           const GafimeLaunchProtocol* p, uint64_t reports) {
    const auto& schedule = p->permutations;
    if (!reports || !schedule.permutation_count || schedule.target_offsets.len ||
        schedule.mode || schedule.flags || schedule.reserved32 ||
        !gafime_gpu_abi::all_zero(schedule.reserved) ||
        (p->flags & GAFIME_LAUNCH_FLAG_GRAPH) || m->legacy_abi10 ||
        (m->profile != GAFIME_PRECISION_MIXED && m->profile != GAFIME_PRECISION_FP64) ||
        m->launch_policy.threads_per_block != 256 || !m->kernels->continuous_unary ||
        !m->features_are_finite || !m->target_is_finite ||
        m->feature_abs_exponents.size() != m->cols ||
        p->metric_ids.len != 1 || p->metric_ids.ptr[0] != GAFIME_METRIC_PEARSON ||
        p->family_count != 1) return {};
    for (uint32_t i = 0; i < p->chunk_count; ++i) {
        const auto& c = p->chunks[i];
        if (c.family != GAFIME_FAMILY_CONTINUOUS || c.arity != 1) return {};
    }
    // The native validator proves contiguous descriptor offsets from zero
    // and in-range columns. Score all descriptors even for a short report.
    const uint64_t w = p->combo_indices.len;
    constexpr uint64_t limit = 16ull * 1024 * 1024;
    const auto s = m->kernels->storage_bytes;
    Packet99Plan plan;
    uint64_t bank_bytes = 0, score_bytes = 0;
    if (!gafime_gpu_abi::cuda_grid_x_fits(w) || reports > w ||
        !checked_mul(packet99::width, m->rows, &plan.targets) ||
        !checked_mul(packet99::width, w, &plan.scores) || plan.scores > UINT32_MAX ||
        !checked_mul(plan.targets, s, &bank_bytes) ||
        !checked_mul(plan.scores, sizeof(double), &score_bytes) ||
        !checked_add(bank_bytes, score_bytes, &plan.bytes) || plan.bytes > limit) return {};
    // Cached modes can be absent or describe a previous partition before
    // prepare_precision_buffers. Derive the native unary mode from the plan.
    for (uint64_t i = 0; i < w; ++i) {
        const auto col = p->combo_indices.ptr[i];
        if (gafime_gpu_abi::covariance_requires_scaled_path(
                m->rows, m->feature_abs_exponents[col], m->target_abs_exponent)) return {};
    }
    return plan;
}

bool packet99_trace() {
    const char* value = std::getenv("GAFIME_PACKET99_TRACE");
    return value && std::strcmp(value, "1") == 0;
}
