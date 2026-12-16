// Included after the unmodified production shader by check_metal_spearman.py.
// This pilot changes feature rank construction only. The host certifies
// finiteness of both complete inputs before enabling the native rank cache.
constant uint kTrialMaxRows = 4096;

static inline bool trial_can_sort(
    constant MetalLaunchInfo& info, uint arity, uint cache, uint lanes
) {
    return cache != 0 && arity == 1 && info.precision_profile == GAFIME_PRECISION_FP32 &&
           info.rows >= 512 && info.rows <= kTrialMaxRows && lanes == kMetalReduceWidth;
}

static inline void trial_sort(
    threadgroup float* keys, device const float* column, uint n, uint lane
) {
    uint width = 512;
    while (width < n) width <<= 1;
    for (uint i = lane; i < width; i += kMetalReduceWidth) {
        keys[i] = i < n ? column[i] : as_type<float>(0x7f800000u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span = 2; span <= width; span <<= 1) {
        for (uint step = span >> 1; step; step >>= 1) {
            // Insert a zero bit at step. Each key belongs to exactly one
            // pair per pass, even when each lane handles multiple pairs.
            for (uint p = lane; p < width / 2; p += kMetalReduceWidth) {
                const uint i = p + (p & ~(step - 1u));
                const float a = keys[i], b = keys[i + step];
                if ((i & span) != 0 ? a < b : a > b) {
                    keys[i] = b;
                    keys[i + step] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static inline uint trial_bound(
    threadgroup const float* keys, float value, uint lo, uint hi, bool upper
) {
    while (lo < hi) {
        const uint mid = (lo + hi) / 2;
        if (upper ? keys[mid] <= value : keys[mid] < value) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline void trial_counts(
    threadgroup const float* keys, float value, uint n, thread uint& less, thread uint& equal
) {
    // Every finite value is present. Numeric comparison ties both signs
    // of zero. Search only the real rows, never the positive-infinity tail.
    less = trial_bound(keys, value, 0, n, false);
    uint hi = less + 1;
    if (hi < n && keys[hi] == value) {
        hi = trial_bound(keys, value, hi + 1, n, true);
    }
    equal = hi - less;
}
