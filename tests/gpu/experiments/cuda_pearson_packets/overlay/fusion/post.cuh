namespace packet101 {
namespace pk = gafime_cuda_v1::precision_kernel;
static_assert(threads == pk::kThreads && threads == packet99::threads);

// One CTA owns all active draws and report positions in this packet.
// A separate, earlier score launch publishes the entire K-by-W bank.
__global__ void maximum_and_counts(const double* scores, uint32_t columns, uint32_t active,
                                   const double* observed, uint32_t reports, uint32_t* counts) {
    constexpr uint32_t K = packet99::width;
    __shared__ double partial[K][threads];
    const uint32_t t = threadIdx.x;
    #pragma unroll
    for (uint32_t k = 0; k < K; ++k) {
        double local_max = -INFINITY;
        if (k < active && t < columns) {
            const double value = pk::metric_extremeness(GAFIME_METRIC_PEARSON, scores[k * columns + t]);
            if (value > local_max) local_max = value;
        }
        partial[k][t] = local_max;
    }
    __syncthreads();
    for (uint32_t stride = threads / 2; stride > 0; stride >>= 1) {
        if (t < stride) {
            #pragma unroll
            for (uint32_t k = 0; k < K; ++k) {
                if (partial[k][t + stride] > partial[k][t]) {
                    partial[k][t] = partial[k][t + stride];
                }
            }
        }
        __syncthreads();
    }

    // Report positions, not descriptor IDs, determine ownership. Even an
    // inactive -Inf would satisfy a nonfinite observation's -Inf threshold.
    if (t < reports) {
        const double threshold = pk::metric_extremeness(GAFIME_METRIC_PEARSON, observed[t]);
        uint32_t hits = 0;
        #pragma unroll
        for (uint32_t k = 0; k < K; ++k) {
            if (k < active && partial[k][0] >= threshold) ++hits;
        }
        if (hits) counts[t] += hits;
    }
}

cudaError_t launch(const double* scores, uint32_t columns, uint32_t active,
                   const double* observed, uint32_t reports, uint32_t* counts) {
    if (!columns || columns > threads || !active || active > packet99::width ||
        !reports || reports > columns) return cudaErrorInvalidConfiguration;
    maximum_and_counts<<<1, threads>>>(scores, columns, active, observed, reports, counts);
    return cudaGetLastError();
}
}  // namespace packet101
