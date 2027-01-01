namespace packet99 {
namespace pk = gafime_cuda_v1::precision_kernel;
using XStats = pk::UnaryFeatureStatsDevice<double>;
using YStats = pk::TargetStatsDevice<double>;
using U = uint32_t;
// A validated all-unary plan is one contiguous descriptor array. The
// launcher passes only the current packet, so blockIdx.y is always zero.
constexpr U threads = 256, offset = 0;
static_assert(pk::kThreads == threads && sizeof(double) == 8 && sizeof(float) == 4);

@PEARSON98_BODY@

cudaError_t launch(GafimePrecisionProfile profile, const void* x, const void* bank,
                   const void* xs, const void* ys, const U* ids,
                   uint64_t rows, U active, U columns, double* scores) {
    if (!active || active > width || !gafime_gpu_abi::cuda_grid_x_fits(columns) ||
        columns > UINT32_MAX / width) return cudaErrorInvalidConfiguration;
    const auto submit = [&]<class S>() {
        batched<S, width><<<columns, threads>>>(
            static_cast<const S*>(x), static_cast<const S*>(bank),
            static_cast<const XStats*>(xs), static_cast<const YStats*>(ys),
            ids, rows, active, columns, scores);
        return cudaGetLastError();
    };
    if (profile == GAFIME_PRECISION_MIXED) return submit.template operator()<float>();
    if (profile == GAFIME_PRECISION_FP64) return submit.template operator()<double>();
    return cudaErrorInvalidValue;
}
}  // namespace packet99
