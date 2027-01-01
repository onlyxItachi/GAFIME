// Shared only by the two translation units of this private export.
#if defined(__FAST_MATH__) || defined(GAFIME_CUDA_LOCAL_RECIPE_APPLY) || \
    defined(GAFIME_CUDA_LOCAL_MI_COUNT_RATIO) || defined(GAFIME_LOCAL_SIGNED_REPLAY)
#error "Packet99 requires ordinary CUDA arithmetic and no other experiments"
#endif

namespace packet99 {
inline constexpr uint32_t width = @WIDTH@;
static_assert(width == 1 || width == 2 || width == 4);

cudaError_t launch(GafimePrecisionProfile profile, const void* x, const void* bank,
                   const void* xs, const void* ys, const uint32_t* ids,
                   uint64_t rows, uint32_t active, uint32_t columns, double* scores);
}  // namespace packet99
