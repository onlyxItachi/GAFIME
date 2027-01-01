namespace packet101 {
inline constexpr uint32_t threads = 256;

cudaError_t launch(const double* scores, uint32_t columns, uint32_t active,
                   const double* observed, uint32_t reports, uint32_t* counts);
}  // namespace packet101
