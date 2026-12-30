#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

#if defined(__unix__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "../../../src/common/gpu_abi_impl.hpp"

namespace {

struct FutureConstBufferView {
    GafimeConstBufferView known;
    uint64_t future_field;
};

struct FutureMutableBufferView {
    GafimeMutableBufferView known;
    uint64_t future_field;
};

GafimeConstBufferView const_view(const void* data, uint64_t count) {
    GafimeConstBufferView view{};
    view.abi_version = GAFIME_PRECISION_ABI_VERSION;
    view.struct_size = sizeof(view);
    view.dtype = GAFIME_DTYPE_F32;
    view.flags = GAFIME_BUFFER_FLAG_HOST | GAFIME_BUFFER_FLAG_CONTIGUOUS;
    view.data = data;
    view.element_count = count;
    view.byte_length = count * sizeof(float);
    view.byte_stride = sizeof(float);
    return view;
}

GafimeMutableBufferView mutable_view(void* data, uint64_t count) {
    GafimeMutableBufferView view{};
    view.abi_version = GAFIME_PRECISION_ABI_VERSION;
    view.struct_size = sizeof(view);
    view.dtype = GAFIME_DTYPE_F32;
    view.flags = GAFIME_BUFFER_FLAG_HOST | GAFIME_BUFFER_FLAG_CONTIGUOUS;
    view.data = data;
    view.element_capacity = count;
    view.byte_length = count * sizeof(float);
    view.byte_stride = sizeof(float);
    return view;
}

int expect(int actual, int expected, const char* label) {
    if (actual == expected) return 0;
    std::fprintf(stderr, "%s: expected %d, got %d\n", label, expected, actual);
    return 1;
}

int expect_permutation_pvalues() {
    struct Case {
        uint32_t hits;
        uint32_t draws;
        uint32_t expected;
    };
    // Exercise the host finalizer directly, including counts too large for
    // a practical device run. FP32 rounds each corrected operand separately.
    constexpr Case cases[] = {
        {1, 5, 0x3eaaaaab},
        {0, 16'777'216, 0x33800000},
        {0, 16'777'217, 0x337ffffe},
        {8'388'607, 16'777'217, 0x3efffffe},
        {16'777'215, 16'777'217, 0x3f7ffffe},
        {16'777'217, 16'777'218, 0x3f7ffffe},
        {16'777'217, 33'554'432, 0x3f000001},
        {1'677'721, 33'554'437, 0x3d4ccccd},
        {53'687'093, 1'073'741'824, 0x3d4cccce},
        {0, UINT32_MAX, 0x2f800000},
        {UINT32_MAX, UINT32_MAX, 0x3f800000},
    };
    int failed = 0;
    for (const auto& sample : cases) {
        const auto value = gafime_gpu_abi::permutation_pvalue<float>(sample.hits, sample.draws);
        const auto bits = std::bit_cast<uint32_t>(value);
        if (bits != sample.expected) {
            std::fprintf(stderr,
                "FP32 permutation p-value (%u hits, %u draws): expected %08x, got %08x\n",
                static_cast<unsigned>(sample.hits), static_cast<unsigned>(sample.draws),
                static_cast<unsigned>(sample.expected), static_cast<unsigned>(bits));
            failed = 1;
        }
    }
    failed |= expect(
        gafime_gpu_abi::permutation_pvalue<double>(UINT32_MAX - 1, UINT32_MAX) == 1.0 - 0x1p-32,
        1,
        "mixed/FP64 permutation p-value");
    return failed;
}

// Independent index-and-gather oracle. Evaluate SplitMix at the draw
// position directly, without using the production mutable stream.
template <typename Storage, typename Bits>
int expect_permutation_targets(const std::array<Bits, 10>& special) {
    static_assert(sizeof(Storage) == sizeof(Bits));
    constexpr size_t capacity = 257;
    std::array<Bits, capacity> words{};
    std::copy(special.begin(), special.end(), words.begin());
    for (size_t i = special.size(); i < capacity; ++i) words[i] = static_cast<Bits>(i);
    std::array<Storage, capacity> input;
    std::memcpy(input.data(), words.data(), capacity * sizeof(Storage));

    // ABI 1.0 seed 201, draw 24 enters the shuffle after an extra SplitMix
    // step. Check that step and use the resulting state alongside ABI 1.1.
    uint64_t legacy = 0x162ee4562a42ba08ull;
    const uint64_t mixed = gafime_gpu_abi::permutation_splitmix64_next(&legacy);
    const std::array<uint64_t, 5> states = {
        mixed,
        gafime_gpu_abi::precision_permutation_seed(0, 0),
        gafime_gpu_abi::precision_permutation_seed(201, 0),
        gafime_gpu_abi::precision_permutation_seed(201, 1),
        gafime_gpu_abi::precision_permutation_seed(UINT64_MAX, UINT32_MAX - 1),
    };
    constexpr std::array<uint64_t, 5> reference = {
        0x8ae24ac966b13310ull, 0xa5a5a5a59e3779b9ull, 0xa5a5a5a59e377970ull,
        0x7410ef974fa59473ull, 0x747202c73d12a3bcull,
    };
    if (expect(states == reference, 1, "permutation seed states")) return 1;

    for (size_t rows : std::array<size_t, 7>{0, 1, 2, 10, 64, 65, capacity}) {
        // Reuse the output between draws, with canaries around the active rows.
        std::array<Storage, capacity + 2> output;
        std::array<Bits, capacity + 2> expected;
        std::memset(output.data(), 0xcd, output.size() * sizeof(Storage));
        std::memset(expected.data(), 0xcd, expected.size() * sizeof(Bits));
        for (uint64_t state : states) {
            std::array<size_t, capacity> order{};
            for (size_t row = 0; row < rows; ++row) order[row] = row;
            for (size_t i = rows; i > 1; --i) {
                uint64_t x = state + (rows - i + 1) * 0x9e3779b97f4a7c15ull;
                x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
                x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
                std::swap(order[i - 1], order[(x ^ (x >> 31)) % i]);
            }
            for (size_t i = 0; i < rows; ++i) expected[i + 1] = words[order[i]];
            gafime_gpu_abi::shuffle_permutation_target(
                output.data() + 1, input.data(), rows, state);
            if (std::memcmp(input.data(), words.data(), capacity * sizeof(Storage)) != 0 ||
                std::memcmp(output.data(), expected.data(), output.size() * sizeof(Storage)) != 0) {
                std::fprintf(stderr, "permutation target mismatch: %zu-byte storage, %zu rows\n",
                    sizeof(Storage), rows);
                return 1;
            }
        }
    }
    return 0;
}

int expect_host_write_span_contract() {
    std::array<uint32_t, 8> storage{};
    gafime_gpu_abi::HostWriteSpan output{};
    gafime_gpu_abi::HostWriteSpan overlapping_input{};
    gafime_gpu_abi::HostWriteSpan disjoint_input{};
    gafime_gpu_abi::HostWriteSpan empty{};
    int failed = 0;
    failed |= expect(
        gafime_gpu_abi::host_span(
            storage.data() + 2, 3, sizeof(uint32_t), &output),
        1,
        "host output span");
    failed |= expect(
        gafime_gpu_abi::host_span(
            storage.data() + 3, 2, sizeof(uint32_t), &overlapping_input),
        1,
        "host overlapping input span");
    failed |= expect(
        gafime_gpu_abi::host_span(
            storage.data() + 6, 2, sizeof(uint32_t), &disjoint_input),
        1,
        "host disjoint input span");
    failed |= expect(
        gafime_gpu_abi::host_span(nullptr, 0, sizeof(uint32_t), &empty),
        1,
        "empty host span");
    failed |= expect(
        gafime_gpu_abi::host_span(nullptr, 1, sizeof(uint32_t), &empty),
        0,
        "nonempty host span requires storage");
    failed |= expect(
        gafime_gpu_abi::host_spans_overlap(output, overlapping_input),
        1,
        "overlapping host spans");
    failed |= expect(
        gafime_gpu_abi::host_spans_overlap(output, disjoint_input),
        0,
        "disjoint host spans");
    failed |= expect(
        gafime_gpu_abi::host_spans_overlap(output, empty),
        0,
        "empty host span does not overlap");
    return failed;
}

int expect_short_buffer_headers_fail_before_payload_reads() {
#if defined(__unix__)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) return 1;
    const size_t page = static_cast<size_t>(page_size);
    void* pages = mmap(nullptr, page * 2, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pages == MAP_FAILED) return 1;
    auto* inaccessible = static_cast<unsigned char*>(pages) + page;
    if (mprotect(inaccessible, page, PROT_NONE) != 0) {
        munmap(pages, page * 2);
        return 1;
    }

    // Only the version/size header is live. A later field read faults on the
    // adjacent protected page instead of being hidden by adjacent allocation.
    const uint32_t header[] = {GAFIME_PRECISION_ABI_VERSION, 8};
    static_assert(sizeof(header) == 8, "ABI header must be eight bytes");
    auto* bytes = inaccessible - sizeof(header);
    std::memcpy(bytes, header, sizeof(header));
    int failed = 0;
    failed |= expect(
        gafime_gpu_abi::validate_const_buffer(
            reinterpret_cast<const GafimeConstBufferView*>(bytes), GAFIME_DTYPE_F32, 1),
        GAFIME_STATUS_ABI_MISMATCH,
        "short standalone const view");
    failed |= expect(
        gafime_gpu_abi::validate_mutable_buffer(
            reinterpret_cast<const GafimeMutableBufferView*>(bytes), GAFIME_DTYPE_F32, 1),
        GAFIME_STATUS_ABI_MISMATCH,
        "short standalone mutable view");
    munmap(pages, page * 2);
    return failed;
#else
    return 0;
#endif
}

}  // namespace

int main() {
    float value = 1.0f;
    int failed = 0;
    failed |= expect_permutation_pvalues();
    // Signed zeros, subnormals, infinities, NaN payloads and duplicate finite values.
    failed |= expect_permutation_targets<float, uint32_t>({
        0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000,
        0x7fc12345, 0xff800042, 0x3f800000, 0x3f800000,
    });
    failed |= expect_permutation_targets<double, uint64_t>({
        0, 0x8000000000000000ull, 1, 0x8000000000000001ull,
        0x7ff0000000000000ull, 0xfff0000000000000ull,
        0x7ff8000000012345ull, 0xfff0000000000042ull,
        0x3ff0000000000000ull, 0x3ff0000000000000ull,
    });
    failed |= expect_host_write_span_contract();
    failed |= expect_short_buffer_headers_fail_before_payload_reads();

    GafimeConstBufferView prefix_const = const_view(&value, 1);
    prefix_const.struct_size = gafime_gpu_abi::kConstBufferStablePrefixSize;
    failed |= expect(
        gafime_gpu_abi::validate_const_buffer(&prefix_const, GAFIME_DTYPE_F32, 1),
        GAFIME_STATUS_OK,
        "complete standalone const stable prefix");
    prefix_const.struct_size -= 1;
    failed |= expect(
        gafime_gpu_abi::validate_const_buffer(&prefix_const, GAFIME_DTYPE_F32, 1),
        GAFIME_STATUS_ABI_MISMATCH,
        "short standalone const stable prefix");

    GafimeMutableBufferView prefix_mutable = mutable_view(&value, 1);
    prefix_mutable.struct_size = gafime_gpu_abi::kMutableBufferStablePrefixSize;
    failed |= expect(
        gafime_gpu_abi::validate_mutable_buffer(&prefix_mutable, GAFIME_DTYPE_F32, 1),
        GAFIME_STATUS_OK,
        "complete standalone mutable stable prefix");
    prefix_mutable.struct_size -= 1;
    failed |= expect(
        gafime_gpu_abi::validate_mutable_buffer(&prefix_mutable, GAFIME_DTYPE_F32, 1),
        GAFIME_STATUS_ABI_MISMATCH,
        "short standalone mutable stable prefix");

    FutureConstBufferView future_const{};
    future_const.known = const_view(&value, 1);
    future_const.known.struct_size = sizeof(future_const);
    future_const.future_field = UINT64_C(0x1234);
    failed |= expect(
        gafime_gpu_abi::validate_const_buffer(
            &future_const.known, GAFIME_DTYPE_F32, 1),
        GAFIME_STATUS_OK,
        "standalone const view future tail");

    FutureMutableBufferView future_mutable{};
    future_mutable.known = mutable_view(&value, 1);
    future_mutable.known.struct_size = sizeof(future_mutable);
    future_mutable.future_field = UINT64_C(0x5678);
    failed |= expect(
        gafime_gpu_abi::validate_mutable_buffer(
            &future_mutable.known, GAFIME_DTYPE_F32, 1),
        GAFIME_STATUS_OK,
        "standalone mutable view future tail");

    uint32_t combo = 0;
    uint32_t rank = 0;
    uint32_t family = 0;
    uint64_t candidate = 0;
    uint32_t row_flags = 0;
    GafimeNumericResultTable result{};
    result.abi_version = GAFIME_PRECISION_ABI_VERSION;
    result.struct_size = sizeof(result);
    result.max_arity = 1;
    result.metric_count = 1;
    result.capacity = 1;
    result.combo_indices = &combo;
    result.ranks = &rank;
    result.families = &family;
    result.candidate_ids = &candidate;
    result.row_flags = &row_flags;
    result.metric_values = future_mutable.known;
    failed |= expect(
        gafime_gpu_abi::validate_numeric_result_table(&result, GAFIME_DTYPE_F32),
        GAFIME_STATUS_INVALID_ARGUMENT,
        "embedded mutable view future tail");

    GafimeNumericSignificanceTable significance{};
    significance.abi_version = GAFIME_PRECISION_ABI_VERSION;
    significance.struct_size = sizeof(significance);
    significance.metric_count = 1;
    significance.row_count = 1;
    significance.candidate_ids = &candidate;
    significance.observed_metric_values = future_const.known;
    significance.p_values = mutable_view(&value, 1);
    failed |= expect(
        gafime_gpu_abi::validate_numeric_significance_table(
            &significance, GAFIME_DTYPE_F32),
        GAFIME_STATUS_INVALID_ARGUMENT,
        "embedded const view future tail");

    significance.observed_metric_values = const_view(&value, 1);
    significance.p_values = future_mutable.known;
    failed |= expect(
        gafime_gpu_abi::validate_numeric_significance_table(
            &significance, GAFIME_DTYPE_F32),
        GAFIME_STATUS_INVALID_ARGUMENT,
        "embedded mutable significance view future tail");

    return failed;
}
