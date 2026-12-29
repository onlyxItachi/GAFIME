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

template <typename Storage, typename Word>
int expect_shuffle_copy(const std::array<Word, 7>& bits) {
    static_assert(sizeof(Storage) == sizeof(Word));
    using gafime_gpu_abi::shuffle_target_copy;
    std::array<Storage, 7> source{};
    std::memcpy(source.data(), bits.data(), sizeof(Word) * bits.size());
    const auto unchanged = [&] {
        return std::memcmp(source.data(), bits.data(), sizeof(Word) * bits.size()) == 0;
    };
    // Enumerate every legal sequence, including self-swaps, through seven
    // rows. The oracle moves indices and gathers the original encodings.
    uint64_t schedules = 1;
    for (size_t rows = 0; rows <= bits.size(); ++rows) {
        if (rows > 1) schedules *= rows;
        for (uint64_t schedule = 0; schedule < schedules; ++schedule) {
            std::array<size_t, 7> order{0, 1, 2, 3, 4, 5, 6};
            auto key = schedule;
            for (size_t n = rows; n > 1; --n) {
                std::swap(order[n - 1], order[key % n]);
                key /= n;
            }
            std::array<Storage, 9> out{};
            out.fill(Storage{42});
            key = schedule;
            size_t remaining = rows;
            const bool ok = shuffle_target_copy(
                source.data(), out.data() + 1, rows, [&](uint64_t n) -> uint64_t {
                    if (n != remaining || n <= 1) return n;
                    --remaining;
                    const auto choice = key % n;
                    key /= n;
                    return choice;
                });
            if (!ok || remaining > 1 || key != 0 || !unchanged()) return 1;
            if (out.front() != Storage{42} || out[rows + 1] != Storage{42}) return 1;
            for (size_t i = 0; i < rows; ++i) {
                if (std::bit_cast<Word>(out[i + 1]) != bits[order[i]]) return 1;
            }
        }
    }
    const auto invalid = [](uint64_t n) { return n; };
    std::array<Storage, 7> scratch{};
    if (shuffle_target_copy(source.data(), scratch.data(), bits.size(), invalid) ||
        shuffle_target_copy(source.data(), source.data(), 1, invalid) ||
        shuffle_target_copy(source.data(), scratch.data(), UINT64_MAX, invalid) ||
        !unchanged()) return 1;
    return 0;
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
    failed |= expect(expect_shuffle_copy<float, uint32_t>({
        0, 0x80000000U, 0x7fc00071U, 0x7f800001U, 1, 0xff800000U, 0x3f800000U,
    }), 0, "binary32 implicit target shuffle");
    failed |= expect(expect_shuffle_copy<double, uint64_t>({
        0, 0x8000000000000000ULL, 0x7ff8000000000071ULL, 0x7ff0000000000001ULL,
        1, 0xfff0000000000000ULL, 0x3ff0000000000000ULL,
    }), 0, "binary64 implicit target shuffle");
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
