// Functional developer fixture. No payload or runtime lookup.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t lanes = 64;
constexpr uint32_t cols = 5;
constexpr uint32_t missing = UINT32_MAX;
constexpr float untouched = -73.0f;

// Same field order and binding layout as shader.metal.
struct Chunk {
    uint32_t arity, mi_bins, scaled_covariance, reserved;
    uint64_t descriptor_offset, combo_count, global_row_offset;
};
struct Info {
    uint64_t rows;
    uint32_t cols, metric_count, chunk_count, precision_profile;
};
static_assert(sizeof(Chunk) == 40 && offsetof(Chunk, descriptor_offset) == 16);
static_assert(sizeof(Info) == 24 && offsetof(Info, precision_profile) == 20);

void require(bool condition, const char* message, NSError* error = nil) {
    if (!condition) {
        const char* detail = error ? error.localizedDescription.UTF8String : nullptr;
        throw std::runtime_error(std::string(message) + (detail ? detail : ""));
    }
}

id<MTLComputePipelineState> pipeline(
    id<MTLDevice> device, id<MTLLibrary> library, NSString* name, NSUInteger expected
) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    require(function != nil, "missing shader entry");
    NSError* error = nil;
    MTLComputePipelineReflection* reflection = nil;
    auto state = [device newComputePipelineStateWithFunction:function
                    options:MTLPipelineOptionBindingInfo reflection:&reflection error:&error];
    require(state != nil && reflection != nil, "pipeline creation or reflection failed ", error);
    uint32_t mask = 0;
    for (id<MTLBinding> binding in reflection.bindings) {
        require(binding.type == MTLBindingTypeBuffer && binding.index < expected,
                "unexpected shader binding");
        const uint32_t bit = 1u << binding.index;
        require(!(mask & bit), "duplicate shader binding");
        mask |= bit;
    }
    require(mask == (1u << expected) - 1, "missing buffer binding");
    require(state.maxTotalThreadsPerThreadgroup >= lanes && device.maxThreadsPerThreadgroup.width >= lanes,
            "64-lane group unavailable");
    require(state.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength,
            "insufficient threadgroup memory");
    std::printf("entry=%s buffers=%lu width=%lu max_threads=%lu static_bytes=%lu\n",
                name.UTF8String, (unsigned long)expected, (unsigned long)state.threadExecutionWidth,
                (unsigned long)state.maxTotalThreadsPerThreadgroup,
                (unsigned long)state.staticThreadgroupMemoryLength);
    return state;
}

template <typename T>
id<MTLBuffer> upload(id<MTLDevice> device, const std::vector<T>& values) {
    require(!values.empty() && values.size() <= device.maxBufferLength / sizeof(T),
            "buffer outside device limits");
    auto buffer = [device newBufferWithBytes:values.data() length:values.size() * sizeof(T)
                     options:MTLResourceStorageModeShared];
    require(buffer != nil && buffer.contents != nullptr, "missing shared buffer");
    return buffer;
}

// Independent host oracle scatters exact doubled ranks by equal-value runs.
std::vector<uint32_t> rank_twice(const float* x, uint32_t n) {
    std::vector<uint32_t> order(n), ranks(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [x](auto a, auto b) { return x[a] < x[b]; });
    for (uint32_t start = 0; start < n;) {
        uint32_t end = start + 1;
        while (end < n && x[order[end]] == x[order[start]]) ++end;
        for (uint32_t i = start; i < end; ++i) ranks[order[i]] = start + end - 1;
        start = end;
    }
    return ranks;
}

struct Pipelines {
    id<MTLComputePipelineState> target, native, trial, trace;
};

enum class Mode {
    Normal, Reuse, MixedArity, Single, NonfiniteX, NonfiniteY, Legacy, NoCache, ConstantTarget
};
struct Case {
    uint32_t rows;
    Mode mode;
    uint32_t expected_sorted;
};

void compare(id<MTLDevice> device, id<MTLCommandQueue> queue, const Pipelines& p, Case test) {
    const auto [n, mode, expected_sorted] = test;
    require(n >= 511 && n <= 4097, "unbounded test shape");
    const float edge[] = {-std::numeric_limits<float>::max(), -0.0f, 0.0f, 1.0f,
                          std::nextafter(1.0f, 2.0f), std::numeric_limits<float>::max()};
    std::vector<float> x(n * cols), y(n);
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = static_cast<float>(i);
        x[n + i] = static_cast<float>(n - i);
        x[2 * n + i] = i % 2 == 0 ? -0.0f : 0.0f;
        x[3 * n + i] = static_cast<float>((i * 79u) % 37u);
        x[4 * n + i] = edge[i % 6];
        y[i] = mode == Mode::Reuse ? x[i] : static_cast<float>(i % (n == 512 ? 3u : 23u));
    }
    if (mode == Mode::ConstantTarget) std::fill(y.begin(), y.end(), 8.0f);
    if (mode == Mode::NonfiniteX) x[3] = std::numeric_limits<float>::infinity();
    if (mode == Mode::NonfiniteY) y[7] = std::numeric_limits<float>::quiet_NaN();

    // One unary candidate in the first chunk. Eligibility counts across
    // chunks, including a repeated descriptor and a nonzero descriptor offset.
    std::vector<uint32_t> combos{0};
    std::vector<Chunk> chunks{{1, 0, 0, 0, 0, 1, 0}};
    uint32_t count = 1;
    if (mode == Mode::MixedArity) {
        chunks.push_back({2, 0, 0, 0, combos.size(), 1, count++});
        // Both inputs are finite. Some products overflow, so this
        // candidate must recompute paired ranks even with a warm cache.
        combos.insert(combos.end(), {0, 4});
    }
    if (mode != Mode::Single) {
        const std::vector<uint32_t> rest = n > 1025 ? std::vector<uint32_t>{3}
                                                    : std::vector<uint32_t>{1, 2, 3, 4, 0};
        chunks.push_back({1, 0, 0, 0, combos.size(), rest.size(), count});
        combos.insert(combos.end(), rest.begin(), rest.end());
        count += static_cast<uint32_t>(rest.size());
    }
    const Info info{n, cols, 3, static_cast<uint32_t>(chunks.size()), mode == Mode::Legacy ? 0u : 1u};
    const auto finite = [](float v) { return std::isfinite(v); };
    const bool finite_inputs = std::all_of(x.begin(), x.end(), finite) &&
                               std::all_of(y.begin(), y.end(), finite);
    const uint32_t unary_count = count - (mode == Mode::MixedArity ? 1u : 0u);
    const uint32_t cache = mode != Mode::NoCache && finite_inputs && n >= 128 && n <= 4096 &&
                           unary_count >= 2;
    auto features = upload(device, x);
    auto means = upload(device, std::vector<float>(cols, 0));
    auto ids = upload(device, std::vector<uint32_t>{1, 2, 3});
    auto descriptors = upload(device, combos);
    auto partition = upload(device, chunks);
    auto target = upload(device, y);
    auto target_ranks = upload(device, std::vector<uint32_t>(n, missing));

    const size_t row_width = n + 1;
    const uint32_t passes = mode == Mode::Reuse ? 3 : 1;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        if (pass == 2) {
            std::reverse(y.begin(), y.end());
            std::copy(y.begin(), y.end(), static_cast<float*>(target.contents));
        }
        const bool rebuild = cache && pass != 1;
        const std::vector<float> blank(count * info.metric_count, untouched);
        auto control = upload(device, blank);
        auto trial = upload(device, blank);
        auto instrumented = upload(device, blank);
        auto diagnostic = upload(device, std::vector<uint32_t>(count * row_width, missing));
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        require(encoder != nil, "missing command encoder");
        const MTLSize group = MTLSizeMake(lanes, 1, 1);
        if (rebuild) {
            [encoder setComputePipelineState:p.target];
            [encoder setBuffer:target offset:0 atIndex:0];
            [encoder setBuffer:target_ranks offset:0 atIndex:1];
            [encoder setBytes:&info length:sizeof(info) atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake((n + lanes - 1) / lanes, 1, 1)
                    threadsPerThreadgroup:group];
        }

        auto dispatch = [&](id<MTLComputePipelineState> state, id<MTLBuffer> output, bool record) {
            [encoder setComputePipelineState:state];
            [encoder setBuffer:features offset:0 atIndex:0];
            [encoder setBuffer:target offset:0 atIndex:1];
            [encoder setBuffer:means offset:0 atIndex:2];
            [encoder setBuffer:descriptors offset:0 atIndex:3];
            [encoder setBuffer:ids offset:0 atIndex:4];
            [encoder setBuffer:partition offset:0 atIndex:5];
            [encoder setBuffer:output offset:0 atIndex:6];
            [encoder setBytes:&info length:sizeof(info) atIndex:7];
            [encoder setBuffer:target_ranks offset:0 atIndex:8];
            [encoder setBytes:&cache length:sizeof(cache) atIndex:9];
            if (record) [encoder setBuffer:diagnostic offset:0 atIndex:10];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:group];
        };
        dispatch(p.native, control, false);
        dispatch(p.trial, trial, false);
        dispatch(p.trace, instrumented, true);
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        require(command.status == MTLCommandBufferStatusCompleted, "dispatch failed ", command.error);

        const auto* baseline = static_cast<const float*>(control.contents);
        const auto* actual = static_cast<const float*>(trial.contents);
        const auto* checked = static_cast<const float*>(instrumented.contents);
        const auto* trace = static_cast<const uint32_t*>(diagnostic.contents);
        const auto* ranks = static_cast<const uint32_t*>(target_ranks.contents);
        const auto expected_y = cache ? rank_twice(y.data(), n) : std::vector<uint32_t>(n, missing);
        require(std::equal(expected_y.begin(), expected_y.end(), ranks), "target rank mismatch");
        if (mode == Mode::ConstantTarget) {
            require(baseline[1] == 0.0f, "expected zero correlation for a constant target");
        }
        if (mode == Mode::Reuse) {
            // A device sqrt/divide can round just below unit magnitude.
            // The trial and diagnostic must still match the control bitwise.
            constexpr float rounding = 8.0f * std::numeric_limits<float>::epsilon();
            const float expected = pass == 2 ? -1.0f : 1.0f;
            require(std::abs(baseline[1] - expected) <= rounding, "unexpected monotone correlation");
        }
        uint32_t sorted_count = 0;
        for (const auto& chunk : chunks) {
            for (size_t local = 0; local < chunk.combo_count; ++local) {
                const size_t row = chunk.global_row_offset + local;
                const size_t base = row * row_width;
                const bool sorted = expected_sorted != 0 && chunk.arity == 1;
                require(trace[base] == uint32_t(sorted), "wrong rank path");
                sorted_count += sorted;
                const auto column = combos[chunk.descriptor_offset + local * chunk.arity];
                const auto expected_x = sorted ? rank_twice(x.data() + column * n, n)
                                               : std::vector<uint32_t>(n, missing);
                require(std::equal(expected_x.begin(), expected_x.end(), trace + base + 1),
                        "feature rank or fallback sentinel mismatch");
                for (size_t m = 0; m < info.metric_count; ++m) {
                    const size_t offset = row * info.metric_count + m;
                    const float ref = baseline[offset];
                    require(m == 1 ? std::isfinite(ref) && std::abs(ref) <= 1.0f : ref == untouched,
                            "unwritten or unexpected control output");
                    const uint32_t bits = std::bit_cast<uint32_t>(ref);
                    require(std::bit_cast<uint32_t>(actual[offset]) == bits &&
                            std::bit_cast<uint32_t>(checked[offset]) == bits,
                            "score bits or adjacent slot mismatch");
                }
            }
        }
        require(sorted_count == expected_sorted, "wrong number of sorted candidates");
        std::printf("rows=%u mode=%u pass=%u cache=%u rebuilt=%d sorted=%u fallback=%u\n",
                    n, unsigned(mode), pass, cache, int(rebuild), sorted_count, count - sorted_count);
    }
}

void verify(NSString* path) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    require(device != nil, "no Metal device");
    NSError* error = nil;
    auto library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    require(library != nil, "cannot load experimental library ", error);
    std::printf("device=%s registry=%llu threadgroup_limit_bytes=%lu\n", device.name.UTF8String,
                (unsigned long long)device.registryID, (unsigned long)device.maxThreadgroupMemoryLength);
    const Pipelines p{
        pipeline(device, library, @"gafime_build_spearman_target_ranks", 3),
        pipeline(device, library, @"gafime_score_spearman", 10),
        pipeline(device, library, @"trial_score_spearman", 10),
        pipeline(device, library, @"trace_score_spearman", 11),
    };
    auto queue = [device newCommandQueue];
    require(queue != nil, "missing command queue");
    constexpr Case cases[] = {
        {511, Mode::Normal, 0}, {512, Mode::Normal, 6}, {512, Mode::Reuse, 6},
        {512, Mode::ConstantTarget, 6}, {513, Mode::MixedArity, 6},
        {1024, Mode::Normal, 6}, {1025, Mode::Normal, 6}, {2048, Mode::Normal, 2},
        {2049, Mode::Normal, 2}, {4095, Mode::Normal, 2}, {4096, Mode::Normal, 2},
        {4097, Mode::Normal, 0}, {512, Mode::Single, 0}, {512, Mode::NonfiniteX, 0},
        {512, Mode::NonfiniteY, 0}, {512, Mode::Legacy, 0}, {512, Mode::NoCache, 0},
    };
    for (const Case& test : cases) {
        @autoreleasepool {
            try {
                compare(device, queue, p, test);
            } catch (...) {
                std::fprintf(stderr, "failed case rows=%u mode=%u\n", test.rows, unsigned(test.mode));
                throw;
            }
        }
    }
    std::puts("METAL SPEARMAN PASS");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s trial.metallib\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        try {
            verify([NSString stringWithUTF8String:argv[1]]);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "METAL SPEARMAN FAIL %s\n", error.what());
            return 1;
        }
    }
    return 0;
}
