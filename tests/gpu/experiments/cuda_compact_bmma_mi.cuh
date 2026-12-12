// Included by the standalone fixed-bin MI experiment after its shared kernels.
constexpr unsigned kCompactBins = 96;
constexpr unsigned kTargetBins = 2;
constexpr unsigned kTileRows = 1024;
constexpr unsigned kTileWords = kTileRows / kWarp;
constexpr unsigned kPackedWords = kCompactBins * kTileWords;
constexpr unsigned kPresenceWords = kCompactBins / kWarp;

enum class CompactMode { scalar, binary, swizzled_bmma, swizzled_popc, striped, grouped };
constexpr std::array kCompactModes{
    CompactMode::scalar, CompactMode::binary, CompactMode::swizzled_bmma,
    CompactMode::swizzled_popc, CompactMode::striped, CompactMode::grouped
};

constexpr bool needs_bmma(CompactMode mode) {
    return mode == CompactMode::binary || mode == CompactMode::swizzled_bmma;
}

Shape admit_compact_shape(Shape shape) {
    require(shape.rows > 0 && shape.rows <= kMaxRows &&
                shape.candidates > 0 && shape.candidates <= kMaxCandidates &&
                shape.shards > 0 && shape.shards <= kMaxShards &&
                size_t(shape.rows) * shape.candidates <= kMaxInputValues,
            "shape outside compact workload");
    return shape;
}

__global__ void supports_compact_bmma(unsigned* flag) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    *flag = 1;
#else
    *flag = 0;
#endif
}

bool compact_bmma_available() {
    int device = 0;
    cudaDeviceProp info{};
    checked(cudaGetDevice(&device), "current device");
    checked(cudaGetDeviceProperties(&info, device), "device properties");
    if (info.major < 8 || info.sharedMemPerBlock < kPackedWords * sizeof(unsigned)) return false;
    DeviceArray<unsigned> flag(1);
    supports_compact_bmma<<<1, 1>>>(flag.get());
    checked(cudaGetLastError(), "BMMA image probe");
    unsigned loaded = 0;
    checked(cudaMemcpy(&loaded, flag.get(), sizeof(loaded), cudaMemcpyDeviceToHost), "BMMA image readback");
    return loaded != 0;
}

template <typename Storage>
__global__ void mark_target_bins(const Storage* target, unsigned rows, const Range<Storage>* range,
                                 unsigned* present) {
    if (!admits_histogram(*range) || range->count != rows) return;
    __shared__ unsigned block_bins[kPresenceWords];
    if (threadIdx.x < kPresenceWords) block_bins[threadIdx.x] = 0;
    __syncthreads();
    const Storage inverse = Storage(kCompactBins) / (range->max_y - range->min_y);
    const unsigned lane = threadIdx.x % kWarp;
    for (unsigned first = blockIdx.x * blockDim.x + threadIdx.x - lane; first < rows;
         first += gridDim.x * blockDim.x) {
        const unsigned row = first + lane;
        const unsigned bin = row < rows
            ? fixed_bin<kCompactBins>(target[row], range->min_y, inverse) : kCompactBins;
        const auto peers = __match_any_sync(0xffffffffU, bin);
        if (bin < kCompactBins && lane == static_cast<unsigned>(__ffs(peers) - 1)) {
            atomicOr(block_bins + bin / kWarp, 1U << (bin % kWarp));
        }
    }
    __syncthreads();
    if (threadIdx.x < kPresenceWords && block_bins[threadIdx.x] != 0) {
        atomicOr(present + threadIdx.x, block_bins[threadIdx.x]);
    }
}

template <typename Storage>
__global__ void pack_target_bins(const Storage* target, unsigned rows, const Range<Storage>* range,
                                unsigned low, unsigned high, unsigned words, unsigned* packed) {
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned word = (blockIdx.x * blockDim.x + threadIdx.x) / kWarp;
    if (word >= words) return;
    const Storage inverse = Storage(kCompactBins) / (range->max_y - range->min_y);
    const unsigned row = word * kWarp + lane;
    const unsigned id = row < rows ? fixed_bin<kCompactBins>(target[row], range->min_y, inverse) : kCompactBins;
    const unsigned lo_mask = __ballot_sync(0xffffffffU, id == low);
    const unsigned hi_mask = __ballot_sync(0xffffffffU, id == high);
    if (lane == 0) {
        packed[word] = lo_mask;
        packed[words + word] = hi_mask;
    }
}

template <typename Storage>
class CompactTarget {
  public:
    explicit CompactTarget(unsigned rows) : rows_(admitted(rows)), words_((rows_ + kWarp - 1) / kWarp) {}

    void acquire(const std::vector<Storage>& values, cudaStream_t stream) {
        require(!acquired_ && values.size() == rows_, "compact target already acquired or invalid shape");
        checked(cudaMemcpyAsync(target_.get(), values.data(), target_.bytes(), cudaMemcpyHostToDevice, stream),
                "upload owned target");
        acquired_ = true;
    }

    bool prepare(cudaStream_t stream) {
        require(acquired_ && !attempted_, "compact target preparation must follow acquisition");
        attempted_ = true;
        checked(cudaMemsetAsync(present_.get(), 0, present_.bytes(), stream), "reset target bin presence");
        shard_ranges<<<kMaxShards, kThreads, 0, stream>>>(target_.get(), target_.get(), rows_, partial_.get());
        checked(cudaGetLastError(), "compact target ranges");
        global_ranges<<<1, kThreads, 0, stream>>>(partial_.get(), kMaxShards, range_.get());
        checked(cudaGetLastError(), "compact target range");
        mark_target_bins<<<kMaxShards, kThreads, 0, stream>>>(target_.get(), rows_, range_.get(), present_.get());
        checked(cudaGetLastError(), "mark exact target bins");
        checked(cudaStreamSynchronize(stream), "complete target presence");
        std::array<unsigned, kPresenceWords> present{};
        checked(cudaMemcpy(present.data(), present_.get(), sizeof(present), cudaMemcpyDeviceToHost),
                "read exact target bin presence");
        unsigned occupied = 0;
        for (unsigned bin = 0; bin < kCompactBins; ++bin) {
            if ((present[bin / kWarp] & (1U << (bin % kWarp))) == 0) continue;
            if (occupied == kTargetBins) return false;
            active_[occupied++] = bin;
        }
        if (occupied != kTargetBins) return false;
        constexpr unsigned warps_per_block = kThreads / kWarp;
        pack_target_bins<<<(words_ + warps_per_block - 1) / warps_per_block, kThreads, 0, stream>>>(
            target_.get(), rows_, range_.get(), active_[0], active_[1], words_, masks_.get());
        checked(cudaGetLastError(), "pack exactly occupied target bins");
        checked(cudaStreamSynchronize(stream), "complete target preparation");
        ready_ = true;
        return true;
    }

    const Storage* values() const { return target_.get(); }
    const Range<Storage>* range() const { return range_.get(); }
    unsigned rows() const { return rows_; }
    bool ready() const { return ready_; }
    const unsigned* masks() const { return masks_.get(); }
    unsigned words() const { return words_; }
    unsigned low() const { return active_[0]; }
    unsigned high() const { return active_[1]; }
    size_t mask_bytes() const { return masks_.bytes(); }

  private:
    static unsigned admitted(unsigned rows) {
        require(rows > 0 && rows <= kMaxRows, "compact target shape outside budget");
        return rows;
    }

    unsigned rows_, words_;
    DeviceArray<Storage> target_{rows_};
    DeviceArray<Range<Storage>> partial_{kMaxShards}, range_{1};
    DeviceArray<unsigned> present_{kPresenceWords}, masks_{size_t(words_) * kTargetBins};
    std::array<unsigned, kTargetBins> active_{};
    bool acquired_ = false;
    bool attempted_ = false;
    bool ready_ = false;
};

// The immutable acquisition checked every feature. The admitted target
// has no missing rows either, so all candidates see its prepared extrema.
// Keep the paired histogram range without rereading the target per column.
template <typename Storage>
__global__ void compact_feature_ranges(const Storage* x, const Range<Storage>* target,
                                       unsigned rows, Range<Storage>* partials) {
    x += size_t(blockIdx.y) * rows;
    auto range = empty_range<Storage>();
    range.min_y = target->min_y;
    range.max_y = target->max_y;
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += gridDim.x * blockDim.x) {
        const Storage value = x[row];
        range.min_x = min(range.min_x, value);
        range.max_x = max(range.max_x, value);
        ++range.count;
    }
    range = block_range(range);
    if (threadIdx.x == 0) partials[blockIdx.y * gridDim.x + blockIdx.x] = range;
}

template <typename Storage>
__global__ void compact_scalar(const Storage* x, unsigned rows, const Range<Storage>* ranges,
    const unsigned* target, unsigned long long* joint) {
    const unsigned candidate = blockIdx.y;
    const auto range = ranges[candidate];
    if (range.count != rows || !admits_histogram(range)) return;
    x += size_t(candidate) * rows;
    joint += candidate * kCompactBins * kTargetBins;
    __shared__ unsigned counts[kCompactBins * kTargetBins];
    for (unsigned i = threadIdx.x; i < kCompactBins * kTargetBins; i += blockDim.x) counts[i] = 0;
    __syncthreads();
    const Storage inverse = Storage(kCompactBins) / (range.max_x - range.min_x);
    const unsigned first = blockIdx.x * kTileRows;
    const unsigned end = min(rows, first + kTileRows);
    for (unsigned row = first + threadIdx.x; row < end; row += blockDim.x) {
        const auto x_bin = fixed_bin<kCompactBins>(x[row], range.min_x, inverse);
        const unsigned class_id = (target[row / kWarp] & (1U << (row % kWarp))) == 0;
        atomicAdd(counts + x_bin * kTargetBins + class_id, 1U);
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < kCompactBins * kTargetBins; i += blockDim.x) {
        if (counts[i] != 0) atomicAdd(joint + i, static_cast<unsigned long long>(counts[i]));
    }
}

// Keep the 32 words of a membership row together. In each octet of bins,
// the eight groups select disjoint four-bank subsets for the MMA fragment.
// XOR also spreads a warp's writes for a fixed word over all 32 banks.
template <bool Swizzle>
__device__ unsigned packed_offset(unsigned bin, unsigned word) {
    static_assert(kTileWords == 32);
    if constexpr (Swizzle) word ^= ((bin & 7U) << 2) | ((bin >> 3) & 3U);
    return bin * kTileWords + word;
}

template <CompactMode Mode, typename Storage>
__global__ void compact_packed(const Storage* x, unsigned rows, const Range<Storage>* ranges,
    const unsigned* target, unsigned words, unsigned long long* joint) {
    constexpr bool swizzle = Mode != CompactMode::binary;
    const unsigned candidate = blockIdx.y;
    const auto range = ranges[candidate];
    if (range.count != rows || !admits_histogram(range)) return;
    x += size_t(candidate) * rows;
    joint += candidate * kCompactBins * kTargetBins;
    __shared__ unsigned packed[kPackedWords];
    for (unsigned i = threadIdx.x; i < kPackedWords; i += blockDim.x) packed[i] = 0;
    __syncthreads();
    const unsigned first = blockIdx.x * kTileRows;
    const unsigned active_rows = min(rows - first, kTileRows);
    const unsigned active_words = (active_rows + kWarp - 1) / kWarp;
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned warp = threadIdx.x / kWarp;
    const Storage inverse = Storage(kCompactBins) / (range.max_x - range.min_x);
    for (unsigned word = warp; word < active_words; word += kThreads / kWarp) {
        const unsigned local_row = word * kWarp + lane;
        const unsigned bin = local_row < active_rows
            ? fixed_bin<kCompactBins>(x[first + local_row], range.min_x, inverse) : kCompactBins;
        const auto matches = __match_any_sync(0xffffffffU, bin);
        if (bin < kCompactBins && lane == static_cast<unsigned>(__ffs(matches) - 1)) {
            packed[packed_offset<swizzle>(bin, word)] = matches;
        }
    }
    __syncthreads();

    if constexpr (Mode == CompactMode::swizzled_popc) {
        // Identical packing and geometry, replace the padded contraction
        // by direct intersections. Only the low mask is needed on input.
        const unsigned bin = threadIdx.x;
        if (bin < kCompactBins) {
            unsigned count_lo = 0, count_hi = 0;
            for (unsigned word = 0; word < active_words; ++word) {
                const unsigned bits = packed[packed_offset<swizzle>(bin, word)];
                const unsigned low = target[first / kWarp + word];
                count_lo += __popc(bits & low);
                count_hi += __popc(bits & ~low);
            }
            // Invalid tail lanes have no membership bits in either count.
            if (count_lo) atomicAdd(joint + bin * kTargetBins, static_cast<unsigned long long>(count_lo));
            if (count_hi) atomicAdd(joint + bin * kTargetBins + 1, static_cast<unsigned long long>(count_hi));
        }
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr unsigned kMmaBins = 8;
    constexpr unsigned kMmaWords = 4;
    const unsigned group = lane / 4, member = lane % 4;
    for (unsigned tile = warp; tile < kCompactBins / kMmaBins; tile += kThreads / kWarp) {
        const unsigned x_bin = tile * kMmaBins + group;
        int count_lo = 0, count_hi = 0;
        for (unsigned word = 0; word < active_words; word += kMmaWords) {
            const unsigned a = packed[packed_offset<swizzle>(x_bin, word + member)];
            const unsigned target_word = first / kWarp + word + member;
            const unsigned b = group < kTargetBins && target_word < words
                ? target[group * words + target_word] : 0U;
            asm("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
                "{%0, %1}, {%2}, {%3}, {%0, %1};"
                : "+r"(count_lo), "+r"(count_hi)
                : "r"(a), "r"(b));
        }
        // Only member zero owns the two occupied target columns.
        if (member == 0) {
            if (count_lo != 0) atomicAdd(joint + x_bin * kTargetBins, static_cast<unsigned long long>(count_lo));
            if (count_hi != 0) atomicAdd(joint + x_bin * kTargetBins + 1, static_cast<unsigned long long>(count_hi));
        }
    }
#else
    (void)words;
#endif
}

// One private counter per warp and feature bin. Pack the two target
// classes in the low and high halves. Even if every row in the stripe
// maps to one bin and class, no carry can cross the 16-bit boundary.
constexpr unsigned kStripeRows = 8192;
static_assert(kStripeRows < 65536 && kStripeRows % kThreads == 0);
static_assert(kThreads >= kCompactBins && kThreads % kWarp == 0 && kTargetBins == 2);

template <bool Grouped, typename Storage>
__global__ void compact_striped(const Storage* x, unsigned rows, const Range<Storage>* ranges,
                                const unsigned* target, unsigned long long* joint) {
    const unsigned candidate = blockIdx.y;
    const auto range = ranges[candidate];
    if (range.count != rows || !admits_histogram(range)) return;
    x += size_t(candidate) * rows;
    joint += candidate * kCompactBins * kTargetBins;
    constexpr unsigned warps = kThreads / kWarp;
    __shared__ unsigned counters[warps * kCompactBins];
    const unsigned warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    auto* counts = counters + warp * kCompactBins;
    for (unsigned bin = lane; bin < kCompactBins; bin += kWarp) counts[bin] = 0;
    __syncwarp();

    const Storage inverse = Storage(kCompactBins) / (range.max_x - range.min_x);
    const unsigned first = blockIdx.x * kStripeRows;
    const unsigned end = min(rows, first + kStripeRows);
    for (unsigned base = first + warp * kWarp; base < end; base += kThreads) {
        const unsigned row = base + lane;
        const unsigned low = target[base / kWarp];
        if constexpr (Grouped) {
            const unsigned bin = row < end
                ? fixed_bin<kCompactBins>(x[row], range.min_x, inverse) : kCompactBins;
            const unsigned peers = __match_any_sync(0xffffffffU, bin);
            if (bin < kCompactBins && lane == static_cast<unsigned>(__ffs(peers) - 1)) {
                atomicAdd(counts + bin, __popc(peers & low) | (unsigned(__popc(peers & ~low)) << 16));
            }
        } else if (row < end) {
            const unsigned bin = fixed_bin<kCompactBins>(x[row], range.min_x, inverse);
            atomicAdd(counts + bin, (low & (1U << lane)) ? 1U : 65536U);
        }
    }
    __syncthreads();
    if (threadIdx.x < kCompactBins) {
        unsigned pair = 0;
        for (unsigned w = 0; w < warps; ++w) pair += counters[w * kCompactBins + threadIdx.x];
        auto* cell = joint + threadIdx.x * kTargetBins;
        if (pair & 65535U) atomicAdd(cell, static_cast<unsigned long long>(pair & 65535U));
        if (pair >> 16) atomicAdd(cell + 1, static_cast<unsigned long long>(pair >> 16));
    }
}

__global__ void expand_compact(const unsigned long long* compact, unsigned low, unsigned high,
                               uint64_t* joint) {
    const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= kCompactBins * kCompactBins) return;
    const unsigned y = cell % kCompactBins;
    const size_t pair = (blockIdx.y * kCompactBins + cell / kCompactBins) * kTargetBins;
    uint64_t count = 0;
    if (y == low) count = compact[pair];
    if (y == high) count = compact[pair + 1];
    joint[blockIdx.y * kCompactBins * kCompactBins + cell] = count;
}

template <typename Storage>
class CompactFeatures {
  public:
    CompactFeatures(Shape shape, size_t count) : shape_(admitted(shape, count)) {}

    void acquire(const std::vector<Storage>& values, cudaStream_t stream) {
        require(!acquired_ && values.size() * sizeof(Storage) == data_.bytes(), "feature acquisition mismatch");
        finite_ = std::all_of(values.begin(), values.end(), [](Storage v) { return std::isfinite(v); });
        checked(cudaMemcpyAsync(data_.get(), values.data(), data_.bytes(), cudaMemcpyHostToDevice, stream),
                "upload owned features");
        acquired_ = true;
    }

    bool ready() const { return acquired_ && finite_; }
    Shape shape() const { return shape_; }
    const Storage* values() const { return data_.get(); }

  private:
    static Shape admitted(Shape shape, size_t count) {
        const auto accepted = admit_compact_shape(shape);
        require(count == size_t(accepted.rows) * accepted.candidates, "feature payload does not match compact shape");
        return accepted;
    }

    Shape shape_;
    bool finite_ = false;
    bool acquired_ = false;
    DeviceArray<Storage> data_{size_t(shape_.rows) * shape_.candidates};
};

template <typename Storage, typename Result>
class CompactMi {
  public:
    explicit CompactMi(Shape shape) : shape_(admit_compact_shape(shape)), bmma_(compact_bmma_available()) {}

    bool can_score(const CompactFeatures<Storage>& x, const CompactTarget<Storage>& y) const {
        const auto observed = x.shape();
        return x.ready() && y.ready() && observed.rows == shape_.rows && y.rows() == shape_.rows &&
               observed.candidates == shape_.candidates;
    }

    bool bmma_available() const { return bmma_; }

    void enqueue(CompactMode mode, const CompactFeatures<Storage>& x, const CompactTarget<Storage>& y,
                 Result* output, cudaStream_t stream, bool reuse_target = false) {
        require(can_score(x, y) && (!needs_bmma(mode) || bmma_), "compact MI not admitted");
        const auto [rows, candidates, shards] = shape_;
        const dim3 shard_grid(shards, candidates);
        if (reuse_target) {
            compact_feature_ranges<<<shard_grid, kThreads, 0, stream>>>(
                x.values(), y.range(), rows, partial_.get());
        } else {
            shard_ranges<<<shard_grid, kThreads, 0, stream>>>(x.values(), y.values(), rows, partial_.get());
        }
        checked(cudaGetLastError(), "compact feature ranges");
        global_ranges<<<candidates, kThreads, 0, stream>>>(partial_.get(), shards, range_.get());
        checked(cudaGetLastError(), "compact paired ranges");
        count(mode, x, y, stream);
        const dim3 expand_grid((kCompactBins * kCompactBins + kThreads - 1) / kThreads, candidates);
        expand_compact<<<expand_grid, kThreads, 0, stream>>>(compact_.get(), y.low(), y.high(), joint_.get());
        checked(cudaGetLastError(), "restore exact full histogram layout");
        finalize<kCompactBins><<<candidates, kScoreThreads, 0, stream>>>(joint_.get(), range_.get(), output);
        checked(cudaGetLastError(), "global MI estimator");
    }

  private:
    friend void benchmark_compact_routes(Shape shape, bool skew, bool reverse);

    // For stage timings only. The immediately preceding enqueue must have
    // established the pair-global ranges on this same immutable input.
    void count(CompactMode mode, const CompactFeatures<Storage>& x, const CompactTarget<Storage>& y,
               cudaStream_t stream) {
        require(can_score(x, y) && (!needs_bmma(mode) || bmma_), "compact MI not admitted");
        const auto rows = shape_.rows;
        checked(cudaMemsetAsync(compact_.get(), 0, compact_.bytes(), stream), "reset compact joint");
        const dim3 tile_grid((rows + kTileRows - 1) / kTileRows, shape_.candidates);
        const dim3 stripes((rows + kStripeRows - 1) / kStripeRows, shape_.candidates);
        switch (mode) {
        case CompactMode::scalar:
            compact_scalar<<<tile_grid, kThreads, 0, stream>>>(
                x.values(), rows, range_.get(), y.masks(), compact_.get());
            break;
        case CompactMode::binary:
            compact_packed<CompactMode::binary><<<tile_grid, kThreads, 0, stream>>>(
                x.values(), rows, range_.get(), y.masks(), y.words(), compact_.get());
            break;
        case CompactMode::swizzled_bmma:
            compact_packed<CompactMode::swizzled_bmma><<<tile_grid, kThreads, 0, stream>>>(
                x.values(), rows, range_.get(), y.masks(), y.words(), compact_.get());
            break;
        case CompactMode::swizzled_popc:
            compact_packed<CompactMode::swizzled_popc><<<tile_grid, kThreads, 0, stream>>>(
                x.values(), rows, range_.get(), y.masks(), y.words(), compact_.get());
            break;
        case CompactMode::striped:
            compact_striped<false><<<stripes, kThreads, 0, stream>>>(
                x.values(), rows, range_.get(), y.masks(), compact_.get());
            break;
        case CompactMode::grouped:
            compact_striped<true><<<stripes, kThreads, 0, stream>>>(
                x.values(), rows, range_.get(), y.masks(), compact_.get());
            break;
        }
        checked(cudaGetLastError(), "compact joint histogram");
    }

  public:
    void read_joint(unsigned candidate, std::array<uint64_t, kCompactBins * kCompactBins>& joint) {
        require(candidate < shape_.candidates, "candidate outside compact result shape");
        checked(cudaMemcpy(joint.data(), joint_.get() + size_t(candidate) * kCompactBins * kCompactBins,
                            joint.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "read compact joint");
    }

    size_t scratch_bytes() const {
        return partial_.bytes() + range_.bytes() + compact_.bytes() + joint_.bytes();
    }

  private:
    Shape shape_;
    bool bmma_;
    DeviceArray<Range<Storage>> partial_{size_t(shape_.candidates) * shape_.shards};
    DeviceArray<Range<Storage>> range_{shape_.candidates};
    DeviceArray<unsigned long long> compact_{size_t(shape_.candidates) * kCompactBins * kTargetBins};
    DeviceArray<uint64_t> joint_{size_t(shape_.candidates) * kCompactBins * kCompactBins};
};

enum class CompactFixture { binary, dense, nonfinite_feature, nonfinite_target, constant_target,
                            skew, extremes, subnormal };

template <typename T>
std::vector<T> make_mi_features(Shape shape) {
    std::vector<T> x(size_t(shape.rows) * shape.candidates);
    uint32_t bits = 201;
    for (auto& value : x) {
        bits = bits * 1'664'525U + 1'013'904'223U;
        value = T((bits >> 8) % 10'001) / T(10'000);
    }
    return x;
}

template <typename T>
std::vector<T> make_mi_target(Shape shape, const std::vector<T>& features) {
    std::vector<T> target(shape.rows);
    for (unsigned row = 0; row < shape.rows; ++row) {
        const bool positive = (features[row] > T(0.5)) != (row % 29 == 0);
        target[row] = positive ? T(0.9375) : T(-0.375);
    }
    return target;
}

template <typename Storage, typename Result>
void check_compact(CompactFixture fixture, unsigned profile) {
    constexpr unsigned candidates = 3;
    const Shape shape{fixture == CompactFixture::skew ? 2 * kStripeRows + 1 : 4099, candidates, 8};
    auto x = make_mi_features<Storage>(shape);
    auto y = make_mi_target(shape, x);
    std::fill(x.end() - shape.rows, x.end(), Storage(0.25));
    if (fixture == CompactFixture::dense) y[19] = 0;
    if (fixture == CompactFixture::nonfinite_feature) x[shape.rows + 29] = Storage(NAN);
    if (fixture == CompactFixture::nonfinite_target) y[34] = Storage(INFINITY);
    if (fixture == CompactFixture::constant_target) std::fill(y.begin(), y.end(), Storage(1));

    if (fixture == CompactFixture::skew) {
        std::fill_n(x.begin(), shape.rows, Storage(1));
        std::fill(y.begin(), y.end(), Storage(1));
        x[shape.rows - 1] = y.back() = Storage(0);
    }
    if (fixture == CompactFixture::extremes) {
        x[0] = std::numeric_limits<Storage>::max();
        x[1] = -x[0];
    }
    if (fixture == CompactFixture::subnormal) {
        std::fill_n(x.begin(), shape.rows, Storage(0));
        x[0] = std::numeric_limits<Storage>::denorm_min();
    }

    CompactFeatures<Storage> features(shape, x.size());
    CompactTarget<Storage> target(shape.rows);
    CompactMi<Storage, Result> pipeline(shape);
    StreamedScore<kCompactBins, Storage, Result> ordinary(shape);
    DeviceArray<Result> output(shape.candidates);
    Stream stream;
    features.acquire(x, stream.stream);
    target.acquire(y, stream.stream);
    static_cast<void>(target.prepare(stream.stream));
    const bool ready = pipeline.can_score(features, target);
    const bool eligible = fixture == CompactFixture::binary || fixture == CompactFixture::skew ||
                          fixture == CompactFixture::extremes || fixture == CompactFixture::subnormal;
    require(ready == eligible, "compact path admitted wrong histogram shape");

    for (const auto mode : {CompactMode::binary, CompactMode::swizzled_bmma}) {
        if (!ready || pipeline.bmma_available()) continue;
        bool refused = false;
        try {
            pipeline.enqueue(mode, features, target, output.get(), stream.stream);
        } catch (const std::runtime_error& error) {
            refused = std::string_view(error.what()) == "compact MI not admitted";
        }
        require(refused, "unsupported loaded image accepted explicit BMMA");
    }

    using Joint = std::array<uint64_t, kCompactBins * kCompactBins>;
    std::vector<Joint> expected(candidates);
    std::array<Result, candidates> references{}, scalar_scores{}, scores{};
    for (unsigned col = 0; col < candidates; ++col) {
        const auto first = x.begin() + size_t(col) * shape.rows;
        const std::vector<Storage> signal(first, first + shape.rows);
        Range<Storage> range{};
        expected[col] = host_histogram<kCompactBins>(signal, y, range);
        references[col] = native_score<kCompactBins, Storage, Result>(signal, y, profile);
    }
    for (const bool reuse : {false, true}) {
        for (const auto mode : kCompactModes) {
            const bool use_compact = ready && (!needs_bmma(mode) || pipeline.bmma_available());
            if (use_compact) pipeline.enqueue(mode, features, target, output.get(), stream.stream, reuse);
            else ordinary.enqueue(features.values(), target.values(), output.get(), stream.stream);
            checked(cudaStreamSynchronize(stream.stream), "complete compact MI fixture");
            checked(cudaMemcpy(scores.data(), output.get(), output.bytes(), cudaMemcpyDeviceToHost),
                    "read compact MI fixture scores");
            for (unsigned col = 0; col < shape.candidates; ++col) {
                Measurements<kCompactBins, Storage, Result> observed;
                if (use_compact) pipeline.read_joint(col, observed.joint);
                else ordinary.read_pair(col, observed);
                require(observed.joint == expected[col], "computed histogram differs from full host histogram");
                const Result expected_score = references[col];
                const Result tolerance = std::is_same_v<Result, float> ? Result(2e-6) : Result(2e-13);
                require(std::isfinite(scores[col]) && std::abs(scores[col] - expected_score) <= tolerance,
                        "full compact score differs from ordinary native ABI");
            }
            if (!reuse && mode == CompactMode::scalar) scalar_scores = scores;
            else require(scalar_scores == scores, "compact paths do not match");
        }
    }
    std::printf("profile=%u,fixture=%u,compact=%u,bmma=%u,pass\n", profile, unsigned(fixture), ready,
                ready && pipeline.bmma_available());
}

void compact_correctness() {
    for (const auto fixture : {CompactFixture::binary, CompactFixture::dense, CompactFixture::nonfinite_feature,
                               CompactFixture::nonfinite_target, CompactFixture::constant_target,
                               CompactFixture::skew, CompactFixture::extremes, CompactFixture::subnormal}) {
        check_compact<float, float>(fixture, GAFIME_PRECISION_FP32);
        check_compact<float, double>(fixture, GAFIME_PRECISION_MIXED);
        check_compact<double, double>(fixture, GAFIME_PRECISION_FP64);
    }
}
