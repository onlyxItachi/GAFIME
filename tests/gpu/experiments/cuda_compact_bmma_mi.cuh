// Included by the standalone fixed-bin MI experiment after its shared kernels.
constexpr unsigned kCompactBins = 96;
constexpr unsigned kTargetBins = 2;
constexpr unsigned kTileRows = 1024;
constexpr unsigned kTileWords = kTileRows / kWarp;
constexpr unsigned kPackedWords = kCompactBins * kTileWords;
constexpr unsigned kPresenceWords = kCompactBins / kWarp;

enum class CompactMode { scalar, binary };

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

template <typename Storage>
__global__ void compact_bmma(const Storage* x, unsigned rows, const Range<Storage>* ranges,
    const unsigned* target, unsigned words, unsigned long long* joint) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
            packed[bin * kTileWords + word] = matches;
        }
    }
    __syncthreads();

    constexpr unsigned kMmaBins = 8;
    constexpr unsigned kMmaWords = 4;
    const unsigned group = lane / 4, member = lane % 4;
    for (unsigned tile = warp; tile < kCompactBins / kMmaBins; tile += kThreads / kWarp) {
        const unsigned x_bin = tile * kMmaBins + group;
        int count_lo = 0, count_hi = 0;
        for (unsigned word = 0; word < active_words; word += kMmaWords) {
            const unsigned a = packed[x_bin * kTileWords + word + member];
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
    (void)x;
    (void)rows;
    (void)ranges;
    (void)target;
    (void)words;
    (void)joint;
#endif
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
                 Result* output, cudaStream_t stream) {
        require(can_score(x, y) && (mode != CompactMode::binary || bmma_), "compact MI not admitted");
        const auto [rows, candidates, shards] = shape_;
        const dim3 shard_grid(shards, candidates);
        shard_ranges<<<shard_grid, kThreads, 0, stream>>>(x.values(), y.values(), rows, partial_.get());
        checked(cudaGetLastError(), "compact feature ranges");
        global_ranges<<<candidates, kThreads, 0, stream>>>(partial_.get(), shards, range_.get());
        checked(cudaGetLastError(), "compact paired ranges");
        checked(cudaMemsetAsync(compact_.get(), 0, compact_.bytes(), stream), "reset compact joint");
        const dim3 tile_grid((rows + kTileRows - 1) / kTileRows, candidates);
        if (mode == CompactMode::binary) {
            compact_bmma<<<tile_grid, kThreads, 0, stream>>>(
                x.values(), rows, range_.get(), y.masks(), y.words(), compact_.get());
        } else {
            compact_scalar<<<tile_grid, kThreads, 0, stream>>>(
                x.values(), rows, range_.get(), y.masks(), compact_.get());
        }
        checked(cudaGetLastError(), "compact joint histogram");
        const dim3 expand_grid((kCompactBins * kCompactBins + kThreads - 1) / kThreads, candidates);
        expand_compact<<<expand_grid, kThreads, 0, stream>>>(compact_.get(), y.low(), y.high(), joint_.get());
        checked(cudaGetLastError(), "restore exact full histogram layout");
        finalize<kCompactBins><<<candidates, kScoreThreads, 0, stream>>>(joint_.get(), range_.get(), output);
        checked(cudaGetLastError(), "global MI estimator");
    }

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

enum class CompactFixture { binary, dense, nonfinite_feature, nonfinite_target, constant_target };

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
    static constexpr Shape shape{4099, 3, 8};
    auto x = make_mi_features<Storage>(shape);
    auto y = make_mi_target(shape, x);
    std::fill(x.end() - shape.rows, x.end(), Storage(0.25));
    if (fixture == CompactFixture::dense) y[19] = 0;
    if (fixture == CompactFixture::nonfinite_feature) x[shape.rows + 29] = Storage(NAN);
    if (fixture == CompactFixture::nonfinite_target) y[34] = Storage(INFINITY);
    if (fixture == CompactFixture::constant_target) std::fill(y.begin(), y.end(), Storage(1));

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
    require(ready == (fixture == CompactFixture::binary), "compact path admitted wrong histogram shape");

    if (ready && !pipeline.bmma_available()) {
        bool refused = false;
        try {
            pipeline.enqueue(CompactMode::binary, features, target, output.get(), stream.stream);
        } catch (const std::runtime_error& error) {
            refused = std::string_view(error.what()) == "compact MI not admitted";
        }
        require(refused, "unsupported loaded image accepted explicit BMMA");
    }

    std::array<Result, shape.candidates> scalar_scores{}, binary_scores{};
    const auto run = [&](CompactMode mode, std::array<Result, shape.candidates>& scores) {
        const bool use_compact = ready && (mode == CompactMode::scalar || pipeline.bmma_available());
        if (use_compact) pipeline.enqueue(mode, features, target, output.get(), stream.stream);
        else ordinary.enqueue(features.values(), target.values(), output.get(), stream.stream);
        checked(cudaStreamSynchronize(stream.stream), "complete compact MI fixture");
        checked(cudaMemcpy(scores.data(), output.get(), output.bytes(), cudaMemcpyDeviceToHost),
                "read compact MI fixture scores");
        for (unsigned col = 0; col < shape.candidates; ++col) {
            const auto first = x.begin() + size_t(col) * shape.rows;
            const std::vector<Storage> signal(first, first + shape.rows);
            Range<Storage> range{};
            const auto expected = host_histogram<kCompactBins>(signal, y, range);
            Measurements<kCompactBins, Storage, Result> observed;
            if (use_compact) pipeline.read_joint(col, observed.joint);
            else ordinary.read_pair(col, observed);
            require(observed.joint == expected, "computed histogram differs from full host histogram");
            const Result expected_score = native_score<kCompactBins, Storage, Result>(signal, y, profile);
            const Result tolerance = std::is_same_v<Result, float> ? Result(2e-6) : Result(2e-13);
            require(std::isfinite(scores[col]) && std::abs(scores[col] - expected_score) <= tolerance,
                    "full compact score differs from ordinary native ABI");
        }
    };
    run(CompactMode::scalar, scalar_scores);
    run(CompactMode::binary, binary_scores);
    require(scalar_scores == binary_scores, "compact paths do not match");
    std::printf("profile=%u,fixture=%u,compact=%u,bmma=%u,pass\n", profile, unsigned(fixture), ready,
                ready && pipeline.bmma_available());
}

void compact_correctness() {
    for (const auto fixture : {CompactFixture::binary, CompactFixture::dense, CompactFixture::nonfinite_feature,
                               CompactFixture::nonfinite_target, CompactFixture::constant_target}) {
        check_compact<float, float>(fixture, GAFIME_PRECISION_FP32);
        check_compact<float, double>(fixture, GAFIME_PRECISION_MIXED);
        check_compact<double, double>(fixture, GAFIME_PRECISION_FP64);
    }
}
