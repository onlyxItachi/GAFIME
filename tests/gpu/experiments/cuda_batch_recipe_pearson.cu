// Standalone scoring of already-materialized CUDA recipe signals.
#include <cuda_runtime.h>

#include "cuda_recipe_parallel_pearson.cuh"
#include "cuda_resident_recipe_pearson.h"
#include "device_recipe_pointwise.cuh"
#include "precision_abi_smoke_adapter.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using namespace recipe_experiment;
using namespace recipe_experiment::parallel_pearson;

constexpr unsigned kColumns = 4;
constexpr unsigned kMaxSignals = 16;

void require(bool condition, const char* operation) {
    if (!condition) throw std::runtime_error(operation);
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template <typename T>
class DeviceArray {
  public:
    explicit DeviceArray(size_t count) : bytes_(count * sizeof(T)) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes_), "allocate device array");
    }
    ~DeviceArray() { static_cast<void>(cudaFree(ptr_)); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    T* get() const { return ptr_; }
    size_t bytes() const { return bytes_; }

  private:
    T* ptr_ = nullptr;
    size_t bytes_;
};

class Stream {
  public:
    Stream() { check(cudaStreamCreateWithFlags(&get, cudaStreamNonBlocking), "create stream"); }
    ~Stream() {
        static_cast<void>(cudaStreamSynchronize(get));
        static_cast<void>(cudaStreamDestroy(get));
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get = nullptr;
};

template <Phase phase, typename Storage, typename T>
__global__ void batch_rows(const Storage* signals, const Storage* target, const uint32_t* invalid,
    unsigned rows, Partial<T>* scratch) {
    const unsigned groups = gridDim.x + 3;
    const unsigned group = blockIdx.y;
    const bool is_target = group == 0;
    if (!is_target && invalid[group - 1] != kNoRow) return;

    const Storage* values = is_target ? target : signals + size_t(group - 1) * rows;
    auto* partial = scratch + group * groups;
    T scale = 0, mean = 0, anchor = 0, y_scale = 0, y_mean = 0, y_anchor = 0;
    if constexpr (phase != Phase::scale) {
        scale = partial[gridDim.x].x;
        anchor = static_cast<T>(values[0]);
    }
    if constexpr (phase == Phase::covariance) {
        mean = partial[gridDim.x + 1].x;
        if (!is_target) {
            y_scale = scratch[gridDim.x].x;
            y_mean = scratch[gridDim.x + 1].x;
            y_anchor = static_cast<T>(target[0]);
        }
    }

    Partial<T> local{};
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
         row < rows; row += gridDim.x * blockDim.x) {
        T x = static_cast<T>(values[row]);
        if constexpr (phase == Phase::scale) {
            local = combine<phase>(local, Partial<T>{x < 0 ? -x : x, T(0), T(0)});
        } else {
            x = scaled_difference(x, anchor, scale);
            if constexpr (phase == Phase::mean) {
                local = combine<phase>(local, Partial<T>{x, T(0), T(0)});
            } else {
                const T dx = x - mean;
                const T dy = is_target ? T(0)
                    : scaled_difference(static_cast<T>(target[row]), y_anchor, y_scale) - y_mean;
                local = combine<phase>(local, Partial<T>{dx * dx, T(0), dx * dy});
            }
        }
    }
    local = block_reduce<phase>(local);
    if (threadIdx.x == 0) partial[blockIdx.x] = local;
}

template <Phase phase, typename T>
__global__ void batch_reduce(const uint32_t* invalid, unsigned blocks, unsigned rows, Partial<T>* scratch) {
    const unsigned group = blockIdx.x;
    if (group != 0 && invalid[group - 1] != kNoRow) return;
    auto* partial = scratch + group * (blocks + 3);
    Partial<T> local{};
    for (unsigned block = threadIdx.x; block < blocks; block += blockDim.x) {
        local = combine<phase>(local, partial[block]);
    }
    local = block_reduce<phase>(local);
    if (threadIdx.x == 0) {
        if constexpr (phase == Phase::scale) partial[blocks] = local;
        if constexpr (phase == Phase::mean) partial[blocks + 1].x = local.x / static_cast<T>(rows);
        if constexpr (phase == Phase::covariance) partial[blocks + 2] = local;
    }
}

template <typename T>
__global__ void batch_finalize(const uint32_t* invalid, unsigned candidates, unsigned blocks,
                               const Partial<T>* scratch, T* output) {
    const unsigned candidate = threadIdx.x;
    if (candidate >= candidates || invalid[candidate] != kNoRow) return;
    const auto x = scratch[(candidate + 1) * (blocks + 3) + blocks + 2];
    const auto y = scratch[blocks + 2].x;
    output[candidate] = pearson(Partial<T>{x.x, y, x.xy});
}

template <Phase phase, typename Storage, typename T>
void enqueue_batch_phase(const Storage* signal, const Storage* target, const uint32_t* invalid,
    unsigned rows, unsigned candidates, unsigned blocks, Partial<T>* scratch, cudaStream_t stream) {
    const dim3 grid(blocks, candidates + 1);
    batch_rows<phase><<<grid, kThreads, 0, stream>>>(signal, target, invalid, rows, scratch);
    check(cudaGetLastError(), "batched row reduction");
    batch_reduce<phase><<<candidates + 1, kThreads, 0, stream>>>(invalid, blocks, rows, scratch);
    check(cudaGetLastError(), "batched partial reduction");
}

GafimeLocalRecipeRequestV1 wire_request(unsigned profile, const Declaration& recipe) {
    GafimeLocalRecipeRequestV1 wire{};
    wire.version = GAFIME_LOCAL_RECIPE_APPLY_V1;
    wire.struct_size = sizeof(wire);
    wire.profile = profile;
    wire.term_count = static_cast<uint32_t>(recipe.terms.size());
    for (unsigned i = 0; i < wire.term_count; ++i) {
        const auto& term = recipe.terms[i];
        wire.terms[i] = {term.column, uint32_t(term.operation.kind),
            term.mean ? GAFIME_LOCAL_RECIPE_CENTERED : 0U, 0, term.operation.parameter, term.mean.value_or(0)};
    }
    for (unsigned i = 0; i < recipe.fold.size(); ++i) wire.combiners[i] = uint32_t(recipe.fold[i]);
    wire.output_transform = uint32_t(recipe.output.kind);
    wire.output_parameter = recipe.output.parameter;
    return wire;
}

template <typename Storage, typename Result>
class NativeControl {
  public:
    NativeControl() = default;
    ~NativeControl() { if (handle_ != nullptr) static_cast<void>(gafime_gpu_matrix_free_v2(handle_)); }
    NativeControl(const NativeControl&) = delete;
    NativeControl& operator=(const NativeControl&) = delete;

    void initialize(unsigned rows, unsigned profile, const std::vector<Storage>& column_major,
                    const std::vector<Storage>& target) {
        using namespace gafime_precision_smoke;
        route_ = route_for_profile(profile);
        std::vector<Storage> row_major(column_major.size());
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned col = 0; col < kColumns; ++col) {
                row_major[row * kColumns + col] = column_major[col * rows + row];
            }
        }
        const GafimeNumericMatrixDesc desc{GAFIME_PRECISION_ABI_VERSION, sizeof(desc), route_,
            GAFIME_MATRIX_ROW_MAJOR, 0, rows, kColumns, kColumns, row_major.size() * sizeof(Storage), {}};
        require(gafime_gpu_matrix_alloc_v2(0, &desc, &handle_) == GAFIME_STATUS_OK, "native allocation");
        const auto x = const_view(route_.storage_dtype, row_major.data(), row_major.size());
        const auto y = const_view(route_.storage_dtype, target.data(), target.size());
        require(gafime_gpu_matrix_upload_v2(handle_, &route_, &x, &y, rows, kColumns) == GAFIME_STATUS_OK,
                "native upload");
        api_ = gafime_gpu_query_recipe_pearson_v1(GAFIME_LOCAL_RECIPE_PEARSON_V1,
                                                sizeof(GafimeLocalRecipePearsonApiV1));
        require(api_ != nullptr && api_->score != nullptr, "native score unavailable");
    }

    uint32_t score(const GafimeLocalRecipeRequestV1& wire, Result& value) {
        const auto dst = gafime_precision_smoke::mutable_view(route_.result_dtype, &value, 1);
        const auto status = api_->score(handle_, &wire, &dst);
        require(status.status == GAFIME_STATUS_OK, "native score failed");
        return status.invalid_row;
    }

  private:
    GafimeNumericRoute route_{};
    GafimeGpuMatrix handle_ = nullptr;
    const GafimeLocalRecipePearsonApiV1* api_ = nullptr;
};

template <typename T>
bool same_bits(T left, T right) {
    using Bits = std::conditional_t<std::is_same_v<T, float>, uint32_t, uint64_t>;
    return std::bit_cast<Bits>(left) == std::bit_cast<Bits>(right);
}

template <typename Storage, typename Result>
class Fixture {
  public:
    Fixture(unsigned rows, unsigned candidates, unsigned profile)
        : rows_(admitted(rows, candidates)), count_(candidates),
          blocks_(std::min(kMaxBlocks, (rows_ + kRowsPerBlock - 1) / kRowsPerBlock)),
          profile_(profile), actual_(candidates), invalid_rows_(candidates) {}

    void upload(const std::vector<Storage>& features, const std::vector<Storage>& target) {
        require(features.size() == size_t(kColumns) * rows_ && target.size() == rows_ &&
                    std::all_of(target.begin(), target.end(), [](Storage y) { return std::isfinite(y); }),
                "fixture requires a finite, coherent resident target");
        native_.initialize(rows_, profile_, features, target);
        copy(features_.get(), features.data(), features_.bytes(), cudaMemcpyHostToDevice);
        copy(target_.get(), target.data(), target_.bytes(), cudaMemcpyHostToDevice);
        synchronize();
    }

    void recipes(const std::vector<Declaration>& recipes) {
        require(recipes.size() == count_, "recipe batch shape mismatch");
        std::vector<Descriptor<Storage>> descriptors;
        wires_.clear();
        for (const auto& item : recipes) {
            descriptors.push_back(lower<Storage>(item, kColumns));
            wires_.push_back(wire_request(profile_, item));
        }
        std::vector<Result> canaries(count_, kCanary);
        try {
            copy(descriptors_.get(), descriptors.data(), descriptors_.bytes(), cudaMemcpyHostToDevice);
            copy(scores_.get(), canaries.data(), scores_.bytes(), cudaMemcpyHostToDevice);
            synchronize();
        } catch (...) {
            // The queued copies can still refer to the local host arrays.
            static_cast<void>(cudaStreamSynchronize(stream_.get));
            throw;
        }
    }

    void enqueue_materialized() {
        check(cudaMemsetAsync(status_.get(), 0xff, status_.bytes(), stream_.get), "reset recipe statuses");
        const dim3 grid((rows_ + kBlock - 1) / kBlock, count_);
        materialize<<<grid, kBlock, 0, stream_.get>>>(features_.get(), rows_, descriptors_.get(),
                                                     signals_.get(), status_.get());
        check(cudaGetLastError(), "materialize fitted recipes");
    }

    void enqueue_batch_score() {
        enqueue_phase<Phase::scale>();
        enqueue_phase<Phase::mean>();
        enqueue_phase<Phase::covariance>();
        batch_finalize<<<1, kThreads, 0, stream_.get>>>(status_.get(), count_, blocks_,
                                                       scratch_batch_.get(), scores_.get());
        check(cudaGetLastError(), "finalize Pearson batch");
    }

    void enqueue_single_signals() {
        for (unsigned col = 0; col < count_; ++col) {
            const auto* x = signals_.get() + size_t(col) * rows_;
            check(launch_phase<Phase::scale>(x, target_.get(), rows_, scratch_one_.get(), blocks_,
                                             stream_.get), "single-signal scale");
            check(launch_phase<Phase::mean>(x, target_.get(), rows_, scratch_one_.get(), blocks_,
                                            stream_.get), "single-signal mean");
            check(launch_phase<Phase::covariance>(x, target_.get(), rows_, scratch_one_.get(), blocks_,
                                                  stream_.get), "single-signal covariance");
            copy(scores_.get() + col, &scratch_one_.get()[blocks_ + 2].x, sizeof(Result),
                 cudaMemcpyDeviceToDevice);
        }
    }

    void read_completed() {
        copy(actual_.data(), scores_.get(), scores_.bytes(), cudaMemcpyDeviceToHost);
        copy(invalid_rows_.data(), status_.get(), status_.bytes(), cudaMemcpyDeviceToHost);
        synchronize();
    }

    void check_native(unsigned expected_invalid) {
        for (unsigned col = 0; col < count_; ++col) {
            Result score = kCanary;
            const auto invalid = native_.score(wires_[col], score);
            require(invalid == invalid_rows_[col], "first-invalid row differs from native scorer");
            if (invalid != kNoRow) {
                require(invalid == expected_invalid && actual_[col] == kCanary && score == kCanary,
                        "rejected recipe changed its result canary");
            } else {
                require(std::isfinite(score) && same_bits(actual_[col], score),
                        "valid batch result differs in bits from native scorer");
            }
        }
        const auto rejected = std::count_if(invalid_rows_.begin(), invalid_rows_.end(),
                                            [](auto row) { return row != kNoRow; });
        require(rejected == (expected_invalid == kNoRow ? 0 : 1), "missing rejected fixture signal");
    }

    void run_native() {
        for (unsigned col = 0; col < count_; ++col) {
            const auto invalid = native_.score(wires_[col], actual_[col]);
            require(invalid == kNoRow, "benchmark input was rejected by native scorer");
        }
    }

    void synchronize() { check(cudaStreamSynchronize(stream_.get), "complete fixture stream"); }
    cudaStream_t stream() const { return stream_.get; }
    size_t scratch_batch_bytes() const { return scratch_batch_.bytes(); }
    size_t scratch_single_bytes() const { return scratch_one_.bytes(); }
    std::vector<Result> actual() const { return actual_; }

  private:
    static unsigned admitted(unsigned rows, unsigned candidates) {
        require(candidates <= kMaxSignals, "too many batch signals");
        validate_shape(rows, kColumns, candidates);
        return rows;
    }

    void copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
        check(cudaMemcpyAsync(dst, src, bytes, kind, stream_.get), "copy fixture arrays");
    }

    template <Phase phase>
    void enqueue_phase() {
        enqueue_batch_phase<phase>(signals_.get(), target_.get(), status_.get(), rows_, count_,
                                   blocks_, scratch_batch_.get(), stream_.get);
    }

    static constexpr Result kCanary = Result(-47);
    unsigned rows_, count_, blocks_, profile_;
    std::vector<Result> actual_;
    std::vector<uint32_t> invalid_rows_;
    std::vector<GafimeLocalRecipeRequestV1> wires_;
    NativeControl<Storage, Result> native_;
    DeviceArray<Storage> features_{size_t(rows_) * kColumns}, target_{rows_};
    DeviceArray<Storage> signals_{size_t(rows_) * count_};
    DeviceArray<Descriptor<Storage>> descriptors_{count_};
    DeviceArray<uint32_t> status_{count_};
    DeviceArray<Result> scores_{count_};
    DeviceArray<Partial<Result>> scratch_batch_{size_t(blocks_ + 3) * (count_ + 1)};
    DeviceArray<Partial<Result>> scratch_one_{blocks_ + 3};
    Stream stream_;
};

template <typename T>
void make_input(std::vector<T>& features, std::vector<T>& target, unsigned rows, bool edge) {
    features.resize(size_t(rows) * kColumns);
    target.resize(rows);
    const auto high = std::numeric_limits<T>::max() / T(4);
    const T next_up = std::nextafter(T(1), T(2));
    for (unsigned row = 0; row < rows; ++row) {
        const T variation = T(int(row % 119) - 59) / T(61);
        features[row] = edge ? (row % 2 == 0 ? high : -high) : variation;
        features[rows + row] = edge && (row == 3 || row == 259) ? T(-1) : T(0.5) + variation / T(4);
        features[2 * rows + row] = T(0.5);
        features[3 * rows + row] = row == 17 ? next_up : T(1);
        target[row] = edge ? (row == 91 ? next_up : T(1)) : variation + T(row % 13) / T(17);
    }
}

std::vector<Declaration> recipes(unsigned count, bool invalid) {
    std::vector<Declaration> out;
    for (unsigned col = 0; col < count; ++col) {
        const auto x = col % kColumns;
        const auto input_op = x == 1 && invalid ? Transform::log : Transform::identity;
        const auto output_op = col >= kColumns ? Transform::negate : Transform::identity;
        out.push_back({{{x, {input_op, 0}, std::nullopt}}, {}, {output_op, 0}});
    }
    return out;
}

template <typename Storage, typename Result>
void correctness(unsigned profile) {
    constexpr unsigned rows = 8'195;
    constexpr unsigned candidates = 4;
    std::vector<Storage> x, y;
    make_input(x, y, rows, true);
    Fixture<Storage, Result> fixture(rows, candidates, profile);
    fixture.upload(x, y);
    fixture.recipes(recipes(candidates, true));
    fixture.enqueue_materialized();
    fixture.enqueue_batch_score();
    fixture.read_completed();
    fixture.check_native(3);
    const auto values = fixture.actual();
    const long double expected = -1.0L / (rows - 1);
    require(values[2] == Result(0) && !std::signbit(values[2]), "constant signal lost positive zero");
    require(std::abs(values[3] - expected) <= std::abs(expected) * 128 * std::numeric_limits<Result>::epsilon(),
            "disjoint one-ULP fixture lost shifted Pearson semantics");

    fixture.recipes(recipes(candidates, false));
    fixture.enqueue_materialized();
    fixture.enqueue_batch_score();
    fixture.read_completed();
    fixture.check_native(kNoRow);
    const auto batched = fixture.actual();
    fixture.enqueue_single_signals();
    fixture.read_completed();
    const auto single = fixture.actual();
    for (unsigned i = 0; i < candidates; ++i) {
        require(same_bits(batched[i], single[i]), "valid resident paths differ in bits");
    }
    std::printf("profile=%u,rows=%u,candidates=%u,invalid_then_valid_and_native_bitwise,pass\n",
                profile, rows, candidates);
}

class Event {
  public:
    Event() { check(cudaEventCreate(&get), "create event"); }
    ~Event() { static_cast<void>(cudaEventDestroy(get)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t get = nullptr;
};

void benchmark(unsigned candidates, bool batch_first) {
    constexpr unsigned rows = 65'539;
    constexpr unsigned samples = 6;
    constexpr unsigned loops = 4;
    std::vector<float> x, y;
    make_input(x, y, rows, false);
    Fixture<float, double> fixture(rows, candidates, GAFIME_PRECISION_MIXED);
    fixture.upload(x, y);
    fixture.recipes(recipes(candidates, false));
    fixture.enqueue_materialized();
    fixture.enqueue_batch_score();
    fixture.read_completed();
    fixture.check_native(kNoRow);
    const auto batched = fixture.actual();
    fixture.enqueue_single_signals();
    fixture.read_completed();
    const auto single = fixture.actual();
    for (unsigned i = 0; i < candidates; ++i) require(same_bits(batched[i], single[i]), "resident timing check");

    Event begin, end;
    for (unsigned sample = 0; sample < samples; ++sample) {
        const bool first = batch_first != (sample % 2 != 0);
        for (unsigned position = 0; position < 2; ++position) {
            const bool batch = first != (position != 0);
            const auto wall = std::chrono::steady_clock::now();
            check(cudaEventRecord(begin.get, fixture.stream()), "start benchmark");
            for (unsigned i = 0; i < loops; ++i) {
                if (batch) fixture.enqueue_batch_score();
                else fixture.enqueue_single_signals();
            }
            check(cudaEventRecord(end.get, fixture.stream()), "stop benchmark");
            check(cudaEventSynchronize(end.get), "wait for resident score");
            const auto elapsed = std::chrono::steady_clock::now() - wall;
            float event_ms = 0;
            check(cudaEventElapsedTime(&event_ms, begin.get, end.get), "resident event duration");
            const double wall_ms = std::chrono::duration<double, std::milli>(elapsed).count() / loops;
            const size_t scratch = batch ? fixture.scratch_batch_bytes() : fixture.scratch_single_bytes();
            std::printf("%u,%u,%u,resident,%s,%u,%zu,%.9f,%.9f\n", rows, candidates, sample,
                batch ? "batch" : "single", position, scratch, event_ms / loops, wall_ms);
        }
    }

    // The native ABI's complete invocation creates scratch and materializes
    // each fitted recipe internally. The batch has previously allocated
    // scratch and staged descriptors. Report those boundaries separately.
    for (unsigned sample = 0; sample < samples; ++sample) {
        const bool first = batch_first != (sample % 2 != 0);
        for (unsigned position = 0; position < 2; ++position) {
            const bool batch = first != (position != 0);
            const auto wall = std::chrono::steady_clock::now();
            for (unsigned i = 0; i < loops; ++i) {
                if (batch) {
                    fixture.enqueue_materialized();
                    fixture.enqueue_batch_score();
                    fixture.read_completed();
                } else {
                    fixture.run_native();
                }
            }
            const auto elapsed = std::chrono::steady_clock::now() - wall;
            const double wall_ms = std::chrono::duration<double, std::milli>(elapsed).count() / loops;
            std::printf("%u,%u,%u,recipe_to_host,%s,%u,,,%0.9f\n", rows, candidates, sample,
                batch ? "batch" : "native_abi", position, wall_ms);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && (std::string_view(argv[1]) == "bench-batch-first" ||
                         std::string_view(argv[1]) == "bench-single-first")) {
            const bool batch_first = std::string_view(argv[1]) == "bench-batch-first";
            std::puts("rows,candidates,sample,boundary,route,position,score_scratch_bytes,event_ms,wall_ms");
            benchmark(1, batch_first);
            benchmark(8, !batch_first);
        } else {
            require(argc == 1, "unknown standalone batch Pearson command");
            correctness<float, float>(GAFIME_PRECISION_FP32);
            correctness<float, double>(GAFIME_PRECISION_MIXED);
            correctness<double, double>(GAFIME_PRECISION_FP64);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
