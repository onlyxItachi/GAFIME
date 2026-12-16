// Experimental lowering and pointwise execution of fitted tabular recipes.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace recipe_experiment {

constexpr std::uint32_t kMaxValues = 10'000'000;
constexpr std::uint32_t kMaxCandidateRows = 10'000'000;
constexpr std::uint32_t kMaxColumns = 100'000;
constexpr std::uint32_t kMaxCandidates = 1'024;
constexpr std::uint32_t kMaxTerms = 5;
constexpr std::uint32_t kBlock = 256;
constexpr std::uint32_t kBatch = 4;
constexpr std::uint32_t kNoRow = std::numeric_limits<std::uint32_t>::max();

enum class Transform : std::uint8_t {
    identity, log, exp, sqrt, tanh, sigmoid, square, negate, abs, inverse, cube,
    relu, leaky_relu, gelu_tanh, silu, softplus,
};

enum class Combiner : std::uint8_t { multiply, add, subtract, divide, maximum, minimum };

template <typename T>
struct Operation {
    Transform kind{};
    T parameter{};
};

struct Term {
    std::uint32_t column;
    Operation<double> operation;
    std::optional<double> mean;
};

struct Declaration {
    std::vector<Term> terms;
    std::vector<Combiner> fold;
    Operation<double> output;
};

template <typename T>
struct NativeTerm {
    std::uint32_t column;
    Operation<T> operation;
    T mean;
    bool centered;
};

template <typename T>
struct Descriptor {
    std::uint32_t terms;
    NativeTerm<T> input[kMaxTerms];
    Combiner fold[kMaxTerms - 1];
    Operation<T> output;
};

inline void validate_shape(std::uint32_t rows, std::uint32_t columns, std::size_t candidates) {
    if (rows == 0 || columns == 0 || columns > kMaxColumns ||
        candidates == 0 || candidates > kMaxCandidates ||
        rows > kMaxValues / columns || rows > kMaxCandidateRows / candidates) {
        throw std::invalid_argument("device recipe shape exceeds the experiment budget");
    }
}

template <typename T>
Operation<T> lower_operation(const Operation<double>& op) {
    if (op.kind > Transform::softplus || !(op.parameter >= 0.0 && op.parameter <= 1.0) ||
        (op.kind != Transform::leaky_relu && op.parameter != 0.0)) {
        throw std::invalid_argument("invalid recipe transform or parameter");
    }
    return {op.kind, static_cast<T>(op.parameter == 0.0 ? 0.0 : op.parameter)};
}

template <typename T>
Descriptor<T> lower(const Declaration& recipe, std::uint32_t columns) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    static_assert(std::is_trivially_copyable_v<Descriptor<T>>);
    if (recipe.terms.empty() || recipe.terms.size() > kMaxTerms ||
        recipe.fold.size() != recipe.terms.size() - 1) {
        throw std::invalid_argument("invalid device recipe arity");
    }

    Descriptor<T> result{};
    result.terms = static_cast<std::uint32_t>(recipe.terms.size());
    result.output = lower_operation<T>(recipe.output);
    for (std::uint32_t i = 0; i < result.terms; ++i) {
        const auto& term = recipe.terms[i];
        if (term.column >= columns) throw std::invalid_argument("invalid recipe column");
        const double saved_mean = term.mean.value_or(0.0);
        if (!std::isfinite(saved_mean) || std::abs(saved_mean) > std::numeric_limits<T>::max()) {
            throw std::invalid_argument("fitted mean exceeds the selected width");
        }
        const auto mean = static_cast<T>(saved_mean);
        if (static_cast<double>(mean) != saved_mean) {
            throw std::invalid_argument("fitted mean is not exact at the selected width");
        }
        result.input[i] = {term.column, lower_operation<T>(term.operation), mean, term.mean.has_value()};
    }
    for (std::uint32_t i = 0; i + 1 < result.terms; ++i) {
        if (recipe.fold[i] > Combiner::minimum) throw std::invalid_argument("invalid combiner");
        result.fold[i] = recipe.fold[i];
    }
    return result;
}

template <typename T>
struct Math;

template <>
struct Math<float> {
    static __device__ float log(float x) { return logf(x); }
    static __device__ float exp(float x) { return expf(x); }
    static __device__ float sqrt(float x) { return sqrtf(x); }
    static __device__ float tanh(float x) { return tanhf(x); }
    static __device__ float abs(float x) { return fabsf(x); }
    static __device__ float log1p(float x) { return log1pf(x); }
};

template <>
struct Math<double> {
    static __device__ double log(double x) { return ::log(x); }
    static __device__ double exp(double x) { return ::exp(x); }
    static __device__ double sqrt(double x) { return ::sqrt(x); }
    static __device__ double tanh(double x) { return ::tanh(x); }
    static __device__ double abs(double x) { return ::fabs(x); }
    static __device__ double log1p(double x) { return ::log1p(x); }
};

template <typename T>
__device__ T sigmoid(T x) {
    if (x < T(0)) {
        const T e = Math<T>::exp(x);
        return e / (T(1) + e);
    }
    return T(1) / (T(1) + Math<T>::exp(-x));
}

template <typename T>
__device__ bool transform(T& x, Operation<T> op) {
    if (!isfinite(x)) return false;
    switch (op.kind) {
        case Transform::identity: break;
        case Transform::log:
            if (!(x > T(0))) return false;
            x = Math<T>::log(x);
            break;
        case Transform::exp: x = Math<T>::exp(x); break;
        case Transform::sqrt:
            if (x < T(0)) return false;
            x = Math<T>::sqrt(x);
            break;
        case Transform::tanh: x = Math<T>::tanh(x); break;
        case Transform::sigmoid: x = sigmoid(x); break;
        case Transform::square: x = x * x; break;
        case Transform::negate: x = -x; break;
        case Transform::abs: x = Math<T>::abs(x); break;
        case Transform::inverse:
            if (x == T(0)) return false;
            x = T(1) / x;
            break;
        case Transform::cube: x = (x * x) * x; break;
        case Transform::relu:
            if (x < T(0)) x = T(0);
            break;
        case Transform::leaky_relu:
            if (x < T(0)) x = op.parameter * x;
            break;
        case Transform::gelu_tanh:
            if (x <= T(-10)) {
                x = -T(0);
            } else if (x < T(10)) {
                constexpr T scale = T(1.1283791670955126 / 1.4142135623730951);
                x = T(0.5) * x * (T(1) + Math<T>::tanh(scale * (x + T(0.044715) * x * x * x)));
            }
            break;
        case Transform::silu: x = x * sigmoid(x); break;
        case Transform::softplus:
            x = (x > T(0) ? x : T(0)) + Math<T>::log1p(Math<T>::exp(-Math<T>::abs(x)));
            break;
        default: return false;
    }
    return isfinite(x);
}

template <typename T>
__device__ bool combine(T& left, Combiner op, T right) {
    switch (op) {
        case Combiner::multiply: left = left * right; break;
        case Combiner::add: left = left + right; break;
        case Combiner::subtract: left = left - right; break;
        case Combiner::divide:
            if (right == T(0)) return false;
            left = left / right;
            break;
        case Combiner::maximum:
            if (right > left) left = right;
            break;
        case Combiner::minimum:
            if (right < left) left = right;
            break;
        default: return false;
    }
    return isfinite(left);
}

template <typename T>
__device__ bool read_term(const T* resident, std::uint32_t rows, std::uint32_t row,
                          const NativeTerm<T>& term, T& value) {
    value = resident[static_cast<std::size_t>(term.column) * rows + row];
    if (term.centered) value = value - term.mean;
    return transform(value, term.operation);
}

template <typename T>
__device__ bool evaluate(const T* resident, std::uint32_t rows, std::uint32_t row,
                         const Descriptor<T>& recipe, T& value) {
    if (!read_term(resident, rows, row, recipe.input[0], value)) return false;
    for (std::uint32_t i = 1; i < recipe.terms; ++i) {
        T right;
        if (!read_term(resident, rows, row, recipe.input[i], right) ||
            !combine(value, recipe.fold[i - 1], right)) return false;
    }
    return transform(value, recipe.output);
}

// One block handles a row interval of one recipe. Status is initialized to
// kNoRow on this stream. The candidate's entire signal is usable only with
// that status after the kernel. The per-block reduction bounds contention.
// The default always interprets the full descriptor. The two fixed variants
// are instantiated only by the opt-in resident apply launcher.
enum class UnaryKernel { generic, square, softplus };

template <typename T, UnaryKernel Kernel = UnaryKernel::generic>
__global__ void materialize(const T* resident, std::uint32_t rows,
                            const Descriptor<T>* descriptors, T* output,
                            std::uint32_t* invalid_rows) {
    __shared__ std::uint32_t first_invalid;
    if (threadIdx.x == 0) first_invalid = kNoRow;
    __syncthreads();

    const std::uint32_t recipe = blockIdx.y;
    const std::uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        T value;
        bool valid;
        if constexpr (Kernel == UnaryKernel::generic) {
            valid = evaluate(resident, rows, row, descriptors[recipe], value);
        } else {
            static_assert(std::is_same_v<T, float>);
            // read_term performs the original centering and finite checks.
            // Identity output adds no operation after a valid transform.
            auto term = descriptors[recipe].input[0];
            term.operation = {Kernel == UnaryKernel::square ? Transform::square : Transform::softplus, T(0)};
            valid = read_term(resident, rows, row, term, value);
        }
        output[static_cast<std::size_t>(recipe) * rows + row] = valid ? value : T(0);
        if (!valid) atomicMin(&first_invalid, row);
    }
    __syncthreads();
    if (threadIdx.x == 0 && first_invalid != kNoRow) {
        atomicMin(invalid_rows + recipe, first_invalid);
    }
}

}  // namespace recipe_experiment
