// Standalone addition to fp64_mma_centered_dot.cu, sharing its loaded-image gate.
// Inputs are bounded synthetic raw binary32 or binary64 columns. Reductions,
// centering, products and scores all use double arithmetic on both routes.
__device__ double column_sum(double value) {
    __shared__ double values[kThreads];
    values[threadIdx.x] = value;
    __syncthreads();
    for (unsigned offset = kThreads / 2; offset; offset /= 2) {
        if (threadIdx.x < offset) values[threadIdx.x] += values[threadIdx.x + offset];
        __syncthreads();
    }
    const double sum = values[0];
    __syncthreads();
    return sum;
}

template<class T>
__global__ void center_and_norm(const T* raw, unsigned rows, double* centered, double* norms) {
    const unsigned base = blockIdx.x * rows;
    double sum = 0;
    for (unsigned r = threadIdx.x; r < rows; r += kThreads) sum += raw[base + r];
    const double mean = column_sum(sum) / rows;
    double sq = 0;
    for (unsigned r = threadIdx.x; r < rows; r += kThreads) {
        const double delta = static_cast<double>(raw[base + r]) - mean;
        centered[base + r] = delta;
        sq = __fma_rn(delta, delta, sq);
    }
    const double norm = column_sum(sq);
    if (threadIdx.x == 0) norms[blockIdx.x] = norm;
}

// A coalesced SIMT comparator. The original thread-per-dot loop was a
// useful arithmetic control but left independent row work serialized.
__global__ void warp_products(const double* x, const double* y, Shape s, unsigned tasks,
                              double* partials) {
    const unsigned task = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    if (task >= tasks) return;
    const unsigned cells = s.candidates * s.targets;
    const unsigned cell = task % cells;
    const unsigned start = (task / cells) * kRowsPerChunk;
    const unsigned lane = threadIdx.x % kWarpSize;
    double sum = 0;
    for (unsigned r = start + lane; r < min(s.rows, start + kRowsPerChunk); r += kWarpSize) {
        sum = __fma_rn(x[(cell / s.targets) * s.rows + r],
                       y[(cell % s.targets) * s.rows + r], sum);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffU, sum, offset);
    }
    if (lane == 0) partials[task] = sum;
}

__global__ void pearson_final(const double* partials, const double* norms, Shape s,
                              unsigned chunks, double* result) {
    const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned cells = s.candidates * s.targets;
    if (cell >= cells) return;
    double cov = 0;
    for (unsigned i = 0; i < chunks; ++i) cov += partials[i * cells + cell];
    const double xx = norms[cell / s.targets];
    const double yy = norms[s.candidates + cell % s.targets];
    result[cell] = xx == 0 || yy == 0 ? 0 : cov / sqrt(xx * yy);
}

template<class T>
long double pearson_oracle(const T* x, const T* y, unsigned rows) {
    long double sx = 0, sy = 0;
    for (unsigned i = 0; i < rows; ++i) {
        sx += x[i];
        sy += y[i];
    }
    long double xx = 0, yy = 0, xy = 0;
    for (unsigned i = 0; i < rows; ++i) {
        const auto dx = x[i] - sx / rows;
        const auto dy = y[i] - sy / rows;
        xx += dx * dx;
        yy += dy * dy;
        xy += dx * dy;
    }
    return xx == 0 || yy == 0 ? 0 : xy / std::sqrt(xx * yy);
}

template<class T>
void pearson_case(Shape s, bool with_mma, bool timing) {
    validate(s);
    const unsigned vectors = s.candidates + s.targets;
    const unsigned cells = s.candidates * s.targets;
    const unsigned chunks = div_ceil(s.rows, kRowsPerChunk);
    std::mt19937 random(201);
    std::vector<T> input(vectors * s.rows);
    for (unsigned v = 0; v < vectors; ++v) {
        for (unsigned r = 0; r < s.rows; ++r) {
            const double noise = static_cast<int>(random() % 241) - 120;
            input[v * s.rows + r] = static_cast<T>((!timing && v == 0) ? 5.0 :
                11.0 + (v % 3 == 0 ? -1 : 1) * (r % 97 / 31.0 + noise / 127.0));
        }
    }
    // Include an exact negative of a nonconstant candidate and a constant target.
    if (!timing && s.targets > 1 && s.candidates > 1) {
        for (unsigned r = 0; r < s.rows; ++r) {
            input[s.candidates * s.rows + r] = -input[s.rows + r];
            input[(s.candidates + 1) * s.rows + r] = 2;
        }
    }
    DeviceBuffer<T> raw(input.size());
    DeviceBuffer<double> centered(input.size()), norms(vectors), partials(cells * chunks), result(cells);
    CUDA_CHECK(cudaMemcpy(raw.get(), input.data(), input.size() * sizeof(T), cudaMemcpyHostToDevice));
    const auto launch = [&](bool mma) {
        center_and_norm<<<vectors, kThreads>>>(raw.get(), s.rows, centered.get(), norms.get());
        CUDA_CHECK(cudaGetLastError());
        const auto* y = centered.get() + s.candidates * s.rows;
        if (mma) {
            const unsigned tasks = chunks * div_ceil(s.candidates, 8) * div_ceil(s.targets, 8);
            dmma_partials<<<div_ceil(tasks, kThreads / kWarpSize), kThreads>>>(
                centered.get(), y, s, tasks, partials.get());
        } else {
            const unsigned tasks = chunks * cells;
            warp_products<<<div_ceil(tasks, kThreads / kWarpSize), kThreads>>>(
                centered.get(), y, s, tasks, partials.get());
        }
        CUDA_CHECK(cudaGetLastError());
        pearson_final<<<div_ceil(cells, kThreads), kThreads>>>(
            partials.get(), norms.get(), s, chunks, result.get());
        CUDA_CHECK(cudaGetLastError());
    };
    std::vector<long double> expected(cells);
    for (unsigned i = 0; i < cells; ++i) {
        expected[i] = pearson_oracle(input.data() + (i / s.targets) * s.rows,
            input.data() + (s.candidates + i % s.targets) * s.rows, s.rows);
    }
    const unsigned arms = with_mma ? 2 : 1;
    long double errors[2]{};
    for (unsigned mode = 0; mode < arms; ++mode) {
        launch(mode != 0);
        std::vector<double> actual(cells);
        CUDA_CHECK(cudaMemcpy(actual.data(), result.get(), cells * sizeof(double), cudaMemcpyDeviceToHost));
        for (unsigned i = 0; i < cells; ++i) {
            const auto error = std::abs(actual[i] - expected[i]);
            if (!std::isfinite(actual[i]) || error > 2e-12L ||
                (expected[i] == 0 && (actual[i] != 0 || std::signbit(actual[i])))) {
                throw std::runtime_error("Pearson CPU oracle mismatch");
            }
            errors[mode] = std::max(errors[mode], error);
        }
    }
    Event start, stop;
    for (unsigned trial = 0; trial < (timing ? 12U : 1U); ++trial) {
        for (unsigned pos = 0; pos < arms; ++pos) {
            const unsigned mode = (trial + pos) % arms;
            constexpr unsigned repeats = 4;
            const auto wall = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaEventRecord(start.get()));
            for (unsigned i = 0; i < repeats; ++i) launch(mode != 0);
            CUDA_CHECK(cudaEventRecord(stop.get()));
            CUDA_CHECK(cudaEventSynchronize(stop.get()));
            const auto elapsed = std::chrono::steady_clock::now() - wall;
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
            std::printf("%zu,%u,%u,%u,%s,%u,%u,%zu,%.9Le,%.9f,%.9f\n", sizeof(T)*8, s.rows,
                s.candidates, s.targets, mode ? "dmma" : "warp", trial, pos,
                (input.size()+vectors+cells*chunks)*sizeof(double), errors[mode], ms / repeats,
                std::chrono::duration<double,std::milli>(elapsed).count()/repeats);
        }
    }
}
