// Fixed, complete family. CUDA 1.1 no-offset SplitMix/Fisher-Yates schedule
// from precision_launcher.cu, shuffling copies directly instead of indices.
void permutation_bank(const std::vector<double>& y, Shape s, double* bank) {
    for (unsigned t = 0; t < s.targets; ++t) {
        double* dst = bank + t * s.rows;
        std::copy(y.begin(), y.end(), dst);
        if (!t) continue;  // observed
        unsigned long long state = 201ULL ^ (t - 1ULL) * 0xD1B54A32D192ED03ULL ^
                                   0xA5A5A5A59E3779B9ULL;
        for (unsigned n = s.rows; n > 1; --n) {
            auto z = (state += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            std::swap(dst[n - 1], dst[(z ^ (z >> 31)) % n]);
        }
    }
}

__device__ double strength(double r) {
    return isfinite(r) ? fmin(1.0, fabs(r)) : -INFINITY;
}

// One CTA covers every candidate and every target in this bounded fixture.
static_assert(kMaxCandidates <= kThreads && kMaxTargets <= kThreads);
__global__ void fixed_max_t(const double* scores, Shape s, unsigned* counts) {
    __shared__ double maximum[kMaxTargets];
    const unsigned i = threadIdx.x;
    if (i > 0 && i < s.targets) {
        double best = -INFINITY;
        for (unsigned c = 0; c < s.candidates; ++c) {
            best = fmax(best, strength(scores[c * s.targets + i]));
        }
        maximum[i] = best;
    }
    __syncthreads();
    if (i < s.candidates) {
        unsigned hits = 0;
        const double observed = strength(scores[i * s.targets]);
        for (unsigned t = 1; t < s.targets; ++t) hits += maximum[t] >= observed;
        counts[i] = hits;
    }
}

void check_count_threshold() {
    // Independent index-shuffle known answers for CUDA 1.1 seed 201.
    const std::vector<double> indices{0, 1, 2, 3, 4, 5, 6};
    const std::vector<double> expected{0, 1, 2, 3, 4, 5, 6,
                                       3, 1, 2, 5, 6, 4, 0,
                                       6, 5, 2, 4, 0, 1, 3};
    std::vector<double> bank(expected.size());
    permutation_bank(indices, Shape{7, 2, 3, false}, bank.data());
    if (bank != expected) throw std::runtime_error("permutation schedule mismatch");

    // Exact tie and the two adjacent doubles. The null maxima can come
    // from another candidate, including the negative tail.
    const double x = 0.5;
    const double data[] = {x, 0, 0, 0, -0.75, -x, -std::nextafter(x, 0.), std::nextafter(x, 1.)};
    DeviceBuffer<double> scores(8);
    DeviceBuffer<unsigned> counts(2);
    unsigned got[2];
    CUDA_CHECK(cudaMemcpy(scores.get(), data, sizeof(data), cudaMemcpyHostToDevice));
    fixed_max_t<<<1, kThreads>>>(scores.get(), Shape{1, 2, 4, false}, counts.get());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(got, counts.get(), sizeof(got), cudaMemcpyDeviceToHost));
    if (got[0] != 2 || got[1] != 0) throw std::runtime_error("maxT threshold mismatch");
}

template<class T>
std::vector<unsigned> host_hits(const std::vector<T>& scores, Shape s) {
    std::vector<unsigned> counts(s.candidates);
    for (unsigned t = 1; t < s.targets; ++t) {
        T maximum = 0;
        for (unsigned i = t; i < scores.size(); i += s.targets) {
            maximum = std::max(maximum, std::abs(scores[i]));
        }
        for (unsigned c = 0; c < s.candidates; ++c) {
            counts[c] += maximum >= std::min(T{1}, std::abs(scores[c * s.targets]));
        }
    }
    return counts;
}

std::string counts_text(const std::vector<unsigned>& counts) {
    std::string text;
    for (const auto n : counts) {
        if (!text.empty()) text += '|';
        text += std::to_string(n);
    }
    return text;
}

bool permutation_case(Shape s, bool with_mma, bool timing) {
    validate(s);
    if (s.targets < 2 || s.rows < 3 || (s.exact ? s.candidates != 3 : s.candidates < 4)) {
        throw std::invalid_argument("invalid maxT shape");
    }
    const unsigned vectors = s.candidates + s.targets;
    const unsigned cells = s.candidates * s.targets;
    const unsigned chunks = div_ceil(s.rows, kRowsPerChunk);
    const unsigned features = s.candidates * s.rows;
    std::vector<double> x(features), y(s.rows), bank(s.targets * s.rows);
    std::mt19937 rng(201);
    auto draw = [&] { return (static_cast<int>(rng() % 257U) - 128) / 127.; };
    for (auto& value : x) value = draw();
    for (unsigned i = 0; i < s.rows; ++i) {
        x[i] = 5;
        if (s.exact) x[s.rows + i] = i == 0 ? 1 : 0;
        x[2 * s.rows + i] = -x[s.rows + i];
        y[i] = s.exact ? (i < s.rows / 3 ? 1.0 : 0.0)
                       : draw() - 0.1 * x[s.rows + i] + 0.011 * x[3 * s.rows + i];
    }
    permutation_bank(y, s, bank.data());
    std::vector<long double> expected(cells);
    for (unsigned i = 0; i < cells; ++i) {
        expected[i] = pearson_oracle(x.data() + (i / s.targets) * s.rows,
                                     bank.data() + (i % s.targets) * s.rows, s.rows);
    }
    auto reference = host_hits(expected, s);
    if (s.exact) {
        // One-hot vs binary: |r| = |n*y[0] - k| / sqrt((n-1)*k*(n-k)).
        // k=floor(n/3), so only a one at row zero ties the observation.
        unsigned ties = 0;
        for (unsigned t = 1; t < s.targets; ++t) ties += bank[t * s.rows] == 1;
        reference = {s.targets - 1, ties, ties};
        if (!ties || ties == s.targets - 1) throw std::runtime_error("missing tie control");
    }

    DeviceBuffer<double> raw(vectors * s.rows), centered(vectors * s.rows), norms(vectors),
                         partials(cells * chunks), result(cells);
    DeviceBuffer<unsigned> counts(s.candidates);
    CUDA_CHECK(cudaMemcpy(raw.get(), x.data(), features * sizeof(double), cudaMemcpyHostToDevice));
    auto upload = [&] {
        CUDA_CHECK(cudaMemcpy(raw.get() + features, bank.data(),
                              bank.size() * sizeof(double), cudaMemcpyHostToDevice));
    };
    auto launch = [&](bool mma) {
        center_and_norm<<<vectors, kThreads>>>(raw.get(), s.rows, centered.get(), norms.get());
        CUDA_CHECK(cudaGetLastError());
        const auto* target = centered.get() + features;
        if (mma) {
            const unsigned tasks = chunks * div_ceil(s.candidates, 8) * div_ceil(s.targets, 8);
            dmma_partials<<<div_ceil(tasks, kThreads / kWarpSize), kThreads>>>(
                centered.get(), target, s, tasks, partials.get());
        } else {
            const unsigned tasks = chunks * cells;
            warp_products<<<div_ceil(tasks, kThreads / kWarpSize), kThreads>>>(
                centered.get(), target, s, tasks, partials.get());
        }
        CUDA_CHECK(cudaGetLastError());
        pearson_final<<<div_ceil(cells, kThreads), kThreads>>>(
            partials.get(), norms.get(), s, chunks, result.get());
        CUDA_CHECK(cudaGetLastError());
        fixed_max_t<<<1, kThreads>>>(result.get(), s, counts.get());
        CUDA_CHECK(cudaGetLastError());
    };

    const unsigned arms = with_mma ? 2 : 1;
    std::vector<unsigned> got(s.candidates), observed[2];
    auto read = [&] {
        CUDA_CHECK(cudaMemcpy(got.data(), counts.get(), got.size() * sizeof(unsigned),
                              cudaMemcpyDeviceToHost));
    };
    upload();
    long double errors[2]{};
    bool mismatch = false;
    for (unsigned mode = 0; mode < arms; ++mode) {
        launch(mode != 0);
        read();
        observed[mode] = got;
        std::vector<double> scores(cells);
        CUDA_CHECK(cudaMemcpy(scores.data(), result.get(), cells * sizeof(double),
                              cudaMemcpyDeviceToHost));
        for (unsigned i = 0; i < cells; ++i) {
            const auto delta = std::abs(scores[i] - expected[i]);
            if (!std::isfinite(scores[i]) || delta > 2e-12L) throw std::runtime_error("score drift");
            errors[mode] = std::max(errors[mode], delta);
        }
        if (host_hits(scores, s) != got) throw std::runtime_error("device maxT mismatch");
        mismatch |= reference != got;
    }
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::duration d) { return std::chrono::duration<double,std::milli>(d).count(); };
    Event start, stop;
    std::vector<double> pvalues(s.candidates);
    for (unsigned trial = 0; trial < (timing ? 12U : 1U); ++trial) {
        for (unsigned pos = 0; pos < arms; ++pos) {
            const unsigned mode = (trial + pos) % arms;
            const auto begin = Clock::now();
            permutation_bank(y, s, bank.data());
            const auto ready = Clock::now();
            upload();
            CUDA_CHECK(cudaEventRecord(start.get()));
            launch(mode != 0);
            CUDA_CHECK(cudaEventRecord(stop.get()));
            read();
            for (unsigned c = 0; c < s.candidates; ++c) pvalues[c] = (got[c] + 1.0) / s.targets;
            const auto end = Clock::now();
            CUDA_CHECK(cudaEventSynchronize(stop.get()));
            float device_ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&device_ms, start.get(), stop.get()));
            for (unsigned c = 0; c < s.candidates; ++c) {
                if (pvalues[c] != (observed[mode][c] + 1.0) / s.targets)
                    throw std::runtime_error("unstable p-value");
            }
            std::printf("%u,%u,%u,%s,%u,%u,%.9Le,%.9f,%.9f,%.9f,%s,%s\n",
                s.rows, s.candidates, s.targets - 1, mode ? "dmma" : "warp", trial, pos,
                errors[mode], ms(ready-begin), device_ms, ms(end-begin),
                counts_text(reference).c_str(), counts_text(got).c_str());
        }
    }
    return !mismatch;
}
