// Included by the standalone compact CUDA MI timing fixture.
void benchmark_compact_routes(Shape shape, bool skew, bool reverse) {
    constexpr std::array names{"scalar", "bmma", "xor_bmma", "xor_popc", "striped", "grouped"};
    static_assert(names.size() == kCompactModes.size());
    constexpr unsigned iterations = 8;
    const auto [rows, candidates, shards] = admit_compact_shape(shape);
    auto x = make_mi_features<float>(shape);
    if (skew) {
        // Heavy ties in the candidate domain. Retain a rare positive
        // class (plus the same deterministic label flips as the control).
        for (auto& v : x) if (v < 0.9375F) v = 0;
    }
    const auto y = make_mi_target(shape, x);
    CompactFeatures<float> features(shape, x.size());
    CompactTarget<float> target(rows);
    CompactMi<float, double> compact(shape);
    DeviceArray<double> output(candidates);
    Stream stream;
    features.acquire(x, stream.stream);
    target.acquire(y, stream.stream);
    checked(cudaStreamSynchronize(stream.stream), "finish comparison upload");
    const auto prep_start = std::chrono::steady_clock::now();
    require(target.prepare(stream.stream) && compact.can_score(features, target) && compact.bmma_available(),
            "ablation requires a finite two-bin target and a BMMA-capable loaded image");
    const auto prep_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - prep_start).count();

    using Joint = std::array<uint64_t, kCompactBins * kCompactBins>;
    std::vector<Joint> expected(candidates);
    std::vector<double> references(candidates), scores(candidates);
    for (unsigned col = 0; col < candidates; ++col) {
        const auto begin = x.begin() + size_t(col) * rows;
        const std::vector<float> signal(begin, begin + rows);
        Range<float> range{};
        expected[col] = host_histogram<kCompactBins>(signal, y, range);
        references[col] = native_score<kCompactBins, float, double>(signal, y, GAFIME_PRECISION_MIXED);
    }
    // The skewed threshold has about 1/16 positives before flipping labels,
    // so its expected signal is about 0.229 bits versus 0.784 when balanced.
    require(references.front() > (skew ? 0.20 : 0.70), "ablation lost its signal");
    for (const bool reuse : {false, true}) {
        for (const auto mode : kCompactModes) {
            compact.enqueue(mode, features, target, output.get(), stream.stream, reuse);
            checked(cudaStreamSynchronize(stream.stream), "ablation warmup");
            checked(cudaMemcpy(scores.data(), output.get(), output.bytes(), cudaMemcpyDeviceToHost),
                    "ablation precheck");
            for (unsigned col = 0; col < candidates; ++col) {
                Joint actual{};
                compact.read_joint(col, actual);
                require(actual == expected[col], "ablation histogram differs from host oracle");
                require(std::isfinite(scores[col]) && std::abs(scores[col] - references[col]) <= 2e-13,
                        "ablation score differs from ordinary ABI");
            }
        }
    }

    Event start, stop;
    constexpr std::array scopes{"count", "score", "reuse"};
    for (unsigned order = 0; order < scopes.size(); ++order) {
        const auto scope = reverse ? scopes.size() - 1 - order : order;
        for (unsigned sample = 0; sample < names.size(); ++sample) {
            for (unsigned pos = 0; pos < names.size(); ++pos) {
                const unsigned rotated = (sample + pos) % names.size();
                const unsigned route = reverse ? names.size() - 1 - rotated : rotated;
                const auto wall = std::chrono::steady_clock::now();
                checked(cudaEventRecord(start.event, stream.stream), "start ablation");
                for (unsigned i = 0; i < iterations; ++i) {
                    // All calls share the same immutable input and stream.
                    // Warmup computed the ranges used by the count-only trial.
                    const auto mode = kCompactModes[route];
                    if (scope == 0) compact.count(mode, features, target, stream.stream);
                    else compact.enqueue(mode, features, target, output.get(), stream.stream, scope == 2);
                }
                checked(cudaEventRecord(stop.event, stream.stream), "end ablation");
                checked(cudaEventSynchronize(stop.event), "finish ablation");
                const double wall_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - wall).count();
                float event_ms = 0;
                checked(cudaEventElapsedTime(&event_ms, start.event, stop.event), "ablation duration");
                std::printf("%s,%s,%u,%u,%u,%s,%u,%u,%s,%u,%.9f,%.9f,%.9f,%zu,%zu\n",
                    reverse ? "reverse" : "forward", skew ? "skew" : "uniform", rows, candidates, shards,
                    scopes[scope], sample, pos, names[route], iterations,
                    event_ms / iterations, wall_ms / iterations, prep_ms, target.mask_bytes(), compact.scratch_bytes());
            }
        }
    }
}

void benchmark_compact_ablation(bool reverse) {
    int device = 0;
    cudaDeviceProp info{};
    checked(cudaGetDevice(&device), "ablation device");
    checked(cudaGetDeviceProperties(&info, device), "ablation properties");
    const auto policy = gafime_cuda_v1::cuda_kernel_launch_policy_for_device(info.major, info.maxThreadsPerBlock);
    require(info.warpSize == kWarp && policy.threads_per_block == kScoreThreads,
            "ablation requires 32-lane warps and a 256-lane native MI finalizer");
    std::puts("process,input,rows,candidates,shards,scope,sample,position,route,iterations,"
              "event_ms,wall_ms,target_prep_ms,mask_bytes,scratch_bytes");
    for (const bool skew : {false, true}) {
        benchmark_compact_routes({1'048'583, 8, 4}, skew, reverse);
        benchmark_compact_routes({131'083, 1, 64}, skew, reverse);
        benchmark_compact_routes({1'048'583, 8, 64}, skew, reverse);
    }
}
