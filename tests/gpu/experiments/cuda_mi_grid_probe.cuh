// Included inside the standalone timing fixture, never a product dispatch.
struct GridRoute {
    unsigned shards;
    Counter counter = Counter::direct;
};

void grid_trial(unsigned arity, unsigned zero_percent, bool reverse, bool check_only, bool compare_match,
                bool profile_only) {
    constexpr unsigned bins = 64, columns = 32;
    constexpr unsigned repeats = 8;
    const unsigned rows = check_only ? 4099 : 65536;
    const unsigned shortlist = check_only ? 4 : 24;
    std::vector<uint32_t> indices;
    if (arity == 1) {
        for (unsigned a = 0; a < columns; ++a) indices.push_back(a);
    } else {
        for (unsigned a = 0; a < shortlist; ++a) {
            for (unsigned b = a + 1; b < shortlist; ++b) {
                indices.push_back(a);
                indices.push_back(b);
            }
        }
    }
    const unsigned candidates = static_cast<unsigned>(indices.size()) / arity;
    // Retain the original split sweep and its output schema. In the matched
    // experiment, also test the unsharded five-kernel control with all three counters.
    std::vector<GridRoute> routes;
    if (compare_match) {
        const unsigned selected = arity == 1 ? 9 : 4;
        routes = {{0}, {1}, {1, Counter::match}, {1, Counter::first},
                  {selected}, {selected, Counter::match}, {selected, Counter::first}};
    } else if (arity == 1) {
        routes = {{0}, {1}, {2}, {3}, {4}, {8}, {9}, {16}};
    } else {
        routes = {{0}, {1}, {2}, {3}, {4}, {5}};
    }

    int device = 0;
    cudaDeviceProp info{};
    checked(cudaGetDevice(&device), "device");
    checked(cudaGetDeviceProperties(&info, device), "device properties");
    const auto policy = gafime_cuda_v1::cuda_kernel_launch_policy_for_device(
        info.major, info.maxThreadsPerBlock);
    const auto* kernels = gafime_cuda_v1::cuda_precision_kernel_set(GAFIME_PRECISION_MIXED);
    require(policy.threads_per_block == kScoreThreads && kernels && kernels->mutual_info &&
                kernels->storage_bytes == sizeof(float) && kernels->result_bytes == sizeof(double),
            "missing mixed 256-lane MI control");

    require(!compare_match || info.major >= 7, "warp match requires SM70 or newer");
    const float threshold = float(zero_percent) / 100.0F;
    uint32_t seed = 201;
    const auto next = [&seed]() {
        seed = seed * 1'664'525U + 1'013'904'223U;
        return float(seed >> 8) / 16'777'216.0F;
    };
    std::vector<float> data(size_t(rows) * columns), means(columns), target(rows);
    for (unsigned col = 0; col < columns; ++col) {
        double sum = 0;
        for (unsigned row = 0; row < rows; ++row) {
            const float value = next();
            const float x = value < threshold ? 0.0F : value;
            data[size_t(col) * rows + row] = x;
            sum += x;
        }
        means[col] = float(sum / rows);
    }
    const auto signal = [&](unsigned c, unsigned row) {
        if (arity == 1) return data[size_t(c) * rows + row];
        const unsigned a = indices[2 * c], b = indices[2 * c + 1];
        const float left = data[size_t(a) * rows + row] - means[a];
        const float right = data[size_t(b) * rows + row] - means[b];
        return left * right;
    };
    for (unsigned row = 0; row < rows; ++row) {
        target[row] = row % 11 == 0 ? signal(1, row) : signal(0, row);
    }
    if (check_only) {
        // Keep the supplied means fixed. Missing pairs must not widen a range.
        data[11] = NAN;
        target[11] = 42.0F;
        data[101] = 100.0F;
        target[101] = INFINITY;
    }
    DeviceArray<float> x(data.size()), center(columns), y(rows);
    DeviceArray<uint32_t> cols(indices.size());
    DeviceArray<double> output(candidates);
    StreamedScore<bins, float, double> split({rows, candidates, routes.back().shards});
    Stream stream;
    const auto upload = [&](auto& buffer, const auto& values) {
        checked(cudaMemcpyAsync(buffer.get(), values.data(), buffer.bytes(),
                                cudaMemcpyHostToDevice, stream.stream), "grid input upload");
    };
    upload(x, data);
    upload(center, means);
    upload(y, target);
    upload(cols, indices);

    const auto run = [&](GridRoute route) {
        const auto enqueue = [&](auto input) {
            if (route.counter == Counter::match) {
                split.enqueue<Counter::match>(input, y.get(), output.get(), stream.stream, route.shards);
            } else if (route.counter == Counter::first) {
                split.enqueue<Counter::first>(input, y.get(), output.get(), stream.stream, route.shards);
            } else {
                split.enqueue(input, y.get(), output.get(), stream.stream, route.shards);
            }
        };
        if (route.shards == 0) {
            checked(kernels->mutual_info(x.get(), y.get(), center.get(), cols.get(), rows, arity,
                    0, candidates, 1, 0, bins, output.get(), policy, stream.stream), "native grid MI");
        } else if (arity == 1) {
            enqueue(x.get());
        } else {
            enqueue(CenteredPairs{x.get(), center.get(), cols.get()});
        }
    };
    std::vector<Measurements<bins, float, double>> oracle(candidates);
    std::vector<float> values(rows);
    uint64_t distinct_warp_cells = 0, finite_pairs = 0;
    for (unsigned c = 0; c < candidates; ++c) {
        for (unsigned row = 0; row < rows; ++row) values[row] = signal(c, row);
        oracle[c].joint = host_histogram<bins>(values, target, oracle[c].range,
                                                compare_match ? &distinct_warp_cells : nullptr);
        finite_pairs += oracle[c].range.count;
    }

    std::vector<double> scores(candidates);
    for (auto route : routes) {
        checked(cudaMemsetAsync(output.get(), 0xff, output.bytes(), stream.stream), "poison scores");
        run(route);
        checked(cudaStreamSynchronize(stream.stream), "finish precheck");
        checked(cudaMemcpy(scores.data(), output.get(), output.bytes(), cudaMemcpyDeviceToHost),
                "read grid scores");
        require(scores[0] > 0.01, "grid signal lost");
        for (unsigned c = 0; c < candidates; ++c) {
            require(std::isfinite(scores[c]), "nonfinite grid result");
            if (route.shards == 0) {
                oracle[c].score = scores[c];
                continue;
            }
            Measurements<bins, float, double> measured;
            split.read_pair(c, measured);
            const auto& r = oracle[c].range;
            const auto& s = measured.range;
            require(r.count == s.count && r.min_x == s.min_x && r.max_x == s.max_x &&
                        r.min_y == s.min_y && r.max_y == s.max_y, "grid range disagreement");
            require(measured.joint == oracle[c].joint, "grid count disagreement");
            require(std::abs(scores[c] - oracle[c].score) <= 2e-13, "grid score disagreement");
        }
    }
    if (check_only || profile_only) return;

    Event start, stop;
    const unsigned width = static_cast<unsigned>(routes.size());
    for (unsigned sample = 0; sample < 2 * width; ++sample) {
        for (unsigned pos = 0; pos < width; ++pos) {
            const unsigned slot = (sample + pos) % width;
            const auto route = routes[reverse ? width - 1 - slot : slot];
            run(route);
            checked(cudaStreamSynchronize(stream.stream), "finish grid warmup");
            const auto wall = std::chrono::steady_clock::now();
            checked(cudaEventRecord(start.event, stream.stream), "start grid interval");
            for (unsigned rep = 0; rep < repeats; ++rep) run(route);
            checked(cudaEventRecord(stop.event, stream.stream), "stop grid interval");
            checked(cudaEventSynchronize(stop.event), "finish grid interval");
            const auto elapsed = std::chrono::steady_clock::now() - wall;
            float ms = 0;
            checked(cudaEventElapsedTime(&ms, start.event, stop.event), "grid duration");
            const char* order = reverse ? "reverse" : "forward";
            if (compare_match) {
                const char* method = route.shards == 0 ? "native" :
                    route.counter == Counter::match ? "match" :
                    route.counter == Counter::first ? "first" : "direct";
                std::printf("%s,%u,%u,%u,%u,%u,%u,%u,%u,%s,%llu,%llu,", order, zero_percent,
                    rows, bins, arity, candidates, sample, pos, route.shards, method,
                    static_cast<unsigned long long>(finite_pairs),
                    static_cast<unsigned long long>(distinct_warp_cells));
            } else {
                std::printf("%s,%s,%u,%u,%u,%u,%u,%u,%u,", order,
                    zero_percent ? "sparse" : "uniform", rows, bins, arity, candidates,
                    sample, pos, route.shards);
            }
            std::printf("%zu,%.6f,%.6f\n", split.scratch_bytes(), ms * 1000.0 / repeats,
                        std::chrono::duration<double, std::micro>(elapsed).count() / repeats);
        }
    }
}

void benchmark_grid(std::string_view mode) {
    bool rejected = false;
    try {
        StreamedScore<64, float, double> too_large({65536, 276, 6});
    } catch (const std::runtime_error& error) {
        rejected = std::string_view(error.what()) == "64-bin experiment exceeds total workspace cap";
    }
    require(rejected, "over-budget grid accepted");
    const bool check_only = mode == "check-grid" || mode == "check-match";
    const bool compare_match = mode.find("match") != std::string_view::npos;
    const bool reverse = mode.ends_with("reverse");
    const bool profile_only = mode == "profile-match";
    if (!check_only && compare_match && !profile_only) {
        std::puts("order,zero_percent,rows,bins,arity,candidates,sample,position,shards_or_native0,"
                  "counter,finite_pairs,distinct_warp_cells,reserved_split_bytes,event_us,wall_us");
    } else if (!check_only && !profile_only) {
        std::puts("order,distribution,rows,bins,arity,candidates,sample,position,shards_or_native0,"
                  "reserved_split_bytes,event_us,wall_us");
    }
    for (const unsigned arity : {1U, 2U}) {
        for (const unsigned zeros : {0U, 50U, 75U, 90U, 98U}) {
            if (!compare_match && zeros != 0 && zeros != 90) continue;
            grid_trial(arity, zeros, reverse, check_only, compare_match, profile_only);
        }
    }
}
