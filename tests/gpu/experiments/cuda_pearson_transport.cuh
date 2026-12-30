// Included inside the standalone driver's anonymous namespace.
// Every request completes before the host reads or reuses any output.
namespace delivery {
static_assert(sizeof(Result) == 160 && alignof(Result) >= 4);
enum Route : unsigned { Pageable, Pinned, Async, Graph, Mapped, Routes };
constexpr const char* kRoutes[] = {"pageable", "pinned", "async", "graph", "mapped"};
constexpr unsigned kArms = 3, kCells = kArms * Routes;

struct Fixed {
    Plan plan{};
    cudaGraphExec_t exec{};
};

struct Storage {
    Result* pinned = nullptr;
    Result* mapped = nullptr;
    Result* alias = nullptr;  // Borrows mapped's allocation. Never cudaFree this pointer.
    cudaStream_t capture{};
    cudaGraph_t building{};
    Fixed fixed[kCasesCount][kArms]{};

    Storage() = default;
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    static Result* allocate(unsigned flags) {
        void* p = nullptr;
        checked(cudaHostAlloc(&p, sizeof(Result), flags));
        return ::new (p) Result{};
    }

    void open(bool can_map) {
        pinned = allocate(cudaHostAllocDefault);
        if (can_map) {
            mapped = allocate(cudaHostAllocMapped);
            void* view = nullptr;
            checked(cudaHostGetDevicePointer(&view, mapped, 0));
            alias = static_cast<Result*>(view);
            require(alias, "missing mapped device alias");
        }
        checked(cudaStreamCreateWithFlags(&capture, cudaStreamNonBlocking));
    }

    void record(Work& work, unsigned index, Arm arm, Plan plan) {
        auto& f = fixed[index][arm];
        f.plan = plan;
        checked(cudaStreamBeginCapture(capture, cudaStreamCaptureModeThreadLocal));
        try {
            work.issue<false>(arm, kCases[index].draws, plan, work.output.data, capture);
            checked(cudaMemcpyAsync(pinned, work.output.data, sizeof(Result),
                                    cudaMemcpyDeviceToHost, capture));
        } catch (...) {
            cudaStreamEndCapture(capture, &building);
            throw;
        }
        checked(cudaStreamEndCapture(capture, &building));
        std::size_t nodes = 0;
        checked(cudaGraphGetNodes(building, nullptr, &nodes));
        require(nodes == 2, "expected one kernel and one copy");
        checked(cudaGraphInstantiate(&f.exec, building, 0));
        checked(cudaGraphDestroy(building));
        building = nullptr;
    }

    // Drain outstanding copies and kernels before releasing their targets,
    // including on failure between submission and the fence.
    cudaError_t close() noexcept {
        cudaError_t first = cudaDeviceSynchronize();
        const auto keep = [&](cudaError_t status) {
            if (first == cudaSuccess) first = status;
        };
        for (auto& row : fixed) {
            for (auto& f : row) {
                if (f.exec) keep(cudaGraphExecDestroy(f.exec));
                f.exec = nullptr;
            }
        }
        if (building) keep(cudaGraphDestroy(building));
        if (capture) keep(cudaStreamDestroy(capture));
        if (mapped) keep(cudaFreeHost(mapped));
        if (pinned) keep(cudaFreeHost(pinned));
        building = nullptr;
        capture = nullptr;
        mapped = alias = pinned = nullptr;
        return first;
    }

    ~Storage() {
        if (pinned) close();
    }
};

struct Row {
    unsigned index;
    Arm arm;
    Route route;
    int round;
    Answer out;
    long long plan_ns, request_ns;
};

// Otherwise a host compiler can legally defer p-value division until
// after the clock read. Use the same compiler boundary as the CPU control.
template<class T>
inline void observe(const T& value) {
#if defined(__GNUC__) && !defined(__CUDA_ARCH__)
    __asm__ __volatile__("" : : "m"(value) : "memory");
#else
    volatile T recorded = value;
    (void)recorded;
#endif
}

Row request(Work& work, Storage& s, const Supports& supports, unsigned index,
            Arm arm, Route route, int round) {
    const auto& c = kCases[index];
    const auto& fixed = s.fixed[index][arm];
    work.poison();
    Result page{};
    Result* dst = route == Pageable ? &page : route == Mapped ? s.mapped : s.pinned;
    std::memset(dst, 0xff, sizeof(Result));

    const auto begin = Clock::now();
    const Plan plan = prepare(arm, supports, c);
    observe(plan);
    const auto prepared = Clock::now();
    // Graph replays a by-value plan captured earlier. No node updates.
    if (route == Graph) {
        checked(cudaGraphLaunch(fixed.exec, nullptr));
    } else if (route == Mapped) {
        work.issue<false>(arm, c.draws, plan, s.alias, nullptr);
    } else {
        work.launch<false>(arm, c.draws, plan);
        if (route == Async) {
            checked(cudaMemcpyAsync(dst, work.output.data, sizeof(Result),
                                    cudaMemcpyDeviceToHost, nullptr));
        } else {
            checked(cudaMemcpy(dst, work.output.data, sizeof(Result), cudaMemcpyDeviceToHost));
        }
    }
    if (route == Async || route == Graph || route == Mapped) {
        checked(cudaStreamSynchronize(nullptr));
    }
    const auto out = answer(c, *dst);
    observe(out);
    const auto finish = Clock::now();

    compare(c, arm, plan, out);
    // Compare named fields, including deliberate NaN words, without padding.
    require(plan.width == fixed.plan.width && word(plan.q) == word(fixed.plan.q),
            "fixed shape or level drift");
    for (unsigned g = 0; g < kGroups; ++g) {
        require(plan.center[g] == fixed.plan.center[g] && plan.cuts[g] == fixed.plan.cuts[g] &&
                    word(plan.norm[g]) == word(fixed.plan.norm[g]), "fixed support plan drift");
    }
    return {index, arm, route, round, out, nanos(begin, prepared), nanos(begin, finish)};
}

void print(const Row& r) {
    std::printf("{\"case\":%u,\"arm\":\"%s\",\"route\":\"%s\",\"round\":%d,"
                "\"masks\":[%u,%u],\"hits\":%u,\"p\":\"%016llx\"",
                r.index, kNames[r.arm], kRoutes[r.route], r.round, r.out.masks[0],
                r.out.masks[1], r.out.count, r.out.p);
    if (r.round >= 0) {
        std::printf(",\"plan_ns\":%lld,\"request_ns\":%lld", r.plan_ns, r.request_ns);
    }
    std::puts("}");
}
}  // namespace delivery

void transport(Work& work, const Supports& supports, bool can_map) {
    using namespace delivery;
    Storage storage;
    storage.open(can_map);
    const unsigned routes = can_map ? Routes : Mapped;
    const unsigned cells = routes * kArms;
    std::printf("{\"transport\":1,\"can_map\":%s,\"bytes\":%zu}\n",
                can_map ? "true" : "false", sizeof(Result));
    for (unsigned i = 0; i < kCasesCount; ++i) {
        for (Arm arm : {Cell, Group, Cut}) {
            storage.record(work, i, arm, prepare(arm, supports, kCases[i]));
            for (unsigned r = 0; r < routes; ++r) {
                print(request(work, storage, supports, i, arm, Route(r), -1));
            }
        }
    }

    // Rotate the alternating sequence 0,1,N-1,2,N-2,... and its reversal.
    // Each cell appears twice per position in each shape. Buffer all timings.
    std::array<Row, 4 * kCells * kCells> rows;
    unsigned next = 0;
    for (unsigned i = 0; i < 2; ++i) {
        for (unsigned r = 0; r < 2 * cells; ++r) {
            for (unsigned j = 0; j < cells; ++j) {
                const unsigned pos = r % 2 ? cells - 1 - j : j;
                const unsigned step = pos % 2 ? (pos + 1) / 2 : cells - pos / 2;
                const unsigned id = (step + r / 2) % cells;
                rows[next++] = request(work, storage, supports, i, Arm(id % kArms),
                                       Route(id / kArms), int(r));
            }
        }
    }
    checked(storage.close());
    for (unsigned i = 0; i < next; ++i) print(rows[i]);
}
