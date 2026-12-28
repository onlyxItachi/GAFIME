// Standalone host HIP probe. Run fresh with no args (managed), then --device.
// g++ -std=c++20 -O2 -Wall -Wextra -pthread -D__HIP_PLATFORM_AMD__ -isystem "$HIP/include" tests/gpu/experiments/rocm_graph_control.cpp -L"$HIP/lib" -lamdhip64 -o control
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static void check(hipError_t err, const char* op) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", op, hipGetErrorName(err));
        std::exit(1);
    }
}
#define HIP(op) check((op), #op)
static void require(bool ok, const char* op) {
    if (!ok) { std::fprintf(stderr, "%s\n", op); std::exit(1); }
}
static bool busy(hipError_t q) {
    if (q != hipErrorNotReady) check(q, "query");
    return q == hipErrorNotReady;
}

// No HIP calls or waits on other tasks inside a HIP callback.
static std::atomic<bool> delay_over;
static void delay(void*) {
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    delay_over.store(true);
}

int main(int argc, char** argv) {
    const bool managed = argc == 1;
    require(managed || (argc == 2 && !std::strcmp(argv[1], "--device")), "usage: control [--device]");
    HIP(hipSetDevice(0));
    hipDeviceProp_t p{};
    int driver{}, runtime{};
    HIP(hipGetDeviceProperties(&p, 0));
    HIP(hipDriverGetVersion(&driver));
    HIP(hipRuntimeGetVersion(&runtime));
    std::printf("%s %s integrated=%d managed=%d concurrent=%d driver=%d runtime=%d mode=%s\n",
        p.name, p.gcnArchName, p.integrated, p.managedMemory, p.concurrentManagedAccess,
        driver, runtime, managed ? "managed" : "device");
    constexpr size_t bytes = 256 * 1024;
    std::vector<unsigned char> host(bytes);
    void* buf{};
    HIP(managed ? hipMallocManaged(&buf, bytes) : hipMalloc(&buf, bytes));
    auto seed = [&] {
        std::fill(host.begin(), host.end(), 0x55);
        if (managed) std::memcpy(buf, host.data(), bytes);
        else HIP(hipMemcpy(buf, host.data(), bytes, hipMemcpyHostToDevice));
        HIP(hipDeviceSynchronize());
    };
    auto verify = [&](unsigned char value) {
        // Always drain before reading or reusing the storage, even for rejected captures.
        HIP(hipDeviceSynchronize());
        if (managed) std::memcpy(host.data(), buf, bytes);
        else HIP(hipMemcpy(host.data(), buf, bytes, hipMemcpyDeviceToHost));
        require(std::all_of(host.begin(), host.end(), [=](auto b) { return b == value; }),
                "wrong sentinel after drain");
    };
    seed();
    hipStream_t s{};
    HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    auto capture = [&](int value) {
        hipGraph_t g{};
        HIP(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
        HIP(hipMemsetAsync(buf, value, bytes, s));
        HIP(hipGetLastError());
        HIP(hipStreamEndCapture(s, &g));
        size_t count{};
        HIP(hipGraphGetNodes(g, nullptr, &count));
        require(count > 0, "empty capture");
        return g;
    };
    auto replay = [&](unsigned char value) {
        auto g = capture(value);
        hipGraphExec_t e{};
        HIP(hipGraphInstantiate(&e, g, nullptr, nullptr, 0));
        HIP(hipGraphLaunch(e, s));
        HIP(hipStreamSynchronize(s));
        verify(value);
        HIP(hipGraphExecDestroy(e));
        HIP(hipGraphDestroy(g));
    };

    // Mirror graph success -> managed upload -> partial capture discarded before launch.
    // Keep the first null-stream query after the discard, as in rocm_partial_grid.
    replay(0x11);
    auto trial = [&](const char* name, int n, auto submit, unsigned char expected) {
        int null_busy = 0, private_busy = 0;
        for (int i = 0; i < n; ++i) {
            seed();
            submit();
            const auto q0 = hipStreamQuery(nullptr);
            const auto qs = hipStreamQuery(s);
            verify(expected);
            null_busy += busy(q0);
            private_busy += busy(qs);
            hipStreamCaptureStatus state{};
            HIP(hipStreamIsCapturing(s, &state));
            require(state == hipStreamCaptureStatusNone, "capture still active");
            (void)hipGetLastError(); // clear benign query status before another capture
        }
        std::printf("%s n=%d null_not_ready=%d private_not_ready=%d drained_bytes=0x%02x\n",
                    name, n, null_busy, private_busy, unsigned(expected));
    };
    auto discard = [&] { HIP(hipGraphDestroy(capture(0x33))); };
    trial("first-discard", 1, discard, 0x55);
    replay(0x22);
    trial("seed+device-sync", 16, [] {}, 0x55);
    trial("discard", 16, discard, 0x55);
    trial("default-write+device-sync", 16, [&] {
        HIP(hipMemsetAsync(buf, 0x44, bytes, nullptr));
        HIP(hipDeviceSynchronize());
    }, 0x44);

    // A real outstanding write on each queue. A recorded event follows the write.
    // If the callback has already finished at observation, return inconclusive.
    bool conclusive = true;
    for (int priv = 0; priv < 2; ++priv) {
        hipStream_t stream = priv ? s : nullptr;
        hipEvent_t done{};
        HIP(hipEventCreateWithFlags(&done, hipEventDisableTiming));
        seed();
        delay_over.store(false);
        HIP(hipLaunchHostFunc(stream, delay, nullptr));
        HIP(hipMemsetAsync(buf, 0x66, bytes, stream));
        HIP(hipEventRecord(done, stream));
        const auto q0 = hipStreamQuery(nullptr);
        const auto qs = hipStreamQuery(s);
        const auto qe = hipEventQuery(done);
        const bool held = !delay_over.load();
        verify(0x66);
        HIP(hipEventQuery(done));
        HIP(hipEventDestroy(done));
        std::printf("pending-%s delay_active=%d null_not_ready=%d private_not_ready=%d event_not_ready=%d drained_bytes=0x66\n",
                    priv ? "private" : "default", int(held), int(busy(q0)), int(busy(qs)), int(busy(qe)));
        conclusive &= held && busy(qe);
        (void)hipGetLastError();
    }
    HIP(hipStreamDestroy(s));
    HIP(hipFree(buf));
    std::puts(conclusive ? "sentinels and pending controls verified" : "pending control inconclusive");
    return conclusive ? 0 : 2;
}
