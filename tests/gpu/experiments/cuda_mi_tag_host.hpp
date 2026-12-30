// Shared facilities for standalone CUDA tag experiments.
#pragma once
#include "cuda_mi_tags.hpp"
#include "../../../src/cuda/kernels.cuh"

#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace tag_study {
inline void check(bool valid, const char* why) {
    if (!valid) throw std::runtime_error(why);
}
inline void cu(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template<class T>
struct Buffer {
    T* p = nullptr;
    const std::size_t n;
    explicit Buffer(std::size_t count) : n(count) {
        check(n && n <= (std::size_t{1} << 26) / sizeof(T), "allocation outside study");
        cu(cudaMalloc(&p, bytes()));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (p) (void)cudaFree(p); }
    void release() {
        T* base = p;
        p = nullptr;
        cu(cudaFree(base));
    }
    std::size_t bytes() const { return n * sizeof(T); }
    void put(const std::vector<T>& data) const {
        check(data.size() == n, "upload size");
        cu(cudaMemcpy(p, data.data(), bytes(), cudaMemcpyHostToDevice));
    }
    void get(std::vector<T>& data) const {
        check(data.size() == n, "download size");
        cu(cudaMemcpy(data.data(), p, bytes(), cudaMemcpyDeviceToHost));
    }
    void fill(int byte) const { cu(cudaMemset(p, byte, bytes())); }
};

inline auto device() {
    int id = -1, driver = 0, runtime = 0;
    cudaDeviceProp prop{};
    cu(cudaGetDevice(&id));
    cu(cudaGetDeviceProperties(&prop, id));
    cu(cudaDriverGetVersion(&driver));
    cu(cudaRuntimeGetVersion(&runtime));
    const auto policy = gafime_cuda_v1::cuda_kernel_launch_policy_for_device(
        prop.major, prop.maxThreadsPerBlock);
    check(policy.threads_per_block == threads && prop.warpSize == 32 &&
          prop.maxThreadsPerBlock >= int(threads) &&
          prop.sharedMemPerBlock >= 40960 &&
          prop.maxGridSize[1] >= int(max_draws) && prop.maxGridSize[0] >= int(max_count+max_draws),
          "unsupported CUDA device");
    std::size_t available, total;
    cu(cudaMemGetInfo(&available, &total));
    check(available >= 512u * 1024u * 1024u, "insufficient free VRAM");
    std::cout << "{\"cuda\":" << std::quoted(prop.name) << ",\"device\":" << id
              << ",\"sm\":" << prop.major*10+prop.minor
              << ",\"multiprocessors\":" << prop.multiProcessorCount
              << ",\"driver\":" << driver << ",\"runtime\":" << runtime
              << ",\"toolkit\":" << CUDART_VERSION << "}\n";
    return policy;
}
}  // namespace tag_study
