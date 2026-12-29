#include "precision_kernels.cuh"
extern "C" __attribute__((visibility("default")))
const gafime_cuda_v1::CudaPrecisionKernelSet* dense_kernel_set(unsigned profile){
    return gafime_cuda_v1::cuda_precision_kernel_set(static_cast<GafimePrecisionProfile>(profile));
}
