#include <cstdio>
#include <cuda_runtime.h>

// FP32 cores per SM, indexed by compute capability (major*10 + minor).
static int coresPerSM(int major, int minor) {
    switch (major * 10 + minor) {
        case 30: case 32: case 35: case 37: return 192;
        case 50: case 52: case 53:          return 128;
        case 60:                            return  64;
        case 61: case 62:                   return 128;
        case 70: case 72: case 75:          return  64;
        case 80:                            return  64;
        case 86: case 87: case 89:          return 128;
        case 90:                            return 128;
        default:                            return  64;
    }
}

// FP64 throughput as a fraction of FP32 throughput.
// Turing (7.5) issues one FP64 operation per 32 FP32 operations.
static double fp64Ratio(int major, int minor) {
    switch (major * 10 + minor) {
        case 60: case 70: case 80: case 90: return 1.0 /  2.0;
        case 75:                            return 1.0 / 32.0;
        case 86: case 89:                   return 1.0 / 64.0;
        default:                            return 1.0 / 32.0;
    }
}

int main() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        printf("cudaGetDeviceCount failed: %s\n", cudaGetErrorString(err));
        return 1;
    }

    int rt = 0, dv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&dv);
    printf("CUDA devices     : %d\n", count);
    printf("Driver version   : %d.%d\n", dv / 1000, (dv % 100) / 10);
    printf("Runtime version  : %d.%d\n\n", rt / 1000, (rt % 100) / 10);

    for (int d = 0; d < count; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);

        const int    cores = coresPerSM(p.major, p.minor) * p.multiProcessorCount;
        const double ghz   = p.clockRate / 1.0e6;
        const double fp32  = 2.0 * cores * ghz;
        const double fp64  = fp32 * fp64Ratio(p.major, p.minor);
        const double bw    = 2.0 * (p.memoryClockRate / 1.0e6) * (p.memoryBusWidth / 8.0);

        printf("Device %d: %s\n", d, p.name);
        printf("  Compute capability        : %d.%d\n", p.major, p.minor);
        printf("  Multiprocessors (SMs)     : %d\n", p.multiProcessorCount);
        printf("  FP32 cores per SM         : %d\n", coresPerSM(p.major, p.minor));
        printf("  FP32 cores total          : %d\n", cores);
        printf("  Warp size                 : %d\n", p.warpSize);
        printf("  Max threads per block     : %d\n", p.maxThreadsPerBlock);
        printf("  Max threads per SM        : %d\n", p.maxThreadsPerMultiProcessor);
        printf("  Max warps per SM          : %d\n", p.maxThreadsPerMultiProcessor / p.warpSize);
        printf("  Registers per block       : %d\n", p.regsPerBlock);
        printf("  Shared memory per block   : %.0f KB\n", p.sharedMemPerBlock / 1024.0);
        printf("  Shared memory per SM      : %.0f KB\n", p.sharedMemPerMultiprocessor / 1024.0);
        printf("  L2 cache                  : %.0f KB\n", p.l2CacheSize / 1024.0);
        printf("  Global memory             : %.2f GB\n", p.totalGlobalMem / 1073741824.0);
        printf("  GPU clock (boost)         : %.0f MHz\n", p.clockRate / 1000.0);
        printf("  Memory clock              : %.0f MHz\n", p.memoryClockRate / 1000.0);
        printf("  Memory bus width          : %d bit\n", p.memoryBusWidth);
        printf("  ECC enabled               : %s\n", p.ECCEnabled ? "yes" : "no");
        printf("  Concurrent kernels        : %s\n", p.concurrentKernels ? "yes" : "no");
        printf("  Async copy engines        : %d\n", p.asyncEngineCount);
        printf("\n  Derived peaks (used by the roofline model in section 8):\n");
        printf("  Peak FP32                 : %.1f GFLOP/s\n", fp32);
        printf("  Peak FP64                 : %.1f GFLOP/s\n", fp64);
        printf("  Peak memory bandwidth     : %.1f GB/s\n", bw);
        printf("  Ridge point (FP64)        : %.3f FLOP/byte\n", fp64 / bw);
    }
    return 0;
}
