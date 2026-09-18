/*
 * gemm_cublas.cu: cuBLAS reference for the hand-written CUDA kernels.
 *
 * Same problem as gemm_cuda.cu (A = 2.0, B = 3.0, every element of C must be
 * 6n), same CSV rows (kernel-only and end-to-end per trial), but the multiply
 * is the library call: cublasDgemm in double precision, cublasSgemm in single.
 * The single-precision run shows the card's FP64:FP32 rate from the library's
 * side (1:32 on the T4, 1:2 on the P100); the report's comparisons stay in double.
 *
 * cuBLAS is column-major. A row-major C = A B is the column-major C^T = B^T A^T,
 * so the call passes B first and A second with the plain row-major buffers.
 *
 * One untimed call precedes the trials: cuBLAS loads its kernels lazily and
 * the first call would otherwise charge that to trial 0.
 *
 * Usage:
 *     ./gemm_cublas <n> <fp64|fp32> [trials]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(stmt) do {                                                 \
    cudaError_t e = (stmt);                                                   \
    if (e != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error %s:%d: %s\n",                             \
                __FILE__, __LINE__, cudaGetErrorString(e));                   \
        exit(EXIT_FAILURE);                                                   \
    }                                                                         \
} while (0)

#define CUBLAS_CHECK(stmt) do {                                               \
    cublasStatus_t s = (stmt);                                                \
    if (s != CUBLAS_STATUS_SUCCESS) {                                         \
        fprintf(stderr, "cuBLAS error %s:%d: status %d\n", __FILE__, __LINE__, (int)s); \
        exit(EXIT_FAILURE);                                                   \
    }                                                                         \
} while (0)

static double host_wtime(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}
static double gflops(int n, double s) { return 2.0 * (double)n * n * n / s / 1e9; }

template <typename T>
static int check(const T *C, int n) {
    const double expect = 6.0 * n;
    const double tol = (sizeof(T) == 8) ? 0.0 : 1e-3 * expect;
    for (size_t i = 0; i < (size_t)n * n; ++i) {
        if (fabs((double)C[i] - expect) > tol) {
            fprintf(stderr, "FAIL C[%zu]=%.9g (expected %.9g)\n", i, (double)C[i], expect);
            return 1;
        }
    }
    return 0;
}

static void gemm(cublasHandle_t h, int n, const double *dA, const double *dB, double *dC) {
    const double one = 1.0, zero = 0.0;
    CUBLAS_CHECK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dB, n, dA, n, &zero, dC, n));
}
static void gemm(cublasHandle_t h, int n, const float *dA, const float *dB, float *dC) {
    const float one = 1.0f, zero = 0.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dB, n, dA, n, &zero, dC, n));
}

template <typename T>
static int run(int n, int trials, const char *kname) {
    size_t bytes = (size_t)n * n * sizeof(T);
    T *hA = (T*)malloc(bytes), *hB = (T*)malloc(bytes), *hC = (T*)malloc(bytes);
    if (!hA || !hB || !hC) { fprintf(stderr, "host allocation failed\n"); return EXIT_FAILURE; }
    for (size_t i = 0; i < (size_t)n * n; ++i) { hA[i] = (T)2.0; hB[i] = (T)3.0; hC[i] = (T)0.0; }

    T *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    /* untimed warm-up: library initialisation and the first kernel load */
    CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
    gemm(handle, n, dA, dB, dC);
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes\n");

    int all_ok = 1;
    for (int t = 0; t < trials; ++t) {
        memset(hC, 0, bytes);
        CUDA_CHECK(cudaMemset(dC, 0, bytes));
        cudaEvent_t k0, k1;
        CUDA_CHECK(cudaEventCreate(&k0)); CUDA_CHECK(cudaEventCreate(&k1));

        double e2e_t0 = host_wtime();
        CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(k0));
        gemm(handle, n, dA, dB, dC);
        CUDA_CHECK(cudaEventRecord(k1));
        CUDA_CHECK(cudaEventSynchronize(k1));
        float kernel_ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k0, k1));
        CUDA_CHECK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));
        double e2e_s = host_wtime() - e2e_t0;
        double kernel_s = kernel_ms / 1000.0;

        int ok = 1;
        if (t == 0) ok = (check(hC, n) == 0);
        if (!ok) all_ok = 0;

        char notes_k[160], notes_e[160];
        snprintf(notes_k, sizeof(notes_k),
                 "block=0;t_kernel=%.4f;t_e2e=%.4f;timing=kernel;warmup=1", kernel_s, e2e_s);
        snprintf(notes_e, sizeof(notes_e),
                 "block=0;t_kernel=%.4f;t_e2e=%.4f;timing=e2e;warmup=1", kernel_s, e2e_s);
        printf("cuda,%s,%d,%d,%d,%.6f,%.3f,%d,\"%s\"\n", kname, n, 0, t, kernel_s, gflops(n, kernel_s), ok, notes_k);
        printf("cuda,%s,%d,%d,%d,%.6f,%.3f,%d,\"%s\"\n", kname, n, 0, t, e2e_s, gflops(n, e2e_s), ok, notes_e);
        fflush(stdout);
        cudaEventDestroy(k0); cudaEventDestroy(k1);
    }

    cublasDestroy(handle);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(hA); free(hB); free(hC);
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **argv) {
    int n = (argc >= 2) ? atoi(argv[1]) : 2000;
    const char *prec = (argc >= 3) ? argv[2] : "fp64";
    int trials = (argc >= 4) ? atoi(argv[3]) : 3;
    if (n <= 0 || trials <= 0 || (strcmp(prec, "fp64") && strcmp(prec, "fp32"))) {
        fprintf(stderr, "usage: %s <n> <fp64|fp32> [trials]\n", argv[0]);
        return EXIT_FAILURE;
    }
    int dev = 0; cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    fprintf(stderr, "# GPU: %s  CC %d.%d  SMs %d  VRAM %.2f GB\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / 1.0e9);
    if (!strcmp(prec, "fp64")) return run<double>(n, trials, "cublas-fp64");
    return run<float>(n, trials, "cublas-fp32");
}
