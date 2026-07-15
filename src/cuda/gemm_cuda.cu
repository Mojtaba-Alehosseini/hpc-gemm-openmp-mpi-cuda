/*
 * gemm_cuda.cu: Phase 4 CUDA variants.
 *
 * Two kernels:
 *   1. gemm_naive: one thread per C[i][j], full read from global memory,
 *      bandwidth-bound with low occupancy (the lower bound).
 *   2. gemm_tiled: each block stages a BLOCK x BLOCK tile of A and B into
 *      __shared__ memory, advancing over k-tiles with one __syncthreads()
 *      per tile. Compute-bound on devices with reasonable DP throughput.
 *
 * Target GPU: the Google Colab Tesla T4 (Turing, compute capability 7.5),
 * built with nvcc -arch=sm_75.
 *
 * Output: CSV rows on stdout, schema matches common/gemm_common.h.
 * The notes column reports kernel block size + transfer/kernel time split.
 *
 * Usage:
 *     ./gemm_cuda <n> <kernel:naive|tiled> <block_dim> [trials]
 *
 * Notes:
 *   - double precision throughout (matches the CPU baseline; the T4 has a
 *     1:32 double:single throughput ratio, which caps GFLOPS).
 *   - A = 2.0, B = 3.0 init -> C = 6n closed-form check, bit-exact validation.
 *   - cudaEventElapsedTime() gives ms; we convert to seconds.
 *   - if (n % BLOCK != 0) the kernel boundary-checks; we let it.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(stmt) do {                                                 \
    cudaError_t e = (stmt);                                                   \
    if (e != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error %s:%d: %s\n",                             \
                __FILE__, __LINE__, cudaGetErrorString(e));                   \
        exit(EXIT_FAILURE);                                                   \
    }                                                                         \
} while (0)

/* naive kernel */
__global__ void gemm_naive(const double * __restrict__ A,
                           const double * __restrict__ B,
                           double       * __restrict__ C,
                           int n)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= n) return;
    double s = 0.0;
    for (int k = 0; k < n; ++k) {
        s += A[i * n + k] * B[k * n + j];
    }
    C[i * n + j] = s;
}

/* tiled kernel. BLOCK is templated so we can compile and benchmark a few variants. */
template <int BLOCK>
__global__ void gemm_tiled(const double * __restrict__ A,
                           const double * __restrict__ B,
                           double       * __restrict__ C,
                           int n)
{
    __shared__ double As[BLOCK][BLOCK];
    __shared__ double Bs[BLOCK][BLOCK];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * BLOCK + ty;
    int col = blockIdx.x * BLOCK + tx;

    double acc = 0.0;
    int num_tiles = (n + BLOCK - 1) / BLOCK;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * BLOCK + tx;
        int b_row = t * BLOCK + ty;

        As[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0;
        Bs[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BLOCK; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = acc;
    }
}

/* helpers */
static double host_wtime(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + 1e-6 * (double)tv.tv_usec;
}

static double gflops(int n, double s) {
    if (s <= 0.0) return 0.0;
    return (2.0 * (double)n * (double)n * (double)n) / s / 1e9;
}

static int check(const double *C, int n) {
    const double expected = 6.0 * (double)n;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (C[(size_t)i * n + j] != expected) {
                fprintf(stderr, "FAIL C[%d][%d]=%.17g (expected %.17g)\n",
                        i, j, C[(size_t)i * n + j], expected);
                return 1;
            }
    return 0;
}

/* driver */
int main(int argc, char **argv)
{
    int n          = (argc >= 2) ? atoi(argv[1]) : 2048;
    const char *kn = (argc >= 3) ? argv[2] : "tiled";
    int block      = (argc >= 4) ? atoi(argv[3]) : 16;
    int trials     = (argc >= 5) ? atoi(argv[4]) : 3;

    if (n <= 0 || trials <= 0 || (block != 8 && block != 16 && block != 32)) {
        fprintf(stderr, "usage: %s <n> <naive|tiled> <8|16|32> [trials]\n", argv[0]);
        return EXIT_FAILURE;
    }

    int dev = 0; cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    fprintf(stderr, "# GPU: %s  CC %d.%d  SMs %d  VRAM %.2f GB\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            prop.totalGlobalMem / 1.0e9);

    /* host alloc + init */
    size_t bytes = (size_t)n * n * sizeof(double);
    double *hA = (double*)malloc(bytes);
    double *hB = (double*)malloc(bytes);
    double *hC = (double*)malloc(bytes);
    for (size_t i = 0; i < (size_t)n * n; ++i) { hA[i] = 2.0; hB[i] = 3.0; hC[i] = 0.0; }

    double *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    printf("variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes\n");

    dim3 threads(block, block);
    dim3 grid((n + block - 1) / block, (n + block - 1) / block);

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
        if      (!strcmp(kn, "naive"))                gemm_naive<<<grid, threads>>>(dA, dB, dC, n);
        else if (!strcmp(kn, "tiled") && block ==  8) gemm_tiled< 8><<<grid, threads>>>(dA, dB, dC, n);
        else if (!strcmp(kn, "tiled") && block == 16) gemm_tiled<16><<<grid, threads>>>(dA, dB, dC, n);
        else if (!strcmp(kn, "tiled") && block == 32) gemm_tiled<32><<<grid, threads>>>(dA, dB, dC, n);
        else { fprintf(stderr, "bad kernel/block combo\n"); return EXIT_FAILURE; }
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

        /* Two rows per trial, kernel-only and end-to-end, to isolate transfer overhead. */
        char notes_k[160], notes_e[160];
        snprintf(notes_k, sizeof(notes_k),
                 "block=%d;t_kernel=%.4f;t_e2e=%.4f;timing=kernel", block, kernel_s, e2e_s);
        snprintf(notes_e, sizeof(notes_e),
                 "block=%d;t_kernel=%.4f;t_e2e=%.4f;timing=e2e",    block, kernel_s, e2e_s);

        printf("cuda,%s,%d,%d,%d,%.6f,%.3f,%d,\"%s\"\n",
               kn, n, block, t, kernel_s, gflops(n, kernel_s), ok, notes_k);
        printf("cuda,%s,%d,%d,%d,%.6f,%.3f,%d,\"%s\"\n",
               kn, n, block, t, e2e_s,    gflops(n, e2e_s),    ok, notes_e);
        fflush(stdout);

        cudaEventDestroy(k0); cudaEventDestroy(k1);
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(hA); free(hB); free(hC);
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
