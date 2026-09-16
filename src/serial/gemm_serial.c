/*
 * gemm_serial.c - single-threaded DGEMM baseline. Every parallel speed-up in
 * the project is measured against this binary, built at -O3 -xHost with
 * restrict pointers, 64-byte aligned buffers and a vectorisable inner loop
 * (the "best sequential time" the brief asks for, not an -O0 straw man).
 *
 * Three loop orders, chosen by argv, isolate each optimisation step:
 *   ijk     bad order; B is accessed with stride n, so it is cache-hostile.
 *           Kept only to show the gap.
 *   ikj     the order from the given matrixmult.c; the inner loop over j is
 *           unit-stride and vectorises well.
 *   blocked ikj with BS-sized cache tiling (default BS=64; three 64x64 double
 *           tiles are 96 KiB, which fits a P-core's 1.25 MiB L2 slice, not
 *           its 48 KiB L1d).
 *
 * Usage:  ./gemm_serial <n> [ijk|ikj|blocked] [trials]
 *         GEMM_WARMUP=1 (default) runs the kernel once untimed before the
 *         trials, so trial 0 does not pay for page faults and clock ramp-up.
 * Output: one CSV row per trial (schema in ../common/gemm_common.h).
 */
#include "../common/gemm_common.h"

#ifndef BS
#define BS 64   /* default block size; override with `make BS=128` */
#endif

/* ijk: worst loop order, kept only as the bad baseline. */
static void dgemm_ijk(const double * __restrict__ A,
                      const double * __restrict__ B,
                      double * __restrict__ C,
                      int n)
{
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) {
                s += A[(size_t)i * n + k] * B[(size_t)k * n + j];
            }
            C[(size_t)i * n + j] = s;
        }
    }
}

/* ikj: the matrixmult.c order, unit-stride inner loop. */
static void dgemm_ikj(const double * __restrict__ A,
                      const double * __restrict__ B,
                      double * __restrict__ C,
                      int n)
{
    /* Caller must have zeroed C. */
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            const double a_ik = A[(size_t)i * n + k];
            const double *Brow = &B[(size_t)k * n];
            double *Crow = &C[(size_t)i * n];
            /* inner loop over j is unit-stride; with restrict and 64-byte
             * alignment icx emits packed AVX2/AVX-512 FMAs. */
            GEMM_IVDEP
            for (int j = 0; j < n; ++j) {
                Crow[j] += a_ik * Brow[j];
            }
        }
    }
}

/* blocked ikj: six-loop cache tiling, (ii,kk,jj) outer, (i,k,j) within a tile. */
static inline int imin(int a, int b) { return a < b ? a : b; }

static void dgemm_blocked(const double * __restrict__ A,
                          const double * __restrict__ B,
                          double * __restrict__ C,
                          int n)
{
    /* Caller must have zeroed C. */
    for (int ii = 0; ii < n; ii += BS) {
        const int i_end = imin(ii + BS, n);
        for (int kk = 0; kk < n; kk += BS) {
            const int k_end = imin(kk + BS, n);
            for (int jj = 0; jj < n; jj += BS) {
                const int j_end = imin(jj + BS, n);
                /* tile compute, vectorisable inner loop */
                for (int i = ii; i < i_end; ++i) {
                    for (int k = kk; k < k_end; ++k) {
                        const double a_ik = A[(size_t)i * n + k];
                        const double *Brow = &B[(size_t)k * n];
                        double *Crow = &C[(size_t)i * n];
                        GEMM_IVDEP
                        for (int j = jj; j < j_end; ++j) {
                            Crow[j] += a_ik * Brow[j];
                        }
                    }
                }
            }
        }
    }
}

/* A=2.0, B=3.0, C=0.0, matching the given starter. */
static void init_matrices(double *A, double *B, double *C, int n) {
    const size_t sz = (size_t)n * n;
    for (size_t k = 0; k < sz; ++k) { A[k] = 2.0; B[k] = 3.0; C[k] = 0.0; }
}

static void zero_matrix(double *C, int n) {
    memset(C, 0, (size_t)n * n * sizeof(double));
}

typedef enum { K_IJK, K_IKJ, K_BLOCKED } kernel_id_t;

static const char *kernel_name(kernel_id_t k) {
    switch (k) {
        case K_IJK:     return "ijk";
        case K_IKJ:     return "ikj";
        case K_BLOCKED: return "blocked";
        default:        return "unknown";
    }
}

int main(int argc, char **argv) {
    /* ----- argv parsing ----- */
    int n = (argc >= 2) ? atoi(argv[1]) : 2000;
    const char *kname = (argc >= 3) ? argv[2] : "blocked";
    int trials = (argc >= 4) ? atoi(argv[3]) : 3;

    if (n <= 0 || trials <= 0) {
        fprintf(stderr, "usage: %s <n> [ijk|ikj|blocked] [trials]\n", argv[0]);
        return EXIT_FAILURE;
    }

    kernel_id_t kid;
    if      (strcmp(kname, "ijk")     == 0) kid = K_IJK;
    else if (strcmp(kname, "ikj")     == 0) kid = K_IKJ;
    else if (strcmp(kname, "blocked") == 0) kid = K_BLOCKED;
    else { fprintf(stderr, "unknown kernel: %s\n", kname); return EXIT_FAILURE; }

    /* ----- allocate + init ----- */
    double *A = gemm_alloc((size_t)n * n);
    double *B = gemm_alloc((size_t)n * n);
    double *C = gemm_alloc((size_t)n * n);
    init_matrices(A, B, C, n);

    /* ----- CSV header on stdout; the sweep scripts strip it with `tail -n +2`
     *       before appending, so only one header survives per CSV file. ----- */
    const int warmup = gemm_env_flag("GEMM_WARMUP", 1);
    char notes[64];
    snprintf(notes, sizeof(notes), "bs=%d;warmup=%d", BS, warmup);
    gemm_csv_header(stdout);

    /* ----- one untimed pass, then the timed trials ----- */
    int worst_ok = 1;
    for (int t = warmup ? -1 : 0; t < trials; ++t) {
        zero_matrix(C, n);
        double t0 = gemm_wtime();
        switch (kid) {
            case K_IJK:     dgemm_ijk(A, B, C, n);     break;
            case K_IKJ:     dgemm_ikj(A, B, C, n);     break;
            case K_BLOCKED: dgemm_blocked(A, B, C, n); break;
        }
        double dt = gemm_wtime() - t0;
        if (t < 0) continue;   /* warm-up: not validated, not written */

        /* validate once, on trial 0; scanning every trial would distort timing */
        int ok = 1;
        if (t == 0) ok = (gemm_check(C, n) == 0);
        if (!ok) worst_ok = 0;

        gemm_csv_row(stdout, "serial", kernel_name(kid),
                     n, /*threads=*/1, t, dt, ok, notes);
    }

    free(A); free(B); free(C);
    return worst_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
