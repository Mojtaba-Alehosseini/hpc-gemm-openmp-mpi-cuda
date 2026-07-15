/*
 * gemm_omp.c: Phase 2 OpenMP variant.
 *
 * Reuses the blocked kernel from Phase 1 but parallelises the outermost block
 * loop (ii) with #pragma omp parallel for. Two extra knobs at runtime:
 *   - schedule kind   (env OMP_SCHEDULE, e.g. "static,1" or "dynamic,4")
 *   - first-touch     (env GEMM_FIRSTTOUCH=1, default 1)
 *
 * First-touch init: on NUMA, pages bind to the memory of the CPU that first
 * writes them, so we memset A, B, C in parallel with the same partitioning the
 * GEMM uses, keeping each thread's rows local. A no-op on a single-NUMA box;
 * a 1.5-2x win on multi-socket.
 *
 * Output: CSV (see common/gemm_common.h). variant="openmp".
 */
#include "../common/gemm_common.h"
#include <omp.h>

#ifndef BS
#define BS 64
#endif

static inline int imin(int a, int b) { return a < b ? a : b; }

/* NUMA-aware first-touch init: each thread touches the rows it will compute. */
static void first_touch_init(double *A, double *B, double *C, int n) {
    #pragma omp parallel for schedule(static)
    for (int ii = 0; ii < n; ii += BS) {
        const int i_end = imin(ii + BS, n);
        for (int i = ii; i < i_end; ++i) {
            const size_t row = (size_t)i * n;
            for (int j = 0; j < n; ++j) {
                A[row + j] = 2.0;
                B[row + j] = 3.0;
                C[row + j] = 0.0;
            }
        }
    }
}

/* Parallel zero between trials, so the first-touch cost isn't measured twice. */
static void parallel_zero(double *C, int n) {
    #pragma omp parallel for schedule(static)
    for (int ii = 0; ii < n; ii += BS) {
        const int i_end = imin(ii + BS, n);
        for (int i = ii; i < i_end; ++i) {
            const size_t row = (size_t)i * n;
            for (int j = 0; j < n; ++j) C[row + j] = 0.0;
        }
    }
}

/* Blocked DGEMM, outer-block (ii) loop parallelised.
 *
 * No collapse(3): collapsing (ii,kk,jj) would let different threads update the
 * same C[i][j] from different k-tiles, which is a race. collapse(2) over
 * (ii,jj) would need kk serialised inside, losing the cross-block reuse. Plain
 * outer-ii already saturates physical cores for n>=1000. */
static void dgemm_omp_blocked(const double * __restrict__ A,
                              const double * __restrict__ B,
                              double * __restrict__ C,
                              int n)
{
    #pragma omp parallel for schedule(runtime)
    for (int ii = 0; ii < n; ii += BS) {
        const int i_end = imin(ii + BS, n);
        for (int kk = 0; kk < n; kk += BS) {
            const int k_end = imin(kk + BS, n);
            for (int jj = 0; jj < n; jj += BS) {
                const int j_end = imin(jj + BS, n);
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

int main(int argc, char **argv) {
    int n      = (argc >= 2) ? atoi(argv[1]) : 2000;
    int trials = (argc >= 3) ? atoi(argv[2]) : 3;
    if (n <= 0 || trials <= 0) {
        fprintf(stderr, "usage: %s <n> [trials]\n", argv[0]);
        return EXIT_FAILURE;
    }

    int threads = omp_get_max_threads();
    const char *schedule_env = getenv("OMP_SCHEDULE");
    const char *firsttouch_env = getenv("GEMM_FIRSTTOUCH");
    int firsttouch = firsttouch_env ? atoi(firsttouch_env) : 1;

    double *A = gemm_alloc((size_t)n * n);
    double *B = gemm_alloc((size_t)n * n);
    double *C = gemm_alloc((size_t)n * n);

    if (firsttouch) {
        first_touch_init(A, B, C, n);
    } else {
        /* serial init: touches all pages on thread 0, worst case for NUMA */
        for (size_t i = 0; i < (size_t)n * n; ++i) { A[i] = 2.0; B[i] = 3.0; C[i] = 0.0; }
    }

    /* notes column carries schedule + firsttouch for later groupby */
    char notes[128];
    snprintf(notes, sizeof(notes), "bs=%d;schedule=%s;firsttouch=%d",
             BS, schedule_env ? schedule_env : "static", firsttouch);

    gemm_csv_header(stdout);

    int all_ok = 1;
    for (int t = 0; t < trials; ++t) {
        parallel_zero(C, n);
        double t0 = gemm_wtime();
        dgemm_omp_blocked(A, B, C, n);
        double dt = gemm_wtime() - t0;

        int ok = 1;
        if (t == 0) ok = (gemm_check(C, n) == 0);
        if (!ok) all_ok = 0;

        gemm_csv_row(stdout, "openmp", "blocked",
                     n, threads, t, dt, ok, notes);
    }

    free(A); free(B); free(C);
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
