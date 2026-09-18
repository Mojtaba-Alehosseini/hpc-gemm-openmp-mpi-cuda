/*
 * gemm_omp.c: Phase 2 OpenMP variant.
 *
 * Same blocked kernel as Phase 1, parallel over the outermost block-row loop
 * (ii). Each thread owns whole rows of C, so there is no reduction, no atomic
 * and no false sharing on C.
 *
 * The work for one block row is in its own function, tile_rows(), and the
 * parallel loop only calls it. With the whole nest directly under the pragma
 * and schedule(runtime), icx outlines the nest and drops unroll-and-jam and
 * scalar replacement for it (remarks #25540 and #25583 are missing from that
 * build's optimisation report). Measured on the lab machine (n=5000, one
 * thread; scripts/run_kernelfix.sh) that form gives 40.8 GFLOP/s, the same
 * nest with schedule(static) 45.1, this function form 43.7 with either
 * schedule, and the serial kernel 45.5. The function form is the default
 * because it keeps the runtime schedule for the schedule sweep and stays
 * within 4% of the serial kernel. noinline stops the compiler folding it
 * back into the outlined region.
 *
 * Two compile-time switches rebuild the other forms for that comparison:
 *   -DGEMM_OMP_INLINE   loop nest directly under the pragma
 *   -DGEMM_OMP_STATIC   schedule(static) fixed at compile time
 * The CSV kernel column names the form: blocked (default), blocked-inline,
 * blocked-static, blocked-inline-static.
 *
 * Run-time knobs:
 *   OMP_SCHEDULE      schedule kind for the runtime clause ("static,1",
 *                     "dynamic,8", "guided", ...)
 *   GEMM_FIRSTTOUCH   1 (default): A, B, C initialised in parallel with the
 *                     same row split as the kernel. A no-op on one NUMA node.
 *   GEMM_WARMUP       1 (default): one untimed multiplication before the
 *                     timed trials.
 *
 * Output: CSV (see common/gemm_common.h). variant="openmp".
 */
#include "../common/gemm_common.h"
#include <omp.h>

#ifndef BS
#define BS 64
#endif

#if defined(GEMM_OMP_INLINE) && defined(GEMM_OMP_STATIC)
#define KERNEL_NAME "blocked-inline-static"
#elif defined(GEMM_OMP_INLINE)
#define KERNEL_NAME "blocked-inline"
#elif defined(GEMM_OMP_STATIC)
#define KERNEL_NAME "blocked-static"
#else
#define KERNEL_NAME "blocked"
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

#ifndef GEMM_OMP_INLINE
/* One block row of C (rows i0..i1-1), the full kk/jj tile sweep: the serial
 * blocked kernel with the outer ii loop taken out. See the header. */
__attribute__((noinline))
static void tile_rows(const double * __restrict__ A,
                      const double * __restrict__ B,
                      double * __restrict__ C,
                      int n, int i0, int i1)
{
    for (int kk = 0; kk < n; kk += BS) {
        const int k_end = imin(kk + BS, n);
        for (int jj = 0; jj < n; jj += BS) {
            const int j_end = imin(jj + BS, n);
            for (int i = i0; i < i1; ++i) {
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
#endif

/* Blocked DGEMM, outer-block (ii) loop parallelised.
 *
 * No collapse(3): collapsing (ii,kk,jj) would let different threads update the
 * same C[i][j] from different k-tiles, which is a race. collapse(2) over
 * (ii,jj) would need kk serialised inside, losing the cross-block reuse. Plain
 * outer-ii already saturates the physical cores for n>=1000. */
static void dgemm_omp_blocked(const double * __restrict__ A,
                              const double * __restrict__ B,
                              double * __restrict__ C,
                              int n)
{
#ifdef GEMM_OMP_INLINE
    /* whole nest under the pragma */
#ifdef GEMM_OMP_STATIC
    #pragma omp parallel for schedule(static)
#else
    #pragma omp parallel for schedule(runtime)
#endif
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
#else
#ifdef GEMM_OMP_STATIC
    #pragma omp parallel for schedule(static)
#else
    #pragma omp parallel for schedule(runtime)
#endif
    for (int ii = 0; ii < n; ii += BS) {
        tile_rows(A, B, C, n, ii, imin(ii + BS, n));
    }
#endif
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
    int firsttouch = gemm_env_flag("GEMM_FIRSTTOUCH", 1);
    int warmup     = gemm_env_flag("GEMM_WARMUP", 1);

    double *A = gemm_alloc((size_t)n * n);
    double *B = gemm_alloc((size_t)n * n);
    double *C = gemm_alloc((size_t)n * n);

    if (firsttouch) {
        first_touch_init(A, B, C, n);
    } else {
        /* serial init: touches all pages on thread 0, worst case for NUMA */
        for (size_t i = 0; i < (size_t)n * n; ++i) { A[i] = 2.0; B[i] = 3.0; C[i] = 0.0; }
    }

    /* notes column carries schedule + firsttouch + warmup for later groupby.
     * With the compile-time static clause OMP_SCHEDULE has no effect, so the
     * notes say static regardless of the environment. */
#ifdef GEMM_OMP_STATIC
    const char *schedule_used = "static";
#else
    const char *schedule_used = schedule_env ? schedule_env : "static";
#endif
    char notes[128];
    snprintf(notes, sizeof(notes), "bs=%d;schedule=%s;firsttouch=%d;warmup=%d",
             BS, schedule_used, firsttouch, warmup);

    gemm_csv_header(stdout);

    if (warmup) {
        parallel_zero(C, n);
        dgemm_omp_blocked(A, B, C, n);
    }

    int all_ok = 1;
    for (int t = 0; t < trials; ++t) {
        parallel_zero(C, n);
        double t0 = gemm_wtime();
        dgemm_omp_blocked(A, B, C, n);
        double dt = gemm_wtime() - t0;

        int ok = 1;
        if (t == 0) ok = (gemm_check(C, n) == 0);
        if (!ok) all_ok = 0;

        gemm_csv_row(stdout, "openmp", KERNEL_NAME,
                     n, threads, t, dt, ok, notes);
    }

    free(A); free(B); free(C);
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
