/*
 * gemm_common.h - shared helpers for the DGEMM project:
 * aligned allocation, a monotonic clock_gettime timer, an exact correctness
 * check (A=2.0, B=3.0 gives C[i][j] = 6n, exact in double for n<=15000 since
 * 6n <= 90000 << 2^53), and a CSV row emitter.
 */
#ifndef GEMM_COMMON_H
#define GEMM_COMMON_H

/* feature-test macros: posix_memalign + clock_gettime visibility under -std=c11 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>

#ifndef GEMM_ALIGN
#define GEMM_ALIGN 64   /* match AVX-512 cache line on Alder Lake */
#endif

/* Portable "no loop-carried dependence" hint. icx wants `ivdep`, gcc wants
 * `GCC ivdep`; using the right one per compiler avoids the unknown-pragma
 * warning the other spelling triggers. */
#if defined(__INTEL_LLVM_COMPILER) || defined(__INTEL_COMPILER)
#  define GEMM_IVDEP _Pragma("ivdep")
#elif defined(__GNUC__)
#  define GEMM_IVDEP _Pragma("GCC ivdep")
#else
#  define GEMM_IVDEP
#endif

/* ---------- aligned allocation ---------- */
static inline double *gemm_alloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, GEMM_ALIGN, n * sizeof(double)) != 0) {
        fprintf(stderr, "gemm_alloc: out of memory (n=%zu)\n", n);
        exit(EXIT_FAILURE);
    }
    return (double *)p;
}

/* ---------- 0/1 switch from the environment ----------
 * GEMM_WARMUP and GEMM_FIRSTTOUCH are read this way; unset means the default.
 */
static inline int gemm_env_flag(const char *name, int dflt) {
    const char *v = getenv(name);
    return (v && *v) ? (atoi(v) != 0) : dflt;
}

/* ---------- monotonic timer ---------- */
static inline double gemm_wtime(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ---------- correctness check ----------
 * A=2.0, B=3.0 init -> every C[i][j] = 6n exactly in IEEE-754 for n<=15000.
 */
static inline int gemm_check(const double *C, int n) {
    const double expected = 6.0 * (double)n;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (C[(size_t)i * n + j] != expected) {
                fprintf(stderr,
                        "VALIDATION FAILED at C[%d][%d] = %.17g (expected %.17g)\n",
                        i, j, C[(size_t)i * n + j], expected);
                return 1;
            }
        }
    }
    return 0;
}

/* ---------- GFLOPS calculator (GEMM = 2*n^3 FLOPs) ---------- */
static inline double gemm_gflops(int n, double seconds) {
    if (seconds <= 0.0) return 0.0;
    double flops = 2.0 * (double)n * (double)n * (double)n;
    return flops / seconds / 1e9;
}

/* ---------- CSV emitter ----------
 * columns: variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes
 */
static inline void gemm_csv_header(FILE *f) {
    fprintf(f, "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes\n");
}

static inline void gemm_csv_row(FILE *f,
                                const char *variant,
                                const char *kernel,
                                int n, int threads, int trial,
                                double time_s, int checksum_ok,
                                const char *notes) {
    /* NOTE: the notes field is double-quoted because it can legitimately
     * contain a comma (e.g. OMP_SCHEDULE="static,1" -> "schedule=static,1").
     * Quoting keeps the row valid CSV so pandas/make_charts.py parses it. */
    fprintf(f, "%s,%s,%d,%d,%d,%.6f,%.3f,%d,\"%s\"\n",
            variant, kernel, n, threads, trial,
            time_s, gemm_gflops(n, time_s),
            checksum_ok ? 1 : 0,
            notes ? notes : "");
    fflush(f);
}

#endif /* GEMM_COMMON_H */
