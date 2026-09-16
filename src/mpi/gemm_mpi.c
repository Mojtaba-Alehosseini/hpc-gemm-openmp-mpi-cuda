/*
 * gemm_mpi.c: Phase 3 MPI variant.
 *
 * 1-D row-block decomposition (the classic textbook split):
 *   - Rank 0 allocates and initialises A, B, C, then dumps A into per-rank
 *     row-bands via MPI_Scatterv and B in full to every rank via MPI_Bcast.
 *   - Each rank computes its rows of C with the same blocked kernel from
 *     Phase 1 (so the parallel-vs-serial speed-up has the same numerator).
 *   - MPI_Gatherv assembles the full C on rank 0 for verification.
 *
 * MPI_Wtime is sampled at every phase boundary:
 *   T_total = T_bcast + T_scatter + T_compute + T_gather
 *
 * Notes:
 *   - n need not be divisible by nproc; sendcounts[] / displs[] handle the
 *     remainder (the first n%nproc ranks each take one extra row).
 *   - MPI_DOUBLE matches the lecturer's matrixmult.c precision.
 *   - This is the 1-D reference; a 2-D SUMMA/Cannon variant on a
 *     sqrt(p) x sqrt(p) grid could be added separately without touching it.
 *
 * Output: CSV row(s) with variant="mpi". The notes column carries the
 * communication-vs-compute split as key=value pairs for per-phase analysis.
 *
 * usage:  mpirun -n <p> ./gemm_mpi <n> [trials]
 *         GEMM_WARMUP=1 (default) runs one full untimed iteration, all four
 *         phases included, before the timed trials.
 */
#include "../common/gemm_common.h"
#include <mpi.h>

#ifndef BS
#define BS 64
#endif

static inline int imin(int a, int b) { return a < b ? a : b; }

/* Local DGEMM: A_local has `nrows` rows, B is the full n x n, C_local has
 * `nrows` rows. Same blocked kernel as Phase 1, with the i-loop restricted
 * to this rank's row band. */
static void dgemm_local_blocked(const double * __restrict__ A_local,
                                const double * __restrict__ B,
                                double       * __restrict__ C_local,
                                int nrows, int n)
{
    for (int ii = 0; ii < nrows; ii += BS) {
        const int i_end = imin(ii + BS, nrows);
        for (int kk = 0; kk < n; kk += BS) {
            const int k_end = imin(kk + BS, n);
            for (int jj = 0; jj < n; jj += BS) {
                const int j_end = imin(jj + BS, n);
                for (int i = ii; i < i_end; ++i) {
                    for (int k = kk; k < k_end; ++k) {
                        const double a_ik = A_local[(size_t)i * n + k];
                        const double *Brow = &B[(size_t)k * n];
                        double *Crow = &C_local[(size_t)i * n];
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

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, nproc;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);

    int n      = (argc >= 2) ? atoi(argv[1]) : 2000;
    int trials = (argc >= 3) ? atoi(argv[2]) : 3;

    if (n <= 0 || trials <= 0) {
        if (rank == 0) fprintf(stderr, "usage: %s <n> [trials]\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* Per-rank row band. sendcounts[i] and displs[i] are in elements (rows*n);
     * the first (n % nproc) ranks each take one extra row. */
    int *rows_per_rank = (int*)malloc(nproc * sizeof(int));
    int *sendcounts    = (int*)malloc(nproc * sizeof(int));
    int *displs        = (int*)malloc(nproc * sizeof(int));
    int base = n / nproc, rem = n % nproc;
    int acc = 0;
    for (int r = 0; r < nproc; ++r) {
        rows_per_rank[r] = base + (r < rem ? 1 : 0);
        sendcounts[r]    = rows_per_rank[r] * n;
        displs[r]        = acc;
        acc += sendcounts[r];
    }
    const int local_rows = rows_per_rank[rank];

    /* allocations */
    double *A = NULL, *C = NULL;
    if (rank == 0) {
        A = gemm_alloc((size_t)n * n);
        C = gemm_alloc((size_t)n * n);
    }
    double *B       = gemm_alloc((size_t)n * n);
    double *A_local = gemm_alloc((size_t)local_rows * n);
    double *C_local = gemm_alloc((size_t)local_rows * n);

    /* init on rank 0 only */
    if (rank == 0) {
        const size_t sz = (size_t)n * n;
        for (size_t k = 0; k < sz; ++k) { A[k] = 2.0; B[k] = 3.0; C[k] = 0.0; }
    }

    if (rank == 0) gemm_csv_header(stdout);

    /* every rank reads the same environment, so they agree on the extra pass */
    const int warmup = gemm_env_flag("GEMM_WARMUP", 1);

    int worst_ok = 1; /* rank 0: sticks at 0 if any validated trial fails */

    for (int t = warmup ? -1 : 0; t < trials; ++t) {
        /* zero C_local each trial */
        memset(C_local, 0, (size_t)local_rows * n * sizeof(double));

        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        /* phase 1: broadcast B */
        MPI_Bcast(B, n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double t_bcast = MPI_Wtime() - t0;

        /* phase 2: scatter A rows */
        double s0 = MPI_Wtime();
        MPI_Scatterv(rank == 0 ? A : NULL,
                     sendcounts, displs, MPI_DOUBLE,
                     A_local, local_rows * n, MPI_DOUBLE,
                     0, MPI_COMM_WORLD);
        double t_scatter = MPI_Wtime() - s0;

        /* phase 3: local compute */
        double c0 = MPI_Wtime();
        dgemm_local_blocked(A_local, B, C_local, local_rows, n);
        double t_compute = MPI_Wtime() - c0;

        /* phase 4: gather C rows back */
        double g0 = MPI_Wtime();
        MPI_Gatherv(C_local, local_rows * n, MPI_DOUBLE,
                    rank == 0 ? C : NULL,
                    sendcounts, displs, MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
        double t_gather = MPI_Wtime() - g0;

        double t_total = MPI_Wtime() - t0;

        if (t < 0) continue;   /* warm-up pass: not validated, not written */

        /* rank 0 validates and emits */
        if (rank == 0) {
            int ok = 1;
            if (t == 0) ok = (gemm_check(C, n) == 0);
            if (!ok) worst_ok = 0;
            char notes[160];
            snprintf(notes, sizeof(notes),
                     "bs=%d;t_bcast=%.4f;t_scatter=%.4f;t_compute=%.4f;t_gather=%.4f;warmup=%d",
                     BS, t_bcast, t_scatter, t_compute, t_gather, warmup);
            gemm_csv_row(stdout, "mpi", "blocked",
                         n, nproc, t, t_total, ok, notes);
        }
    }

    free(A_local); free(C_local); free(B);
    if (rank == 0) { free(A); free(C); }
    free(rows_per_rank); free(sendcounts); free(displs);

    MPI_Finalize();
    /* mirror gemm_serial/gemm_omp: a failed validation must be visible to the
       caller, not only in the CSV (only rank 0 validates). */
    return worst_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
