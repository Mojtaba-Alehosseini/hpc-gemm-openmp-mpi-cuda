#!/usr/bin/env bash
# Weak scaling (Gustafson): the work per worker is held fixed and the matrix
# grows with the worker count. GEMM does 2n^3 flops, so n(p) = 5000 * p^(1/3)
# keeps every worker at the n=5000 amount of arithmetic. The size is then
# rounded to n = 8m with m odd, because a row stride close to a multiple of
# half a page maps the 64 rows of a B tile into a fraction of the L1 sets:
# n=7937 (stride 63496 B = 15.5 pages + 8 B) ran at half speed on every worker,
# n=7944 does not.
#   p =  1    2    4    8     16
#   n = 5000 6296 7944 10008 12600
# Ideal weak scaling is a flat time; the weak-scaling efficiency is T(1)/T(p).
# OpenMP runs the static and guided schedules, MPI runs with default placement,
# both with the pinning and warm-up used everywhere else.
#
# Output: bench/<host>/weak_omp.csv, bench/<host>/weak_mpi.csv
# About 8 minutes.

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
OUT="$ROOT/bench/$MACHINE_TAG"
mkdir -p "$OUT"
BS=${BS:-64}
TRIALS=${WEAK_TRIALS:-3}
WEAK_PN=${WEAK_PN:-1:5000 2:6296 4:7944 8:10008 16:12600}

if [ -n "${MPIRUN_FLAGS:-}" ]; then :
elif mpirun --version 2>&1 | grep -qiE 'open[ -]?mpi'; then MPIRUN_FLAGS="--oversubscribe"
else MPIRUN_FLAGS=""; fi

HDR="variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes"

# OpenMP
cd "$ROOT/src/openmp"
make -s clean; make -s BS="$BS"
echo "$HDR" > "$OUT/weak_omp.csv"
for pn in $WEAK_PN; do
  p=${pn%%:*}; n=${pn##*:}
  for s in static guided; do
    echo "==> weak openmp p=$p n=$n schedule=$s"
    OMP_NUM_THREADS=$p OMP_SCHEDULE=$s OMP_PROC_BIND=close OMP_PLACES=cores \
      ./gemm_omp "$n" "$TRIALS" | grep '^openmp,' | sed "s/\"bs=/\"weak_p=$p;bs=/" >> "$OUT/weak_omp.csv" \
      || echo "   !! failed" >&2
  done
done

# MPI
cd "$ROOT/src/mpi"
make -s clean; make -s BS="$BS" || { echo "!! MPI build failed, weak_mpi skipped" >&2; exit 0; }
echo "$HDR" > "$OUT/weak_mpi.csv"
for pn in $WEAK_PN; do
  p=${pn%%:*}; n=${pn##*:}
  echo "==> weak mpi p=$p n=$n"
  # shellcheck disable=SC2086
  mpirun -n "$p" $MPIRUN_FLAGS ./gemm_mpi "$n" "$TRIALS" 2>/dev/null | grep '^mpi,' \
    | sed "s/\"bs=/\"weak_p=$p;bs=/" >> "$OUT/weak_mpi.csv" \
    || echo "   !! mpirun -n $p failed" >&2
done

echo "==> weak scaling done -> $OUT/weak_omp.csv, $OUT/weak_mpi.csv"
