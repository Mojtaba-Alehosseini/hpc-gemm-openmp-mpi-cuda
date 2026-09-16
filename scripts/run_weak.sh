#!/usr/bin/env bash
# Weak scaling (Gustafson): the work per worker is held fixed and the matrix
# grows with the worker count. GEMM does 2n^3 flops, so n(p) = 5000 * p^(1/3)
# keeps every worker at the n=5000 amount of arithmetic:
#   p =  1    2    4    8    16
#   n = 5000 6300 7937 10000 12599
# Ideal weak scaling is a flat time; the report divides T(1) by T(p) and calls
# that the weak-scaling efficiency. OpenMP runs the static and guided schedules
# (the two that section 4.3 sets against each other), MPI runs with its default
# placement, both with the pinning and warm-up used everywhere else.
#
# Output: bench/<host>/weak_omp.csv, bench/<host>/weak_mpi.csv
# About 6 minutes.

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
OUT="$ROOT/bench/$MACHINE_TAG"
mkdir -p "$OUT"
BS=${BS:-64}
TRIALS=${WEAK_TRIALS:-2}
WORKERS=${WEAK_P:-"1 2 4 8 16"}
N0=${WEAK_N0:-5000}

size_for() { awk -v p="$1" -v n0="$N0" 'BEGIN { printf "%d", n0 * exp(log(p) / 3) + 0.5 }'; }

if [ -n "${MPIRUN_FLAGS:-}" ]; then :
elif mpirun --version 2>&1 | grep -qiE 'open[ -]?mpi'; then MPIRUN_FLAGS="--oversubscribe"
else MPIRUN_FLAGS=""; fi

HDR="variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes"

# OpenMP
cd "$ROOT/src/openmp"
make -s clean; make -s BS="$BS"
echo "$HDR" > "$OUT/weak_omp.csv"
for p in $WORKERS; do
  n=$(size_for "$p")
  for s in static guided; do
    echo "==> weak openmp p=$p n=$n schedule=$s"
    OMP_NUM_THREADS=$p OMP_SCHEDULE=$s OMP_PROC_BIND=close OMP_PLACES=cores \
      ./gemm_omp "$n" "$TRIALS" | tail -n +2 | sed "s/\"bs=/\"weak_p=$p;bs=/" >> "$OUT/weak_omp.csv" \
      || echo "   !! failed" >&2
  done
done

# MPI
cd "$ROOT/src/mpi"
make -s clean; make -s BS="$BS" || { echo "!! MPI build failed, weak_mpi skipped" >&2; exit 0; }
echo "$HDR" > "$OUT/weak_mpi.csv"
for p in $WORKERS; do
  n=$(size_for "$p")
  echo "==> weak mpi p=$p n=$n"
  # shellcheck disable=SC2086
  mpirun -n "$p" $MPIRUN_FLAGS ./gemm_mpi "$n" "$TRIALS" 2>/dev/null | tail -n +2 \
    | sed "s/\"bs=/\"weak_p=$p;bs=/" >> "$OUT/weak_mpi.csv" \
    || echo "   !! mpirun -n $p failed" >&2
done

echo "==> weak scaling done -> $OUT/weak_omp.csv, $OUT/weak_mpi.csv"
