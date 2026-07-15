#!/usr/bin/env bash
# Phase 2: the OpenMP variant. Sweeps thread count and schedule, and contrasts
# NUMA first-touch on/off, writing one CSV of every trial.
#
# The binary parallelises the outer block row-loop, so each thread owns a
# disjoint set of C rows: no reduction and no atomics are needed. Thread
# affinity is fixed (OMP_PROC_BIND=close, OMP_PLACES=cores) so the numbers are
# repeatable.

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT/src/openmp"

MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
OUT="$ROOT/bench/$MACHINE_TAG"
mkdir -p "$OUT"
CSV="$OUT/openmp.csv"
BS=${BS:-64}

# Thread counts. 1-8 are the physical performance cores; 16 and 24 add the
# hyperthreads and efficiency cores, which is where scaling usually flattens.
THREADS=${THREADS:-"1 2 4 8 16 24"}

# Schedules to compare. dynamic uses a chunk of 8 rather than 1 because chunk 1
# hits a known Intel OpenMP runtime assertion at high thread counts.
SCHEDULES=${SCHEDULES:-"static static,1 dynamic,8 guided"}

# Full thread x schedule study at these sizes; larger sizes below only take the
# best schedule to keep the run to the point.
SCALE_SIZES=${SCALE_SIZES:-"5000 10000"}
LARGE_SIZES=${LARGE_SIZES:-"15000"}

make -s clean
make -s BS="$BS"
make -s show > "$OUT/openmp_build.txt"

echo "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes" > "$CSV"

# One measured configuration -> appended CSV rows.
run_one() { # n threads schedule trials firsttouch
  local n=$1 p=$2 s=$3 t=$4 ft=$5
  echo "==> n=$n threads=$p schedule=$s firsttouch=$ft"
  OMP_NUM_THREADS="$p" OMP_SCHEDULE="$s" OMP_PROC_BIND=close OMP_PLACES=cores \
    GEMM_FIRSTTOUCH="$ft" ./gemm_omp "$n" "$t" | tail -n +2 >> "$CSV" \
    || echo "   !! n=$n threads=$p schedule=$s failed, skipping" >&2
}

# Scaling study: every thread count against every schedule (first-touch on).
# Schedule barely matters at 1-2 threads, so only static is swept there.
for n in $SCALE_SIZES; do
  [ "$n" -le 5000 ] && t=3 || t=2
  for p in $THREADS; do
    if [ "$p" -le 2 ]; then set_of="static"; else set_of="$SCHEDULES"; fi
    for s in $set_of; do run_one "$n" "$p" "$s" "$t" 1; done
  done
done

# Large size: best schedule only, plus a single-thread point so a speed-up
# value exists at this size.
for n in $LARGE_SIZES; do
  for p in $THREADS; do
    [ "$p" -eq 1 ] && run_one "$n" 1 static 1 1 || run_one "$n" "$p" static 2 1
  done
done

# NUMA contrast: rerun with first-touch OFF at one size, so the report can show
# the placement effect (a no-op on a single-NUMA box, a win on multi-socket).
for p in $THREADS; do run_one "${N_NUMA:-10000}" "$p" static 2 0; done

echo "==> openmp done -> $CSV"
