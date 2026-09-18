#!/usr/bin/env bash
# Four builds of gemm_omp.c, timed on one pinned thread and on the eight
# P-cores, with the serial kernel as the reference:
#   inline-runtime  nest directly under the pragma, schedule(runtime)
#   inline-static   nest directly under the pragma, schedule(static)
#   func-runtime    nest in its own restrict/noinline function (the default
#                   build), schedule(runtime)
#   func-static     the same function, schedule(static)
# Same source file, same flags; only the two compile-time switches differ
# (see the header of src/openmp/gemm_omp.c).
#
# Output: bench/<host>/openmp_kernelfix.csv   (kernel column names the form)
# About 2 minutes at N=5000.

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
OUT="$ROOT/bench/$MACHINE_TAG"
mkdir -p "$OUT"
CSV="$OUT/openmp_kernelfix.csv"
BS=${BS:-64}
N=${KERNELFIX_N:-5000}
TRIALS=${KERNELFIX_TRIALS:-3}

if command -v icx >/dev/null 2>&1; then
  CC=icx; OPT="-O3 -xHost -qopt-zmm-usage=high"; OMP="-qopenmp"
else
  CC=gcc; OPT="-O3 -march=native -ffast-math -funroll-loops"; OMP="-fopenmp"
fi
COMMON="-std=c11 -DNDEBUG -DBS=$BS -I../common -Wall -Wextra"

PIN="taskset -c 0"; command -v taskset >/dev/null 2>&1 || PIN=""

cd "$ROOT/src/serial"
make -s clean; make -s BS="$BS"
cd "$ROOT/src/openmp"

echo "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes" > "$CSV"

build_and_run() { # name defs...
  local name=$1; shift
  local bin="/tmp/gemm_omp_$name.$$"
  echo "==> build $name ($*)"
  # shellcheck disable=SC2086
  if ! $CC $COMMON $OPT $OMP "$@" gemm_omp.c -o "$bin"; then
    echo "   !! build failed for $name" >&2; return 1
  fi
  for p in 1 8; do
    echo "   run $name threads=$p"
    OMP_NUM_THREADS=$p OMP_SCHEDULE=static OMP_PROC_BIND=close OMP_PLACES=cores \
      "$bin" "$N" "$TRIALS" | grep '^openmp,' >> "$CSV" \
      || echo "   !! $name threads=$p failed" >&2
  done
  rm -f "$bin"
}

build_and_run inline-runtime -DGEMM_OMP_INLINE
build_and_run inline-static  -DGEMM_OMP_INLINE -DGEMM_OMP_STATIC
build_and_run func-runtime
build_and_run func-static    -DGEMM_OMP_STATIC

echo "==> serial reference"
$PIN ../serial/gemm_serial "$N" blocked "$TRIALS" | grep '^serial,' >> "$CSV"

echo
echo "==> kernelfix done -> $CSV"
echo "    GFLOP/s per trial:"
awk -F, 'NR>1 {k=$1"/"$2" thr="$4; v[k]=v[k]" "$7} END {for (k in v) print "    "k":"v[k]}' "$CSV" | sort
