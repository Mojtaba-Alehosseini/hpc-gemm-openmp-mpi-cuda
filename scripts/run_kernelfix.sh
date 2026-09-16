#!/usr/bin/env bash
# The OpenMP single-thread deficit, taken apart.
#
# Section 3.5 of the report found the OpenMP kernel at 24.6 GFLOP/s on one
# thread against 46 for the serial kernel, same loop body, same flags. This
# script builds gemm_omp.c four ways and times each on one pinned thread and on
# the eight P-cores, so the cause is measured rather than argued:
#   inline-runtime  the first version: nest under the pragma, schedule(runtime)
#   inline-static   nest under the pragma, schedule(static) fixed at compile time
#   func-runtime    nest in its own restrict/noinline function (the default
#                   build now), schedule(runtime)
#   func-static     the same function, schedule(static)
# The serial kernel runs alongside as the reference. Every build keeps its
# optimisation report, and the remarks that decide the question (#25540
# unroll-and-jam, #25583 scalar replacement, #15521 non-canonical loop) are
# counted per build into one summary file.
#
# Output: bench/<host>/openmp_kernelfix.csv
#         bench/<host>/openmp_kernelfix_remarks.txt
#         bench/<host>/openmp_kernelfix/<variant>.optrpt
# About 2 minutes at N=5000.

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
OUT="$ROOT/bench/$MACHINE_TAG"
RPT="$OUT/openmp_kernelfix"
mkdir -p "$RPT"
CSV="$OUT/openmp_kernelfix.csv"
BS=${BS:-64}
N=${KERNELFIX_N:-5000}
TRIALS=${KERNELFIX_TRIALS:-3}

if command -v icx >/dev/null 2>&1; then
  CC=icx
  OPT="-O3 -xHost -qopt-zmm-usage=high"; OMP="-qopenmp"
  report_flags() { echo "-qopt-report=5 -qopt-report-file=$1"; }
else
  CC=gcc
  OPT="-O3 -march=native -ffast-math -funroll-loops"; OMP="-fopenmp"
  report_flags() { echo "-fopt-info-all=$1"; }
fi
COMMON="-std=c11 -DNDEBUG -DBS=$BS -I../common -Wall -Wextra"

PIN="taskset -c 0"; command -v taskset >/dev/null 2>&1 || PIN=""

cd "$ROOT/src/serial"
make -s clean; make -s BS="$BS"
cd "$ROOT/src/openmp"

echo "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes" > "$CSV"
{
  echo "kernel variants of gemm_omp.c, $CC, N=$N, BS=$BS, $(date -u)"
  echo "remark counts per optimisation report:"
  echo "  #25540 = loop unrolled and jammed"
  echo "  #25583 = array refs scalar replaced"
  echo "  #15521 = loop control variable not identified (non-canonical loop)"
  echo "  #15300 = loop was vectorized"
  echo
} > "$OUT/openmp_kernelfix_remarks.txt"

build_and_run() { # name defs...
  local name=$1; shift
  local bin="/tmp/gemm_omp_$name.$$"
  local rpt="$RPT/$name.optrpt"
  echo "==> build $name ($*)"
  # shellcheck disable=SC2046,SC2086
  if ! $CC $COMMON $OPT $OMP "$@" $(report_flags "$rpt") gemm_omp.c -o "$bin" 2>"$RPT/$name.build.txt"; then
    echo "   !! build failed for $name" >&2; cat "$RPT/$name.build.txt" >&2; return 1
  fi
  printf '%-16s' "$name" >> "$OUT/openmp_kernelfix_remarks.txt"
  for r in 25540 25583 15521 15300; do
    c=$(grep -c "#$r" "$rpt" 2>/dev/null); printf ' #%s=%-3s' "$r" "${c:-0}" >> "$OUT/openmp_kernelfix_remarks.txt"
  done
  echo >> "$OUT/openmp_kernelfix_remarks.txt"
  for p in 1 8; do
    echo "   run $name threads=$p"
    OMP_NUM_THREADS=$p OMP_SCHEDULE=static OMP_PROC_BIND=close OMP_PLACES=cores \
      "$bin" "$N" "$TRIALS" | tail -n +2 >> "$CSV" \
      || echo "   !! $name threads=$p failed" >&2
  done
  rm -f "$bin"
}

build_and_run inline-runtime -DGEMM_OMP_INLINE
build_and_run inline-static  -DGEMM_OMP_INLINE -DGEMM_OMP_STATIC
build_and_run func-runtime
build_and_run func-static    -DGEMM_OMP_STATIC

echo "==> serial reference"
$PIN ../serial/gemm_serial "$N" blocked "$TRIALS" | tail -n +2 >> "$CSV"
cp -f ../serial/gemm_serial.optrpt "$RPT/serial.optrpt" 2>/dev/null || true
if [ -f "$RPT/serial.optrpt" ]; then
  printf '%-16s' "serial" >> "$OUT/openmp_kernelfix_remarks.txt"
  for r in 25540 25583 15521 15300; do
    c=$(grep -c "#$r" "$RPT/serial.optrpt" 2>/dev/null); printf ' #%s=%-3s' "$r" "${c:-0}" >> "$OUT/openmp_kernelfix_remarks.txt"
  done
  echo >> "$OUT/openmp_kernelfix_remarks.txt"
fi

echo
echo "==> kernelfix done -> $CSV"
echo "    GFLOP/s per trial:"
awk -F, 'NR>1 {k=$2" thr="$4; v[k]=v[k]" "$7} END {for (k in v) print "    "k":"v[k]}' "$CSV" | sort
cat "$OUT/openmp_kernelfix_remarks.txt"
