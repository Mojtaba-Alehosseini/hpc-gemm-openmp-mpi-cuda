#!/usr/bin/env bash
# Intel Advisor roofline from the command line (no GUI), following the Lab 1
# workflow. For each CPU variant it writes a self-contained roofline.html (open
# it and screenshot for the report) and a survey.csv of per-loop self-time,
# GFLOPS and arithmetic intensity.
#
# Run after: source /opt/intel/oneapi/setvars.sh
# Advisor instruments and re-runs the binary, so it uses one modest size and a
# single trial, which is enough to place each kernel on the roofline. It only
# analyses CPU code (serial/OpenMP/MPI); the GPU roofline comes from ncu on Colab.

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
OUT="$ROOT/bench/$MACHINE_TAG/advisor"
mkdir -p "$OUT"

ADV_N=${ADV_N:-5000}            # problem size Advisor profiles
ADV_THREADS=${ADV_THREADS:-8}   # performance-core count for the OpenMP run
CC=${CC:-icx}
# one multiplication per profiled run, so the survey self-times stay comparable
# with the first collection (the binaries otherwise add an untimed warm-up pass)
export GEMM_WARMUP=0

# The CLI is called "advisor" in recent oneAPI and "advixe-cl" in older ones;
# the option names are the same, only the dash style differs.
if   command -v advisor   >/dev/null 2>&1; then ADV=advisor;   D=--
elif command -v advixe-cl >/dev/null 2>&1; then ADV=advixe-cl; D=-
else echo "!! Intel Advisor CLI not found; run 'source /opt/intel/oneapi/setvars.sh' first" >&2; exit 1; fi

# -g so the report maps hotspots back to source lines; -diag-disable=10441 is the
# flag the Lab 1 handout asks for on these Intel builds.
CFLAGS="-g -std=c11 -DNDEBUG -DBS=64 -O3 -xHost -qopt-zmm-usage=high -diag-disable=10441"

# collect the roofline for a single-process binary, then render html + csv.
roofline_single() { # name binary args...
  local name=$1; shift; local bin=$1; shift
  local proj="$OUT/$name"; rm -rf "$proj"
  echo "==> [$name] collect roofline"
  "$ADV" ${D}collect=roofline ${D}project-dir="$proj" -- "$bin" "$@" \
    || { echo "   !! collect failed for $name" >&2; return 1; }
  "$ADV" ${D}report=roofline ${D}project-dir="$proj" ${D}report-output="$proj/roofline.html"
  "$ADV" ${D}report=survey   ${D}project-dir="$proj" ${D}format=csv ${D}report-output="$proj/survey.csv"
}

# serial
if $CC $CFLAGS src/serial/gemm_serial.c -o /tmp/adv_serial 2>/dev/null; then
  roofline_single serial /tmp/adv_serial "$ADV_N" blocked 1
else echo "!! serial build for Advisor failed" >&2; fi

# openmp
if $CC $CFLAGS -qopenmp src/openmp/gemm_omp.c -o /tmp/adv_omp 2>/dev/null; then
  OMP_NUM_THREADS="$ADV_THREADS" OMP_PROC_BIND=close OMP_PLACES=cores \
    roofline_single openmp /tmp/adv_omp "$ADV_N" 1
else echo "!! openmp build for Advisor failed" >&2; fi

# mpi (optional): Advisor cannot auto-chain survey and tripcounts across ranks,
# so they are collected in two steps; the rank-0 roofline is reported.
if [ "${ADV_MPI:-1}" = 1 ] && command -v mpiicx >/dev/null 2>&1; then
  if mpiicx $CFLAGS src/mpi/gemm_mpi.c -o /tmp/adv_mpi 2>/dev/null; then
    proj="$OUT/mpi"; rm -rf "$proj"; ranks=${ADV_RANKS:-4}
    echo "==> [mpi] collect survey + tripcounts on $ranks ranks"
    mpirun -n "$ranks" "$ADV" ${D}collect=survey     ${D}project-dir="$proj" -- /tmp/adv_mpi "$ADV_N" 1
    mpirun -n "$ranks" "$ADV" ${D}collect=tripcounts ${D}flop ${D}project-dir="$proj" -- /tmp/adv_mpi "$ADV_N" 1
    "$ADV" ${D}report=roofline ${D}project-dir="$proj" ${D}mpi-rank=1 ${D}report-output="$proj/roofline.html" 2>/dev/null \
      || "$ADV" ${D}report=roofline ${D}project-dir="$proj" ${D}report-output="$proj/roofline.html"
  else echo "!! mpi build for Advisor failed" >&2; fi
fi

echo "==> advisor done. roofline charts:"
find "$OUT" -name 'roofline.html' | sort
