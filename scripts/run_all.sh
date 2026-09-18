#!/usr/bin/env bash
# Master orchestrator for one CPU benchmarking session on the workstation.
# Captures the environment, then runs the serial, OpenMP and MPI phases, the
# OpenMP kernel-variant comparison, weak scaling and (if the tool is there)
# Intel Advisor. Every output for a machine goes under bench/$MACHINE_TAG/ so
# runs never overwrite each other. CUDA is not run here; it is done on Colab and
# Kaggle (notebooks/).
#
#   bash scripts/run_all.sh            # everything, about 2.5 h
#   QUICK=1 bash scripts/run_all.sh    # about 1.5 h: serial at two sizes only
#                                      # (no sub-studies), MPI at n=10000 only
#   GAP=1 bash scripts/run_all.sh      # about 1 h: what the OpenMP fix needs.
#                                      # serial baseline at n=12000, kernel
#                                      # variants, OpenMP at 5000/10000/12000,
#                                      # MPI 1/8/16 ranks at 10000 plus the
#                                      # pinned sweep, weak scaling, Advisor
#                                      # without the MPI collection
#   ADVISOR=0 bash scripts/run_all.sh  # skip the Advisor collections (10 min)
# (a size list passed as a single space means "none"; an empty string would
#  fall back to the sub-script's default)
#
# Rough phase times (i9-12900K, icx), full mode:
#   serial 45 min   kernelfix 2 min   OpenMP 45 min   MPI 35 min
#   weak 6 min      Advisor 10 min

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

export MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
ENVDIR="bench/$MACHINE_TAG/lab_env"
QUICK=${QUICK:-0}
GAP=${GAP:-0}
echo "==> MACHINE_TAG=$MACHINE_TAG (outputs in bench/$MACHINE_TAG/) quick=$QUICK gap=$GAP"
mkdir -p "bench/$MACHINE_TAG"
START=$(date +%s)
LOG="bench/$MACHINE_TAG/run_log.txt"
{ echo "run_all.sh $(date -u) host=$(hostname -f 2>/dev/null || hostname) quick=$QUICK gap=$GAP"; } >> "$LOG"
phase() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - START) / 60 )) min] $*" | tee -a "$LOG"; }

# Guard: refuse to build if any source carries stray NUL bytes, which would
# otherwise flood the compile with warnings. Keeps every build clean.
if grep -rlP '\x00' src >/dev/null 2>&1; then
  echo "!! NUL bytes found in a source file; clean them before running:" >&2
  grep -rlP '\x00' src >&2
  echo "   fix: for f in \$(grep -rlP '\\x00' src); do tr -d '\\000' <\"\$f\">t && mv t \"\$f\"; done" >&2
  exit 1
fi

# 1. environment and compute-capability capture (the "describe the resource"
#    requirement). Run once per machine.
phase "step 1: environment capture"
mkdir -p "$ENVDIR"
bash scripts/lab_probe.sh > "$ENVDIR/probe.log" 2>&1

# 2. Intel oneAPI. setvars.sh reads unset shell variables, which is fatal under
#    "set -u", so relax the strict flags only while sourcing it.
ONEAPI=${ONEAPI_SETVARS:-/opt/intel/oneapi/setvars.sh}
if ! command -v icx >/dev/null 2>&1 && [ -f "$ONEAPI" ]; then
  phase "step 2: sourcing $ONEAPI"
  set +u; set +e
  # shellcheck disable=SC1090
  source "$ONEAPI" > "$ENVDIR/setvars.log" 2>&1
  set -e; set -u
else
  phase "step 2: compilers already on PATH ($(command -v icx || command -v gcc))"
fi

# record which compilers this run actually used
{ for c in icx icc gcc mpiicx mpiicc mpicc; do
    printf '%-8s %s\n' "$c" "$(command -v "$c" 2>/dev/null || echo 'not found')"
  done; } > "$ENVDIR/compilers.txt"

# A busy machine ruins a timing session; say so up front rather than after.
if command -v uptime >/dev/null 2>&1; then
  phase "load before start: $(uptime | sed 's/.*load average/load average/')"
fi

# 3. serial baseline (also copies the vectorisation report into the env folder)
phase "step 3: serial"
if [ "$GAP" = 1 ]; then
  SERIAL_BLOCKED_SIZES="${SERIAL_BLOCKED_SIZES:-12000}" SERIAL_IKJ_SIZES=" " SERIAL_IJK_SIZES=" " \
  SERIAL_OPT_SWEEP=0 SERIAL_BS_SWEEP=0 bash scripts/run_all_serial.sh
elif [ "$QUICK" = 1 ]; then
  SERIAL_BLOCKED_SIZES="${SERIAL_BLOCKED_SIZES:-10000 12000}" SERIAL_IKJ_SIZES="${SERIAL_IKJ_SIZES:-10000}" SERIAL_IJK_SIZES=" " \
  SERIAL_OPT_SWEEP=0 SERIAL_BS_SWEEP=0 bash scripts/run_all_serial.sh
else
  bash scripts/run_all_serial.sh
fi
cp -f src/serial/gemm_serial.optrpt "$ENVDIR/" 2>/dev/null || true

# 4. the OpenMP kernel variants on one thread (why the first build was slow)
phase "step 4: openmp kernel variants"
bash scripts/run_kernelfix.sh || echo "!! kernelfix failed; continuing" >&2

# 5. OpenMP
phase "step 5: openmp"
if [ "$GAP" = 1 ]; then
  LARGE_SIZES="${LARGE_SIZES:- }" OMP_NUMA=0 bash scripts/run_all_omp.sh
else
  bash scripts/run_all_omp.sh
fi

# 6. MPI (a failure here must not discard the serial and OpenMP CSVs)
phase "step 6: mpi"
if [ "$GAP" = 1 ]; then
  SIZES="${SIZES:-10000}" RANKS="${RANKS:-1 8 16}" bash scripts/run_all_mpi.sh || echo "!! MPI phase failed; serial and OpenMP results are still saved" >&2
elif [ "$QUICK" = 1 ]; then
  SIZES="${SIZES:-10000}" bash scripts/run_all_mpi.sh || echo "!! MPI phase failed; serial and OpenMP results are still saved" >&2
else
  bash scripts/run_all_mpi.sh || echo "!! MPI phase failed; serial and OpenMP results are still saved" >&2
fi

# 7. weak scaling, OpenMP and MPI
phase "step 7: weak scaling"
bash scripts/run_weak.sh || echo "!! weak scaling failed; continuing" >&2

# 8. Intel Advisor rooflines (serial and OpenMP; MPI too unless ADV_MPI=0)
if [ "${ADVISOR:-1}" = 1 ]; then
  phase "step 8: advisor"
  if [ "$GAP" = 1 ]; then
    ADV_MPI=0 bash scripts/run_advisor.sh || echo "!! advisor failed; continuing" >&2
  else
    bash scripts/run_advisor.sh || echo "!! advisor failed; continuing" >&2
  fi
fi

phase "done"
echo
echo "==> outputs for $MACHINE_TAG:"
ls -la "bench/$MACHINE_TAG/"
echo
echo "==> copy bench/$MACHINE_TAG/ back into the repository."
