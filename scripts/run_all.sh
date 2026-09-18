#!/usr/bin/env bash
# Master orchestrator for one CPU benchmarking session on the workstation.
# Captures the environment, then runs the serial, OpenMP and MPI phases, the
# OpenMP kernel-variant comparison, weak scaling and (if the tool is there)
# Intel Advisor. Every output for a machine goes under bench/$MACHINE_TAG/ so
# runs never overwrite each other. CUDA is not run here; it is done on Colab and
# Kaggle (notebooks/).
#
#   bash scripts/run_all.sh            # everything, about 3 h
#   QUICK=1 bash scripts/run_all.sh    # about 1.5 h: serial at 10000 and 12000
#                                      # only (no sub-studies), MPI at 10000
#                                      # and 12000 only
#   ADVISOR=0 bash scripts/run_all.sh  # skip the Advisor collections (10 min)
# Size lists can be overridden through the sub-scripts' variables, e.g.
#   SIZES="10000" RANKS="1 8" bash scripts/run_all_mpi.sh
#
# Rough phase times (i9-12900K, icx), full mode:
#   serial 45 min   kernelfix 2 min   OpenMP 45 min   MPI 50 min
#   weak 8 min      Advisor 10 min

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

export MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
ENVDIR="bench/$MACHINE_TAG/lab_env"
QUICK=${QUICK:-0}
echo "==> MACHINE_TAG=$MACHINE_TAG (outputs in bench/$MACHINE_TAG/) quick=$QUICK"
mkdir -p "bench/$MACHINE_TAG"
START=$(date +%s)
LOG="bench/$MACHINE_TAG/run_log.txt"
{ echo "run_all.sh $(date -u) host=$(hostname -f 2>/dev/null || hostname) quick=$QUICK"; } >> "$LOG"
phase() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - START) / 60 )) min] $*  ($(uptime 2>/dev/null | sed 's/.*load average/load average/'))" | tee -a "$LOG"; }

# Guard: refuse to build if any source carries stray NUL bytes, which would
# otherwise flood the compile with warnings.
if grep -rlP '\x00' src >/dev/null 2>&1; then
  echo "!! NUL bytes found in a source file; clean them before running:" >&2
  grep -rlP '\x00' src >&2
  exit 1
fi

# 1. environment and compute-capability capture. Run once per machine.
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
  source "$ONEAPI" > /dev/null 2>&1
  set -e; set -u
else
  phase "step 2: compilers already on PATH ($(command -v icx || command -v gcc))"
fi

# record which compilers this run actually used
{ for c in icx icc gcc mpiicx mpiicc mpicc; do
    printf '%-8s %s\n' "$c" "$(command -v "$c" 2>/dev/null || echo 'not found')"
  done; } > "$ENVDIR/compilers.txt"

# 3. serial baseline (also copies the vectorisation report into the env folder)
phase "step 3: serial"
if [ "$QUICK" = 1 ]; then
  SERIAL_BLOCKED_SIZES="${SERIAL_BLOCKED_SIZES:-10000 12000}" SERIAL_IKJ_SIZES="${SERIAL_IKJ_SIZES:-10000}" SERIAL_IJK_SIZES=" " \
  SERIAL_OPT_SWEEP=0 SERIAL_BS_SWEEP=0 bash scripts/run_all_serial.sh
else
  bash scripts/run_all_serial.sh
fi
cp -f src/serial/gemm_serial.optrpt "$ENVDIR/" 2>/dev/null || true

# 4. the four builds of the OpenMP kernel on one thread and on eight
phase "step 4: openmp kernel variants"
bash scripts/run_kernelfix.sh || echo "!! kernelfix failed; continuing" >&2

# 5. OpenMP
phase "step 5: openmp"
bash scripts/run_all_omp.sh

# 6. MPI (a failure here must not discard the serial and OpenMP CSVs)
phase "step 6: mpi"
if [ "$QUICK" = 1 ]; then
  SIZES="${SIZES:-10000 12000}" bash scripts/run_all_mpi.sh || echo "!! MPI phase failed; serial and OpenMP results are still saved" >&2
else
  bash scripts/run_all_mpi.sh || echo "!! MPI phase failed; serial and OpenMP results are still saved" >&2
fi

# 7. weak scaling, OpenMP and MPI
phase "step 7: weak scaling"
bash scripts/run_weak.sh || echo "!! weak scaling failed; continuing" >&2

# 8. Intel Advisor rooflines (serial and OpenMP; MPI too unless ADV_MPI=0)
if [ "${ADVISOR:-1}" = 1 ]; then
  phase "step 8: advisor"
  bash scripts/run_advisor.sh || echo "!! advisor failed; continuing" >&2
fi

phase "done"
echo
echo "==> outputs for $MACHINE_TAG:"
ls -la "bench/$MACHINE_TAG/"
echo
echo "==> copy bench/$MACHINE_TAG/ back into the repository."
