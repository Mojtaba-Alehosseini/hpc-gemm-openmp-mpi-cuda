#!/usr/bin/env bash
# Master orchestrator for one CPU benchmarking session on the workstation.
# Captures the environment, then runs the serial, OpenMP and MPI phases. Every
# output for a machine goes under bench/$MACHINE_TAG/ so runs never overwrite.
# CUDA is not run here; it is done on Colab (scripts/run_colab.sh).

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

export MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
ENVDIR="bench/$MACHINE_TAG/lab_env"
echo "==> MACHINE_TAG=$MACHINE_TAG (outputs in bench/$MACHINE_TAG/)"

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
echo "==> step 1: environment capture"
mkdir -p "$ENVDIR"
bash scripts/lab_probe.sh > "$ENVDIR/probe.log" 2>&1

# 2. Intel oneAPI. setvars.sh reads unset shell variables, which is fatal under
#    "set -u", so relax the strict flags only while sourcing it.
ONEAPI=${ONEAPI_SETVARS:-/opt/intel/oneapi/setvars.sh}
if [ -f "$ONEAPI" ]; then
  echo "==> step 2: sourcing $ONEAPI"
  set +u; set +e
  # shellcheck disable=SC1090
  source "$ONEAPI" > "$ENVDIR/setvars.log" 2>&1
  set -e; set -u
else
  echo "==> step 2: no oneAPI setvars.sh found, using compilers already on PATH"
fi

# record which compilers this run actually used
{ for c in icx icc gcc mpiicx mpiicc mpicc; do
    printf '%-8s %s\n' "$c" "$(command -v "$c" 2>/dev/null || echo 'not found')"
  done; } > "$ENVDIR/compilers.txt"

# 3. serial baseline (also copies the vectorisation report into the env folder)
echo "==> step 3: serial"
bash scripts/run_all_serial.sh
cp -f src/serial/gemm_serial.optrpt "$ENVDIR/" 2>/dev/null || true

# 4. OpenMP
echo "==> step 4: openmp"
bash scripts/run_all_omp.sh

# 5. MPI (a failure here must not discard the serial and OpenMP CSVs)
echo "==> step 5: mpi"
bash scripts/run_all_mpi.sh || echo "!! MPI phase failed; serial and OpenMP results are still saved" >&2

echo
echo "==> done. Outputs for $MACHINE_TAG:"
ls -la "bench/$MACHINE_TAG/"
