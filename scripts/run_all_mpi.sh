#!/usr/bin/env bash
# Phase 3: the MPI variant. Sweeps the number of ranks for each size and records
# the per-phase communication/compute split in the notes column.
#
# The kernel broadcasts a full copy of B to every rank and scatters the rows of
# A, so peak memory grows with the rank count. On a single node the largest size
# is therefore capped to a rank count that fits RAM (see ranks_for).
#
# Placement. Intel MPI's rank-to-CPU map is recorded for every run
# (I_MPI_DEBUG=4; it goes to mpi_rankmap.txt, not into the CSV). On the lab's
# i9-12900K Intel MPI 2021.10 does not pin at all, with or without I_MPI_PIN,
# so the default sweep is placed by the Linux scheduler. A second sweep pins
# one rank per physical core with taskset through pinwrap.sh, P-cores first,
# the same order OMP_PLACES=cores gives the OpenMP threads; it goes to
# mpi_pinned.csv.

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT/src/mpi"

MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
OUT="$ROOT/bench/$MACHINE_TAG"
mkdir -p "$OUT"
CSV="$OUT/mpi.csv"
BS=${BS:-64}

SIZES=${SIZES:-5000 10000 12000 15000}

# Rank set per size. Smaller sizes sweep up to all logical cores; a very large
# size is capped because B is replicated on every rank. Override with RANKS=...
ranks_for() {
  local n=$1
  [ -n "${RANKS:-}" ] && { echo "$RANKS"; return; }
  if [ "$n" -ge 20000 ]; then echo "1 2 4 8"; else echo "1 2 4 8 16 24"; fi
}
trials_for() { local n=$1; if [ "$n" -le 10000 ]; then echo 5; else echo 3; fi; }

# Logical CPUs in pinning order: the 8 P-cores (one hyperthread each), then the
# 8 E-cores. From lstopo on wk000 (bench/wk000/lab_env/probe.log).
CORE_ORDER=${CORE_ORDER:-0 2 4 6 8 10 12 14 16 17 18 19 20 21 22 23}
pin_list() { echo $CORE_ORDER | tr ' ' '\n' | head -n "$1" | paste -sd, -; }

make -s clean || true
if ! make -s BS="$BS"; then
  echo "!! MPI build failed, skipping this phase" >&2
  exit 1
fi
make -s show > "$OUT/mpi_build.txt"

HDR="variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes"
echo "$HDR" > "$CSV"

# OpenMPI needs --oversubscribe to place more ranks than cores; Intel MPI and
# MPICH reject that flag and oversubscribe by default.
if [ -n "${MPIRUN_FLAGS:-}" ]; then :
elif mpirun --version 2>&1 | grep -qiE 'open[ -]?mpi'; then MPIRUN_FLAGS="--oversubscribe"
else MPIRUN_FLAGS=""; fi

MAP="$OUT/mpi_rankmap.txt"
: > "$MAP"
TMP_OUT=/tmp/mpi_out.$$; TMP_ERR=/tmp/mpi_err.$$; TMP_PIN=/tmp/mpi_pin.$$
trap 'rm -f "$TMP_OUT" "$TMP_ERR" "$TMP_PIN"' EXIT

# run_one CSV N RANKS TRIALS TAG [launcher words...]
#   Only the CSV rows (lines starting with "mpi,") go to the CSV; Intel MPI
#   prints its startup and rank map on stdout, and those lines go to the map
#   file. TAG is prefixed to the notes column; launcher words sit between
#   mpirun's options and the binary (the pin wrapper).
run_one() {
  local csv=$1 n=$2 p=$3 t=$4 tag=$5; shift 5
  echo "==> mpirun -n $p n=$n trials=$t ${tag:-default placement}"
  rm -f "$TMP_PIN"
  # shellcheck disable=SC2086
  if I_MPI_DEBUG=4 PIN_LOG="$TMP_PIN" mpirun -n "$p" $MPIRUN_FLAGS "$@" ./gemm_mpi "$n" "$t" >"$TMP_OUT" 2>"$TMP_ERR"; then
    if [ -n "$tag" ]; then grep '^mpi,' "$TMP_OUT" | sed "s/\"bs=/\"$tag;bs=/" >> "$csv"
    else grep '^mpi,' "$TMP_OUT" >> "$csv"; fi
    {
      echo "== n=$n ranks=$p ${tag:-default placement}"
      grep -h -E 'Pin cpu|^\[0\] MPI startup\(\): +[0-9]+ +[0-9]+ ' "$TMP_OUT" "$TMP_ERR" 2>/dev/null
      [ -s "$TMP_PIN" ] && { echo "taskset masks:"; sort -V "$TMP_PIN"; }
      echo
    } >> "$MAP"
  else
    echo "   !! mpirun -n $p (n=$n) failed, skipping" >&2
    sed 's/^/      /' "$TMP_ERR" >&2 || true
  fi
}

for n in $SIZES; do
  t=$(trials_for "$n")
  for p in $(ranks_for "$n"); do
    run_one "$CSV" "$n" "$p" "$t" ""
  done
done

# Pinned sweep: one rank per physical core.
if [ "${MPI_PINNED:-1}" = 1 ]; then
  PCSV="$OUT/mpi_pinned.csv"
  echo "$HDR" > "$PCSV"
  for n in ${PIN_SIZES:-10000}; do
    for p in ${PIN_RANKS:-4 8 16}; do
      PIN_CPUS="$(pin_list "$p")" I_MPI_PIN=0 \
        run_one "$PCSV" "$n" "$p" 3 "pin=core" bash "$ROOT/scripts/pinwrap.sh"
    done
  done
fi

echo "==> mpi done -> $CSV (rank maps in $MAP)"
