#!/usr/bin/env bash
# Phase 3: the MPI variant. Sweeps the number of ranks for each size and records
# the per-phase communication/compute split in the notes column.
#
# The kernel broadcasts a full copy of B to every rank and scatters the rows of
# A, so peak memory grows with the rank count. On a single node the largest size
# is therefore capped to a rank count that fits RAM (see ranks_for).

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT/src/mpi"

MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
OUT="$ROOT/bench/$MACHINE_TAG"
mkdir -p "$OUT"
CSV="$OUT/mpi.csv"
BS=${BS:-64}

SIZES=${SIZES:-"5000 10000 15000"}

# Rank set per size. Smaller sizes sweep up to all logical cores; a very large
# size is capped because B is replicated on every rank. Override with RANKS=...
ranks_for() {
  local n=$1
  [ -n "${RANKS:-}" ] && { echo "$RANKS"; return; }
  if [ "$n" -ge 20000 ]; then echo "1 2 4 8"; else echo "1 2 4 8 16 24"; fi
}
trials_for() { local n=$1; if [ "$n" -le 10000 ]; then echo 5; else echo 3; fi; }

make -s clean || true
if ! make -s BS="$BS"; then
  echo "!! MPI build failed, skipping this phase" >&2
  exit 1
fi
make -s show > "$OUT/mpi_build.txt"

echo "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes" > "$CSV"

# OpenMPI needs --oversubscribe to place more ranks than cores; Intel MPI/MPICH
# reject that flag and oversubscribe by default, so pick the right one.
if [ -n "${MPIRUN_FLAGS:-}" ]; then
  :
elif mpirun --version 2>&1 | grep -qiE 'open[ -]?mpi'; then
  MPIRUN_FLAGS="--oversubscribe"
else
  MPIRUN_FLAGS=""
fi

for n in $SIZES; do
  t=$(trials_for "$n")
  for p in $(ranks_for "$n"); do
    echo "==> mpirun -n $p n=$n trials=$t"
    # shellcheck disable=SC2086
    if mpirun -n "$p" $MPIRUN_FLAGS ./gemm_mpi "$n" "$t" >/tmp/mpi_out.$$ 2>/tmp/mpi_err.$$; then
      tail -n +2 /tmp/mpi_out.$$ >> "$CSV"
    else
      echo "   !! mpirun -n $p (n=$n) failed, skipping" >&2
      sed 's/^/      /' /tmp/mpi_err.$$ >&2 || true
    fi
  done
done
rm -f /tmp/mpi_out.$$ /tmp/mpi_err.$$

echo "==> mpi done -> $CSV"
