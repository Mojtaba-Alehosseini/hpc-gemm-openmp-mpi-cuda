#!/usr/bin/env bash
# Phase 3: the MPI variant. Sweeps the number of ranks for each size and records
# the per-phase communication/compute split in the notes column.
#
# The kernel broadcasts a full copy of B to every rank and scatters the rows of
# A, so peak memory grows with the rank count. On a single node the largest size
# is therefore capped to a rank count that fits RAM (see ranks_for).
#
# Two things the first run did not record. Intel MPI's rank-to-CPU map is now
# captured for every run (I_MPI_DEBUG=4, written to mpi_rankmap.txt instead of
# stdout so the CSV stays clean), because section 5.2 could only say the
# 16-rank collapse was "consistent with" ranks landing on E-cores. And a second,
# pinned sweep (MPI_PINNED=1, one rank per physical core in lstopo order, so
# ranks 0-7 sit on the P-cores) goes to mpi_pinned.csv, the MPI counterpart of
# the OMP_PLACES=cores binding the OpenMP runs always had.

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

MAP="$OUT/mpi_rankmap.txt"
: > "$MAP"

# one measured configuration -> CSV rows, plus the rank map when Intel MPI
# provides one. Extra env goes in front of mpirun (Intel MPI forwards it).
run_one() { # csv n ranks trials tag [env...]
  local csv=$1 n=$2 p=$3 t=$4 tag=$5; shift 5
  echo "==> mpirun -n $p n=$n trials=$t $tag"
  rm -f /tmp/mpi_dbg.$$
  # shellcheck disable=SC2086
  if env "$@" I_MPI_DEBUG=4 I_MPI_DEBUG_OUTPUT=/tmp/mpi_dbg.$$ \
       mpirun -n "$p" $MPIRUN_FLAGS ./gemm_mpi "$n" "$t" >/tmp/mpi_out.$$ 2>/tmp/mpi_err.$$; then
    if [ -n "$tag" ]; then tail -n +2 /tmp/mpi_out.$$ | sed "s/\"bs=/\"$tag;bs=/" >> "$csv"
    else tail -n +2 /tmp/mpi_out.$$ >> "$csv"; fi
    if [ -s /tmp/mpi_dbg.$$ ]; then
      { echo "== n=$n ranks=$p $tag"; grep -E 'Rank +Pid|^\[0\] MPI startup\(\): +[0-9]+ +[0-9]+|I_MPI_PIN|Pin cpu' /tmp/mpi_dbg.$$; echo; } >> "$MAP"
    fi
  else
    echo "   !! mpirun -n $p (n=$n) failed, skipping" >&2
    sed 's/^/      /' /tmp/mpi_err.$$ >&2 || true
  fi
}

for n in $SIZES; do
  t=$(trials_for "$n")
  for p in $(ranks_for "$n"); do
    run_one "$CSV" "$n" "$p" "$t" ""
  done
done

# Pinned contrast: one rank per physical core, so 8 ranks are the 8 P-cores and
# ranks 9-16 the E-cores, the same placement the OpenMP sweep has.
if [ "${MPI_PINNED:-1}" = 1 ]; then
  PCSV="$OUT/mpi_pinned.csv"
  echo "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes" > "$PCSV"
  for n in ${PIN_SIZES:-10000}; do
    for p in ${PIN_RANKS:-"4 8 16"}; do
      run_one "$PCSV" "$n" "$p" 3 "pin=core" I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
    done
  done
fi
rm -f /tmp/mpi_out.$$ /tmp/mpi_err.$$ /tmp/mpi_dbg.$$

echo "==> mpi done -> $CSV (rank maps in $MAP)"
