#!/usr/bin/env bash
# Phase 1: the sequential baseline, measured on the workstation with ICX.
# It produces four things the report needs:
#   serial.csv            time and GFLOPS for the ijk / ikj / blocked kernels
#   serial_optlevel.csv   the blocked kernel built at -O0 / -O1 / -O2 / -O3
#   serial_blocksize.csv  the blocked kernel at block sizes 32 / 64 / 128 / 256
#   gemm_serial.optrpt     the Intel vectorisation report
# The blocked kernel at the larger sizes is the BEST sequential time that every
# parallel speed-up in the project is divided by.

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT/src/serial"

# One output folder per machine so SW, laptop and Colab runs never mix.
MACHINE_TAG=${MACHINE_TAG:-$(hostname -s 2>/dev/null || echo unknown)}
OUT="$ROOT/bench/$MACHINE_TAG"
mkdir -p "$OUT"

BS=${BS:-64}

# Pin the process to a single physical core so the time is stable and not
# perturbed by the scheduler migrating it between cores.
PIN="taskset -c 0"
command -v taskset >/dev/null 2>&1 || PIN=""

# Which compiler the sub-studies below use directly (the Makefile makes the
# same choice for the main build).
CC=$(command -v icx >/dev/null 2>&1 && echo icx || echo gcc)

# 5000 and 10000 are required by the brief. 12000 and 15000 are the sizes whose
# sequential time is above the 60 s floor, so the reported baseline comes from
# those. Override the whole list with SERIAL_BLOCKED_SIZES if needed.
BLOCKED_SIZES=${SERIAL_BLOCKED_SIZES:-"5000 10000 12000 15000"}
IKJ_SIZES=${SERIAL_IKJ_SIZES:-"1000 2000 5000 10000"}
# ijk stops at 2000 in the first run; 10000 is the size that leaves the L3 and
# says whether the compiler's interchange keeps up there (section 3.2 asked).
IJK_SIZES=${SERIAL_IJK_SIZES:-"1000 2000 10000"}

# Repeat cheap runs more often; the report takes the median over trials. Every
# run also does one untimed warm-up pass first (GEMM_WARMUP, default on).
trials_for() { local n=$1; if [ "$n" -le 10000 ]; then echo 5; else echo 3; fi; }

# Build the tuned baseline.
make -s clean
make -s BS="$BS"
make -s show > "$OUT/serial_build.txt"

# 1. size sweep over the three loop orders.
echo "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes" > "$OUT/serial.csv"
for n in $BLOCKED_SIZES; do
  t=$(trials_for "$n")
  echo "==> blocked n=$n trials=$t"
  $PIN ./gemm_serial "$n" blocked "$t" | tail -n +2 >> "$OUT/serial.csv"
done
# ikj is the loop order of the given matrixmult.c; kept up to 10000 to show the gap.
for n in $IKJ_SIZES; do
  echo "==> ikj n=$n"
  $PIN ./gemm_serial "$n" ikj 3 | tail -n +2 >> "$OUT/serial.csv"
done
# ijk is the deliberately bad order; small sizes document its cost, 10000 checks
# that the compiler-interchanged binary holds up out of cache.
for n in $IJK_SIZES; do
  echo "==> ijk n=$n"
  $PIN ./gemm_serial "$n" ijk 1 | tail -n +2 >> "$OUT/serial.csv"
done

# 2. Intel vectorisation report for the report's dependency/vectorisation section.
make -s report || true
cp -f gemm_serial.optrpt "$OUT/" 2>/dev/null || true
cp -f opt.txt "$OUT/serial_gcc_vec.txt" 2>/dev/null || true

# 3. optimisation-level sweep: same kernel and size at -O0..-O3, to quantify what
#    the optimiser and -xHost vectorisation actually buy. One run per level and
#    no warm-up: -O0 alone takes over two minutes, and the table is about orders
#    of magnitude. At -O0 the ijk and ikj orders also run once at a small size,
#    the one place where no compiler interchange hides the loop-order effect.
if [ "${SERIAL_OPT_SWEEP:-1}" = 1 ]; then
  echo "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes" > "$OUT/serial_optlevel.csv"
  optn=${SERIAL_OPT_N:-5000}
  ordn=${SERIAL_O0_ORDER_N:-2000}
  for lvl in O0 O1 O2 O3; do
    # -O3 also turns on the host vectorisation flags; the lower levels stay plain.
    if [ "$lvl" = O3 ]; then
      case "$CC" in *ic*) flags="-O3 -xHost -qopt-zmm-usage=high";; *) flags="-O3 -march=native";; esac
    else
      flags="-$lvl"
    fi
    echo "==> optlevel $lvl (n=$optn)"
    $CC -std=c11 -DNDEBUG -DBS="$BS" -I../common $flags gemm_serial.c -o /tmp/gs_$lvl
    GEMM_WARMUP=0 $PIN /tmp/gs_$lvl "$optn" blocked 1 | tail -n +2 | sed "s/\"bs=/\"opt=$lvl;bs=/" >> "$OUT/serial_optlevel.csv"
    if [ "$lvl" = O0 ]; then
      for k in ijk ikj; do
        echo "==> optlevel O0 loop order $k (n=$ordn)"
        GEMM_WARMUP=0 $PIN /tmp/gs_O0 "$ordn" "$k" 1 | tail -n +2 | sed "s/\"bs=/\"opt=O0;bs=/" >> "$OUT/serial_optlevel.csv"
      done
    fi
  done
fi

# 4. block-size sweep: justifies the chosen BS=64 against 32/128/256.
if [ "${SERIAL_BS_SWEEP:-1}" = 1 ]; then
  echo "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes" > "$OUT/serial_blocksize.csv"
  bsn=${SERIAL_BS_N:-10000}
  for b in 32 64 128 256; do
    echo "==> blocksize BS=$b (n=$bsn)"
    make -s clean; make -s BS="$b" >/dev/null
    $PIN ./gemm_serial "$bsn" blocked 3 | tail -n +2 >> "$OUT/serial_blocksize.csv"
  done
  make -s clean; make -s BS="$BS" >/dev/null   # restore the chosen block size
fi

echo "==> serial done -> $OUT/serial.csv (+ optlevel, blocksize, optrpt)"
