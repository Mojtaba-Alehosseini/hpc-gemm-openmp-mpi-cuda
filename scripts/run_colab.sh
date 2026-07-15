#!/usr/bin/env bash
# Colab test driver (Google Colab, Tesla T4). Produces everything the GPU side
# of the report needs:
#   lab_env/devicequery.txt   the GPU compute capability (name, CC, SMs, memory)
#   serial_colab.csv          the gcc sequential baseline the GPU speed-up uses
#   cuda.csv                  the CUDA block x size sweep (naive and tiled)
# Run it from the project root inside a Colab runtime with a T4 selected:
#   bash scripts/run_colab.sh
# The sequential reference uses gcc (the brief requires gcc on Colab); the CUDA
# code is built with nvcc for compute capability 7.5.

set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

MACHINE_TAG=${MACHINE_TAG:-colab_t4}
OUT="$ROOT/bench/$MACHINE_TAG"
mkdir -p "$OUT/lab_env"

# 0. Compute-capability capture.
nvidia-smi        > "$OUT/lab_env/nvidia_smi.txt" 2>&1 || echo "no nvidia-smi" >&2
nvcc --version    > "$OUT/lab_env/nvcc_version.txt" 2>&1 || true
# Prefer the course devicequery sample if its path is given, else a minimal
# equivalent that queries the same device properties.
if [ -n "${DEVICEQUERY_SRC:-}" ] && [ -f "${DEVICEQUERY_SRC:-}" ]; then
  nvcc -arch=sm_75 "$DEVICEQUERY_SRC" -o /tmp/devicequery 2>/dev/null \
    && /tmp/devicequery > "$OUT/lab_env/devicequery.txt" 2>&1 || true
else
  cat > /tmp/dq.cu <<'CU'
#include <cstdio>
#include <cuda_runtime.h>
int main(){
  int nd; cudaGetDeviceCount(&nd);
  for(int d=0; d<nd; ++d){
    cudaDeviceProp p; cudaGetDeviceProperties(&p, d);
    printf("Device %d: %s\n  compute capability: %d.%d\n  multiprocessors (SMs): %d\n"
           "  global memory: %.2f GB\n  max threads/block: %d\n  warp size: %d\n",
           d, p.name, p.major, p.minor, p.multiProcessorCount,
           p.totalGlobalMem/1e9, p.maxThreadsPerBlock, p.warpSize);
  }
  return 0;
}
CU
  nvcc -arch=sm_75 /tmp/dq.cu -o /tmp/dq 2>/dev/null \
    && /tmp/dq > "$OUT/lab_env/devicequery.txt" 2>&1 || true
fi
cat "$OUT/lab_env/devicequery.txt" 2>/dev/null || true

# 1. gcc sequential baseline. Pin to one core; use a size whose time is above
#    the 60 s floor so it is a valid reference.
PIN="taskset -c 0"; command -v taskset >/dev/null 2>&1 || PIN=""
gcc -std=c11 -O3 -march=native -funroll-loops -DNDEBUG -DBS=64 -Isrc/common \
    src/serial/gemm_serial.c -o /tmp/serial_gcc -lm
echo "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes" > "$OUT/serial_colab.csv"
for n in ${COLAB_SERIAL_SIZES:-"10000"}; do
  echo "==> gcc serial blocked n=$n"
  $PIN /tmp/serial_gcc "$n" blocked 3 | tail -n +2 | sed 's/^serial,/serial_colab,/' >> "$OUT/serial_colab.csv"
done

# 2. Build the CUDA code for the T4.
( cd src/cuda && make -s clean && make -s ARCH=sm_75 )
CUDA_BIN="$ROOT/src/cuda/gemm_cuda"

# 3. CUDA block x size sweep. tiled is swept over blocks 8/16/32 at every size;
#    naive is the slow global-memory reference and is only run at the smaller
#    sizes. Every kernel writes a kernel-only and an end-to-end row per trial.
echo "variant,kernel,n,threads,trial,time_s,gflops,checksum_ok,notes" > "$OUT/cuda.csv"
SIZES=${CUDA_SIZES:-"5000 10000 15000 20000"}
TRIALS=${CUDA_TRIALS:-5}
for n in $SIZES; do
  if [ "$n" -le 10000 ]; then
    echo "==> naive n=$n block=16"
    "$CUDA_BIN" "$n" naive 16 3 2>>"$OUT/cuda_gpuinfo.txt" | tail -n +2 >> "$OUT/cuda.csv"
  fi
  for b in 8 16 32; do
    echo "==> tiled n=$n block=$b"
    "$CUDA_BIN" "$n" tiled "$b" "$TRIALS" 2>>"$OUT/cuda_gpuinfo.txt" | tail -n +2 >> "$OUT/cuda.csv"
  done
done

# 4. Profiling for the roofline arithmetic-intensity discussion. nvprof does not
#    support the T4 (compute capability 7.5), so use Nsight Compute (ncu); fall
#    back to nvidia-smi dmon if ncu is unavailable.
if command -v ncu >/dev/null 2>&1; then
  ncu --set full "$CUDA_BIN" 10000 tiled 32 1 > "$OUT/cuda_ncu.txt" 2>&1 || true
else
  ( nvidia-smi dmon -d 1 -c 20 > "$OUT/cuda_dmon.txt" 2>&1 & smi=$!
    "$CUDA_BIN" 10000 tiled 32 1 >/dev/null 2>&1; kill $smi 2>/dev/null ) || true
fi

echo "==> colab done -> $OUT (serial_colab.csv, cuda.csv, lab_env/devicequery.txt)"
