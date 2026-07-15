#!/usr/bin/env bash
# lab_probe.sh: one-shot environment capture, run once per machine.
# It records the CPU/GPU compute capability and toolchain versions that the
# report must describe for each resource. Everything here is read-only.
#
# Usage:
#   bash scripts/lab_probe.sh > bench/lab_env/probe.log 2>&1

set +e   # never bail; we want partial output even if something is missing
export LC_ALL=C

banner() { echo; echo "==================== $* ===================="; echo; }

banner "DATE / HOST"
date -u
hostname -f 2>/dev/null || hostname
whoami
uname -a

banner "OS / DISTRO"
cat /etc/os-release 2>/dev/null
lsb_release -a 2>/dev/null

banner "CPU TOPOLOGY (lscpu)"
lscpu

banner "CPU TOPOLOGY (lstopo, text)"
lstopo --of txt 2>/dev/null || echo "lstopo not installed (apt-get install hwloc)"

banner "/proc/cpuinfo (first core)"
awk '/^processor/ {p++} p<2 {print}' /proc/cpuinfo

banner "MEMORY"
free -h
echo
echo "----- NUMA -----"
numactl --hardware 2>/dev/null || echo "numactl not installed"

banner "ULIMITS"
ulimit -a

banner "CORES / THREADS"
echo "nproc            = $(nproc)"
echo "nproc --all      = $(nproc --all)"
echo "physical cores   = $(lscpu | awk '/^Core\(s\) per socket:/ {c=$NF} /^Socket\(s\):/ {s=$NF} END{print c*s}')"
echo "logical threads  = $(lscpu | awk '/^CPU\(s\):/ {print $NF; exit}')"

banner "COMPILER TOOLCHAINS"
echo "----- Intel oneAPI ----"
icx --version 2>/dev/null
icc --version 2>/dev/null
echo
echo "----- GCC ----"
gcc --version 2>/dev/null
echo
echo "----- Clang ----"
clang --version 2>/dev/null
echo
echo "----- Intel MPI ----"
mpiicc --version 2>/dev/null
mpiicx --version 2>/dev/null
mpirun --version 2>/dev/null | head -5
echo
echo "----- OpenMPI / MPICH ----"
mpicc --version 2>/dev/null | head -5
which mpirun
which mpiexec
echo
echo "----- CUDA ----"
nvcc --version 2>/dev/null
which nvprof
which ncu
echo
echo "----- OpenMP version reported by compilers ----"
echo '#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
int main(){ printf("openmp=%d\n", _OPENMP); return 0; }
#else
int main(){ printf("no openmp\n"); return 0; }
#endif' > /tmp/omp_v.c
gcc -fopenmp /tmp/omp_v.c -o /tmp/omp_v 2>/dev/null && /tmp/omp_v
icx -qopenmp /tmp/omp_v.c -o /tmp/omp_v_icx 2>/dev/null && /tmp/omp_v_icx
rm -f /tmp/omp_v /tmp/omp_v_icx /tmp/omp_v.c

banner "GPU (if any)"
nvidia-smi 2>/dev/null || echo "no nvidia-smi"
nvidia-smi -L 2>/dev/null
echo
echo "----- AMD ROCm -----"
rocminfo 2>/dev/null | head -40 || echo "no rocminfo"

banner "INTEL ONEAPI SETVARS PATH"
ls /opt/intel/oneapi/setvars.sh 2>/dev/null
ls /opt/intel/oneapi/compiler/ 2>/dev/null

banner "ENV (relevant variables only)"
env | grep -E '^(OMP_|MPI|I_MPI|MKL|INTEL|CUDA|PATH|LD_LIBRARY_PATH|LIBOMP)' | sort

banner "DONE"
echo "If you can, also run the CUDA devicequery binary from"
echo "    Course materials/devicequery/devicequery.cu"
echo "and paste its output below."
