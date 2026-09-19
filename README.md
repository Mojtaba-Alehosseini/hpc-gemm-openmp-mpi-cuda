# Dense Matrix Multiplication Across Four Parallel Paradigms

**Sequential, OpenMP, MPI and CUDA implementations of double-precision GEMM, measured on an
Intel i9-12900K, a Tesla T4 and a Tesla P100.**

MSc High Performance Computing project, DIBRIS, University of Genoa.
Author: Mojtaba Alehosseini.

[**Report (PDF, 31 pages)**](report/report.pdf) · [LaTeX source](report/report.tex) ·
[Raw measurements](bench) · [Notebooks](notebooks)

---

## Overview

The kernel is `C = A x B` for square double-precision matrices, implemented five ways: a
sequential kernel in three loop orders plus a cache-blocked version, an OpenMP variant, an
MPI variant, and a CUDA kernel in naive and shared-memory tiled forms, with `cublasDgemm` as
the library reference. Every implementation validates its result against a closed-form
checksum and writes one CSV row per trial. Every number in the report is a median over
trials and can be traced to a committed file under [`bench/`](bench).

The CPU experiments ran on a lab workstation (Intel i9-12900K, Intel oneAPI icx 2023.2 and
Intel MPI 2021.10) over two sessions. The GPU experiments ran on a Tesla T4 on two
independent platforms (Google Colab and Kaggle) and on a Tesla P100 (Kaggle).

## Results

| Paradigm | Configuration | n | GFLOP/s | Speed-up |
|---|---|---|---|---|
| Sequential | blocked, BS=64, 1 core | 12000 | 46.09 | 1.00x |
| OpenMP | 16 threads, guided schedule | 12000 | **378.5** | **8.21x** |
| MPI | 8 ranks, default placement | 12000 | 276.3 | 5.99x |
| MPI | 8 ranks, one rank per P-core | 10000 | 329.8 | 7.16x |
| CUDA, Tesla T4 | tiled, BLOCK=32, kernel only | 20000 | 232.0 | 5.03x |
| CUDA, Tesla T4 | tiled, BLOCK=32, end-to-end | 20000 | 225.1 | 4.88x |
| CUDA, Tesla P100 | tiled, BLOCK=16, kernel only | 20000 | **1264.7** | **27.4x** |
| CUDA, Tesla P100 | tiled, BLOCK=16, end-to-end | 20000 | 1083.1 | 23.5x |

Speed-ups are relative to the best sequential kernel at the smallest problem size whose
sequential run clears the 60-second floor set by the brief (n=12000, 74.98 s). The two CPU
sessions live in `bench/wk000` and `bench/wk000_sep`; the report states which table comes
from which session and why the OpenMP run of the first session was replaced.

## Key findings

**The compiler had already done most of the sequential work.** The textbook `ijk` versus
`ikj` collapse does not appear: at `-O3 -xHost` the two loop orders land within 0.5% of
each other. The optimisation report explains why in one line, `remark #25444: Loopnest
interchanged: ( 1 2 3 ) --> ( 1 3 2 )`, and icx also cache-blocks the plain loops by 64,
the same factor as the hand-written tiling. The 28x from `-O0` to `-O3` is the real
sequential result. The blocked kernel reaches 72% of the single-core FP64 FMA ceiling that
Intel Advisor measured on this machine (63.77 GFLOP/s, which is 4 doubles x 2 FMA units x
2 FLOP x 4.02 GHz).

**On a hybrid CPU, one scheduling clause is worth 2.3x.** The i9-12900K pairs 8
performance cores with 8 efficiency cores. Under a static schedule every thread receives an
equal slice, so the P-cores idle at the barrier while the E-cores finish, and 16 threads run
slower than 8: 340.6 GFLOP/s falls to 173.8. A `guided` schedule recovers 399.6, which is
93% of the summed per-core capability (8 x 42.6 + 8 x 10.9 = 428). The collapse is shown
not to be hyper-threading, memory bandwidth or an Amdahl limit, from committed evidence.
Intel Advisor places the 8-thread OpenMP kernel at 90.5% of the 8-core FMA roof. MPI has no
schedule clause, and on this machine Intel MPI does not pin ranks at all (the committed rank
map shows every rank on all 24 CPUs); pinning one rank per P-core with `taskset` takes 8
ranks from 286 to 330 GFLOP/s, level with OpenMP.

**The Tesla T4 loses to the CPU, and the P100 explains why.** At a common n=10000,
kernel only, OpenMP reaches 399.6 GFLOP/s and pinned MPI 329.8 against the T4's 230.4. The
GPU implementation is not at fault: the T4 kernel runs at 91% of the card's FP64 peak, and
`cublasDgemm` on the same card reaches 99% (252 GFLOP/s), so the hand-written kernel is
within 8% of the vendor library. Turing executes FP64 at 1:32 of FP32. The same source file
on a P100 (FP64 at 1:2) reaches 27.4x instead of 5.03x.

**A registered prediction test of the roofline model.** Before the P100 sweep ran, five
predictions were computed from the device query and committed to
[`bench/kaggle_p100/p100_predictions.json`](bench/kaggle_p100/p100_predictions.json). Two
passed. The three failures expose a ceiling the simple roofline model does not contain
(shared-load issue rate), which was invisible on the card the kernel was developed against.

## Notebooks

The three CUDA notebooks are committed with their outputs intact: device query,
`nvidia-smi`, the block-size sweeps, the profiler runs, the cuBLAS reference and the
registered P100 predictions.

| Notebook | Device | Open |
|---|---|---|
| `gemm_cuda_T4.ipynb` | Colab T4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mojtaba-Alehosseini/hpc-gemm-openmp-mpi-cuda/blob/main/notebooks/gemm_cuda_T4.ipynb) |
| `gemm_cuda_kaggle_T4.ipynb` | Kaggle T4 | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Mojtaba-Alehosseini/hpc-gemm-openmp-mpi-cuda/blob/main/notebooks/gemm_cuda_kaggle_T4.ipynb) |
| `gemm_cuda_kaggle_P100.ipynb` | Kaggle P100 | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Mojtaba-Alehosseini/hpc-gemm-openmp-mpi-cuda/blob/main/notebooks/gemm_cuda_kaggle_P100.ipynb) |

On Kaggle, select the matching accelerator in the session settings; each notebook asserts
the device it expects. Hardware counter collection with `ncu` works on Colab only. Kaggle
denies GPU counter access (`ERR_NVGPUCTRPERM`), so every counter-derived number in the
report comes from the Colab run.

## Repository layout

```
src/
  serial/      three loop orders + cache-blocked kernel, with icx optimisation reports (*.optrpt)
  openmp/      the blocked kernel in its own function, parallel over the block row loop
  mpi/         broadcast B, scatter row blocks of A, gather C
  cuda/        naive + templated shared-memory tiled kernels, cuBLAS reference, device query
  common/      timing, CSV emission, validation
scripts/       run_all.sh and the phase scripts run_all_{serial,omp,mpi}.sh, run_kernelfix.sh
               (four builds of the OpenMP kernel), run_weak.sh, run_advisor.sh, pinwrap.sh
               (one MPI rank per core), lab_probe.sh, make_charts.py
bench/
  wk000/       first lab session: sequential kernels and sub-studies, MPI at 5000/10000/15000,
               Advisor exports, lscpu/lstopo probe
  wk000_sep/   second lab session: OpenMP sweeps, MPI at 10000/12000 with the rank map,
               the pinned MPI sweep, weak scaling, the four OpenMP builds, Advisor exports
  colab_t4/    Colab T4 sweep, ncu counters, host baseline, cuBLAS reference
  kaggle_t4/   Kaggle T4 reproduction and cuBLAS reference
  kaggle_p100/ Kaggle P100 sweep and registered predictions
notebooks/     the three CUDA notebooks, outputs intact
report/
  report.tex   the report (LaTeX source)
  report.pdf   the same, built with pdflatex
  figs/        every figure in the report
```

## Reproducing

```bash
# CPU (requires Intel oneAPI: icx + Intel MPI)
bash scripts/lab_probe.sh        # hardware and toolchain capture -> bench/<host>/lab_env/
bash scripts/run_all.sh          # serial + OpenMP + MPI + weak scaling + Advisor -> bench/<host>/
bash scripts/run_all_mpi.sh      # MPI only: default placement and one rank per core

# GPU: open a notebook above in Colab or Kaggle and run all cells.

# Figures (requires pandas + matplotlib)
python scripts/make_charts.py    # regenerates every chart in report/figs/ from bench/

# Report
cd report && pdflatex report.tex && pdflatex report.tex
```

`make_charts.py` reads only the committed CSVs, so every chart in the report can be
regenerated from the raw data. The two exceptions are the Advisor rooflines of sections 3.4
and 4.1, which are browser screenshots of the committed
[`bench/wk000/advisor/serial/roofline.html`](bench/wk000/advisor/serial/roofline.html) and
[`bench/wk000_sep/advisor/openmp/roofline.html`](bench/wk000_sep/advisor/openmp/roofline.html).

All kernels take a compile-time tile size; `make BS=128` overrides the default of 64.

## Hardware

| | Lab workstation | Colab T4 | Kaggle T4 | Kaggle P100 |
|---|---|---|---|---|
| Device | Intel i9-12900K (Alder Lake) | Tesla T4 | Tesla T4 | Tesla P100-PCIE-16GB |
| Cores / SMs | 8 P-cores + 8 E-cores, 24 threads | 40 SMs | 40 SMs | 56 SMs |
| Compute capability | n/a | 7.5 | 7.5 | 6.0 |
| FP64 peak | 63.77 GFLOP/s per core (Advisor, measured) | 254.4 GFLOP/s | 254.4 GFLOP/s | 4761.3 GFLOP/s |
| FP64 : FP32 | n/a | 1:32 | 1:32 | 1:2 |
| Vector ISA | AVX2 + FMA (AVX-512 fused off on this part) | n/a | n/a | n/a |
| Toolchain | icx 2023.2.1, Intel MPI 2021.10, Intel Advisor | nvcc 12.8 | nvcc 12.8 | nvcc 12.8 |

## License

Coursework, shared for reference. Please do not submit it as your own.
