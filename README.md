# Dense matrix multiplication across four parallel paradigms

Double-precision dense GEMM (`C = A x B`) implemented five ways and measured end to end:
a sequential kernel in three loop orders plus a cache-blocked version, an OpenMP variant,
an MPI variant, and a CUDA kernel in naive and shared-memory tiled forms. The CPU work ran
on an Intel i9-12900K lab workstation; the GPU work ran on a Tesla T4 (twice, on two
different platforms) and a Tesla P100.

MSc High Performance Computing project, DIBRIS, University of Genoa.

**[Read the full report (PDF, 31 pp)](report/report.pdf)**, built from
[`report/report.tex`](report/report.tex). Every number in it is traceable to a file
committed under [`bench/`](bench).

## Headline results

| Paradigm | Configuration | n | GFLOP/s | Speed-up |
|---|---|---|---|---|
| Sequential | blocked, BS=64, 1 core | 12000 | 46.09 | 1.00x |
| OpenMP | 16 threads, guided | 12000 | **378.5** | **8.21x** |
| MPI | 8 ranks, default placement | 12000 | 276.3 | 5.99x |
| MPI | 8 ranks, one per P-core | 10000 | 329.8 | 7.16x |
| CUDA, Tesla T4 | tiled, BLOCK=32, kernel only | 20000 | 232.0 | 5.03x |
| CUDA, Tesla T4 | tiled, BLOCK=32, end-to-end | 20000 | 225.1 | 4.88x |
| CUDA, Tesla P100 | tiled, BLOCK=16, kernel only | 20000 | **1264.7** | **27.4x** |
| CUDA, Tesla P100 | tiled, BLOCK=16, end-to-end | 20000 | 1083.1 | 23.5x |

Speed-ups divide by the best sequential kernel at the smallest problem size whose
sequential run clears the 60-second floor the brief requires (n=12000, 74.98 s). Every
value is a median over trials, never a best-of. The CPU numbers come from two lab
sessions on the same workstation (`bench/wk000`, July; `bench/wk000_sep`, September);
the report says which table comes from which, and why the July OpenMP run was replaced.

## Three findings

**The compiler had already done most of the sequential work.** The textbook `ijk`-versus-`ikj`
collapse never appeared: at `-O3 -xHost` the two orders land within 0.5% of each other. The
optimisation report explains why in one line: `remark #25444: Loopnest interchanged:
( 1 2 3 ) --> ( 1 3 2 )`. icx also cache-blocks the plain loops by 64, the same factor as
the hand-written tiling. The 28x from `-O0` to `-O3` is the real sequential result, and
almost none of it is mine.

**A hybrid CPU turns a scheduling clause into a 2.3x.** The i9-12900K pairs 8 performance
cores with 8 efficiency cores. With a static schedule, every thread gets an equal slice and
the P-cores idle at the barrier waiting for the E-cores, so 16 threads run *slower* than 8:
340.6 GFLOP/s drops to 173.8. Switching to `guided` recovers it to 399.6, which is 93% of
the sum of what the cores can deliver (8 x 42.6 + 8 x 10.9 = 428). The collapse is provably
not hyper-threading, not memory bandwidth, and not an Amdahl limit; the report rules out all
three from committed evidence. MPI has no schedule clause, and on this machine Intel MPI does
not pin ranks at all (the rank map shows every rank on all 24 CPUs), so the Linux scheduler
decides where they run; pinning one rank per P-core with `taskset` takes 8 ranks from 286
to 330 GFLOP/s, level with OpenMP.

**The Tesla T4 loses to the CPU, and the P100 explains why.** At a common n=10000,
kernel-only, OpenMP reaches 399.6 GFLOP/s and pinned MPI 329.8 against the T4's 230.4. This
is not a bad GPU implementation: the T4 kernel runs at 91% of what the card can physically
do in double precision, and `cublasDgemm` on the same card reaches 99% (252 GFLOP/s), so the
hand-written kernel is within 8% of the library. Turing simply runs FP64 at 1:32. Same source file on a P100 (FP64
at 1:2) reaches 27.4x instead of 5.03x. The GPU was never the problem, the precision was.

The P100 run was set up as a registered experiment: five predictions were written to
[`bench/kaggle_p100/p100_predictions.json`](bench/kaggle_p100/p100_predictions.json) and
computed from the device query *before* the sweep ran. Two passed. The three failures are
the most useful part of the project: they exposed a ceiling the roofline model does not
contain (shared-load issue rate), invisible on the card the kernel was developed against.

## Notebooks: open in Colab or Kaggle

The three CUDA notebooks are committed with their outputs intact, including the device
query, `nvidia-smi`, the profiler failures, and the registered P100 predictions.

| Notebook | Device | Open |
|---|---|---|
| `gemm_cuda_T4.ipynb` | Colab T4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mojtaba-Alehosseini/hpc-gemm-openmp-mpi-cuda/blob/main/notebooks/gemm_cuda_T4.ipynb) |
| `gemm_cuda_kaggle_T4.ipynb` | Kaggle T4 | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Mojtaba-Alehosseini/hpc-gemm-openmp-mpi-cuda/blob/main/notebooks/gemm_cuda_kaggle_T4.ipynb) |
| `gemm_cuda_kaggle_P100.ipynb` | Kaggle P100 | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Mojtaba-Alehosseini/hpc-gemm-openmp-mpi-cuda/blob/main/notebooks/gemm_cuda_kaggle_P100.ipynb) |

On Kaggle, pick the matching accelerator in the session settings (T4 or P100); the
notebook asserts the device it expects. Counter collection (`ncu`) works on Colab only;
Kaggle denies GPU counter access with `ERR_NVGPUCTRPERM`, which is why every
counter-derived number in the report comes from the Colab run.

## Repository layout

```
src/
  serial/     three loop orders + cache-blocked kernel, with icx optimisation reports (*.optrpt)
  openmp/     same blocked kernel in its own function, parallel over the block row-loop
  mpi/        bcast B, scatter row blocks of A, gather C
  cuda/       naive + templated shared-memory tiled kernels, a cuBLAS reference, and a device query
  common/     timing, CSV emission, validation
scripts/      run_all.sh and the phase scripts run_all_{serial,omp,mpi}.sh, run_kernelfix.sh
              (four builds of the OpenMP kernel), run_weak.sh, run_advisor.sh, pinwrap.sh
              (one MPI rank per core), lab_probe.sh, make_charts.py
bench/
  wk000/      July session: sequential kernels and sub-studies, MPI at 5000/10000/15000,
              Advisor exports, lscpu/lstopo probe, the July OpenMP run
  wk000_sep/  September session: OpenMP sweeps, MPI at 10000/12000 with the rank map,
              the pinned MPI sweep, weak scaling, the four OpenMP builds, Advisor exports
  colab_t4/   Colab T4 sweep, ncu counters, nvprof failure, host baseline, cuBLAS reference
  kaggle_t4/  Kaggle T4 reproduction
  kaggle_p100/ Kaggle P100 sweep + registered predictions
notebooks/    the three CUDA notebooks, outputs intact
report/
  report.tex  the report (LaTeX source)
  report.pdf  the same, built with pdflatex
  figs/       every figure in it
```

## Reproducing

```bash
# CPU (needs Intel oneAPI: icx + Intel MPI)
bash scripts/lab_probe.sh                  # capture hardware/toolchain into bench/<host>/lab_env/
bash scripts/run_all.sh                    # serial + OpenMP + MPI + weak scaling + Advisor -> bench/<host>/
bash scripts/run_all_mpi.sh                # MPI only (default placement and one rank per core)

# GPU: open a notebook above in Colab or Kaggle and run all cells.

# Charts (needs pandas + matplotlib)
python scripts/make_charts.py              # regenerates every chart in report/figs/ from bench/
```

`make_charts.py` reads only the committed CSVs of the two sessions, so every chart in the
report can be regenerated from the raw data. The two figures it does not draw are the
rooflines of sections 3.4 and 4.1, which are browser screenshots of the committed
[`bench/wk000/advisor/serial/roofline.html`](bench/wk000/advisor/serial/roofline.html) and
[`bench/wk000_sep/advisor/openmp/roofline.html`](bench/wk000_sep/advisor/openmp/roofline.html).

Kernels take a compile-time tile size: `make BS=128` overrides the default 64.

## Hardware

| | Lab workstation | Colab T4 | Kaggle T4 | Kaggle P100 |
|---|---|---|---|---|
| Device | Intel i9-12900K (Alder Lake) | Tesla T4 | Tesla T4 | Tesla P100-PCIE-16GB |
| Cores / SMs | 8 P-cores + 8 E-cores, 24 threads | 40 SMs | 40 SMs | 56 SMs |
| Compute capability | n/a | 7.5 | 7.5 | 6.0 |
| FP64 peak | 63.77 GFLOP/s per core (Advisor, measured) | 254.4 GFLOP/s | 254.4 | 4761.3 |
| FP64 : FP32 | n/a | 1:32 | 1:32 | 1:2 |
| Vector ISA | AVX2 + FMA (AVX-512 is fused off on this part) | n/a | n/a | n/a |

## License

Coursework, shared for reference. Please don't submit it as your own.
