#!/usr/bin/env python3
"""Regenerate every chart in report/figs/ from the CSVs under bench/.

(One report figure is not drawn here: the section 3.4 roofline is a browser
screenshot of bench/wk000/advisor/serial/roofline.html, committed as
report/figs/fig05_advisor_roofline_screenshot.png.)

Aggregation policy, applied uniformly:
  * The value plotted for a configuration is the MEDIAN over its trials.
    (With two trials the median equals their mean.) Nothing here takes the
    best-of-trials: the brief's "best sequential execution time" rule is about
    which kernel serves as the speed-up reference, not about trial selection.
  * The speed-up denominator is the best sequential kernel at the smallest
    size whose sequential run clears the brief's 60-second floor:
    blocked, BS=64, n=12000 -> 46.09 GFLOP/s (74.98 s).

Run from anywhere: paths resolve relative to this file.
"""
import csv
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
# the CPU results directory (one per lab session); BENCH_HOST=wk005 selects another
HOST = os.environ.get("BENCH_HOST", "wk000")
FIGS = ROOT / "report" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

DPI = 120

# Fixed series -> colour map (tab10), identical across every figure so a
# series keeps its identity from chart to chart.
C = dict(blue="#1f77b4", orange="#ff7f0e", green="#2ca02c", red="#d62728",
         gray="#7f7f7f")


def load(path):
    """Read a bench CSV and split the key=value notes field into columns."""
    df = pd.read_csv(path)
    kv = (df["notes"].fillna("").str.strip('"').str.split(";")
          .apply(lambda ps: dict(p.split("=", 1) for p in ps if "=" in p)))
    return pd.concat([df, pd.DataFrame(list(kv), index=df.index)], axis=1)


def median_over_trials(df, keys, col="gflops"):
    return df.groupby(keys)[col].median()


def save(fig, name):
    fig.savefig(FIGS / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


def style(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- data
ser = load(BENCH / HOST / "serial.csv")
SER = median_over_trials(ser, ["kernel", "n"])
SER_T = median_over_trials(ser, ["kernel", "n"], col="time_s")
BASE = SER[("blocked", 12000)]          # 46.09 GFLOP/s, n=12000, 74.98 s

omp = load(BENCH / HOST / "openmp.csv")
omp["schedule"] = omp["schedule"].fillna("static")
omp["firsttouch"] = omp["firsttouch"].astype(int)

mpi = load(BENCH / HOST / "mpi.csv")
for c in ("t_bcast", "t_scatter", "t_compute", "t_gather"):
    mpi[c] = mpi[c].astype(float)
mpi["t_comm"] = mpi.t_bcast + mpi.t_scatter + mpi.t_gather

PEAK = {"colab_t4": 254.4, "kaggle_t4": 254.4, "kaggle_p100": 4761.3}
CUDA = {}
for plat in PEAK:
    c = load(BENCH / plat / "cuda.csv")
    c = c[c.timing == "kernel"].copy()
    c["t_kernel"] = c["t_kernel"].astype(float)
    c["t_e2e"] = c["t_e2e"].astype(float)
    c["block"] = c["block"].astype(int)
    g = c.groupby(["kernel", "block", "n"]).agg(tk=("t_kernel", "median"),
                                                te=("t_e2e", "median"))
    n = g.index.get_level_values("n").astype(float)
    g["gk"] = 2 * n ** 3 / g.tk / 1e9
    g["ge"] = 2 * n ** 3 / g.te / 1e9
    g["xfer"] = (g.te - g.tk) / g.te * 100
    CUDA[plat] = g

# Advisor ceilings, verbatim from bench/wk000/advisor/serial/roofline.html.
ADV = dict(fma=63.767, vadd=31.902, sadd=7.976,
           l1=381.97, l2=164.21, l3=40.556, dram=19.045)

print(f"baseline = {BASE:.3f} GFLOP/s (blocked, n=12000)")

# ------------------------------------------------- fig01: serial time vs n
fig, ax = plt.subplots(figsize=(7.5, 5))
for k, col, mk in (("ijk", C["blue"], "o"), ("ikj", C["orange"], "s"),
                   ("blocked", C["green"], "^")):
    s = SER_T[k].sort_index()
    ax.loglog(s.index, s.values, marker=mk, color=col, label=k)
ax.set_xlabel("matrix size n")
ax.set_ylabel("time (s)")
ax.set_title("Sequential kernels: wall-clock time")
ax.legend()
style(ax)
save(fig, "fig01_serial_time_vs_n.png")

# ---------------------------------------------- fig02: serial GFLOP/s vs n
fig, ax = plt.subplots(figsize=(7.5, 5))
for k, col, mk in (("ijk", C["blue"], "o"), ("ikj", C["orange"], "s"),
                   ("blocked", C["green"], "^")):
    s = SER[k].sort_index()
    ax.semilogx(s.index, s.values, marker=mk, color=col, label=k)
ax.axhline(ADV["fma"], color="black", ls="--", lw=1.2)
ax.text(1050, ADV["fma"] + 1.5, "Advisor DP FMA peak, 1 thread = 63.8",
        fontsize=9)
ax.set_ylim(0, 74)
ax.set_xlabel("matrix size n")
ax.set_ylabel("GFLOP/s")
ax.set_title("Sequential kernels against the measured single-core ceiling")
ax.legend(loc="lower right")
style(ax)
save(fig, "fig02_serial_gflops_vs_n.png")

# ------------------------------------------------- fig03: optimisation level
opt = load(BENCH / HOST / "serial_optlevel.csv")
fig, ax = plt.subplots(figsize=(7, 5))
levels = opt["opt"].tolist()
vals = opt["gflops"].tolist()
shades = ["#c6dbef", "#9ecae1", "#4292c6", "#1c4e70"]
ax.bar(levels, vals, color=shades)
for x, v in zip(levels, vals):
    ax.text(x, v + 1.0, f"{v:.2f}", ha="center", fontsize=10)
ax.axhline(ADV["fma"], color="black", ls="--", lw=1.2)
ax.text(3.45, ADV["fma"] + 1.0, "DP FMA peak", ha="right", fontsize=9)
ax.set_ylabel("GFLOP/s")
factor = opt["time_s"].iloc[0] / opt["time_s"].iloc[3]
ax.set_title(f"icx optimisation level, blocked kernel n=5000 "
             f"(O0 to O3 = {factor:.1f}x)")
style(ax, "y")
save(fig, "fig03_serial_optlevel.png")

# ------------------------------------------------- fig04: blocking factor
bs = load(BENCH / HOST / "serial_blocksize.csv")
bsm = median_over_trials(bs.assign(bs=bs["bs"].astype(int)), ["bs"]).sort_index()
fig, ax = plt.subplots(figsize=(7, 5))
labels = [f"BS={b}" for b in bsm.index]
colors = ["#1c4e70" if v == bsm.max() else "#a8c8e4" for v in bsm.values]
ax.bar(labels, bsm.values, color=colors)
for x, v in zip(labels, bsm.values):
    ax.text(x, v + 0.6, f"{v:.1f}", ha="center", fontsize=10)
ax.set_ylabel("GFLOP/s")
ax.set_title("Cache blocking factor, blocked kernel n=10000")
style(ax, "y")
save(fig, "fig04_serial_blocksize.png")

# ------------------------------------------------- fig06: Advisor survey
rows = []
with open(BENCH / HOST / "advisor" / "serial" / "survey.csv",
          encoding="utf-8", errors="replace") as f:
    for r in csv.reader(f):
        if len(r) > 6 and r[0].isdigit() and r[3].endswith("s"):
            self_t = float(r[3].rstrip("s"))
            if self_t > 0:
                vec = r[4] + ((" " + r[6]) if r[6] else "")
                rows.append((re.sub(r"^\[loop in |\]$", "", r[1]), self_t, vec))
rows.sort(key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(10, 4.5))
names = [r[0] for r in rows]
times = [r[1] for r in rows]
cols = [C["blue"] if "Vector" in r[2] else "#c0504d" for r in rows]
ax.barh(names, times, color=cols)
for i, r in enumerate(rows):
    ax.text(r[1] + 0.12, i, f"{r[1]:.3f}s  {r[2]}", va="center", fontsize=10)
ax.set_xlim(0, max(times) * 1.9)
ax.set_xlabel("self time (s)")
ax.set_title("Intel Advisor survey: self time per loop "
             "(blue = vectorised, red = scalar)")
style(ax, "x")
save(fig, "fig06_advisor_survey_serial.png")

# ------------------- fig07/fig08: OpenMP speed-up and efficiency vs baseline
series = []
for n_, lab, col, mk, ls in ((5000, "static, n=5000", C["blue"], "o", "-"),
                             (10000, "static, n=10000", C["orange"], "s", "-"),
                             (15000, "static, n=15000", C["green"], "^", "-")):
    d = omp[(omp.n == n_) & (omp.schedule == "static") & (omp.firsttouch == 1)]
    series.append((median_over_trials(d, ["threads"]).sort_index(),
                   lab, col, mk, ls))
d = omp[(omp.n == 10000) & (omp.schedule == "guided") & (omp.firsttouch == 1)]
series.append((median_over_trials(d, ["threads"]).sort_index(),
               "guided, n=10000", "crimson", "D", "--"))

fig, ax = plt.subplots(figsize=(7.5, 5))
for s, lab, col, mk, ls in series:
    ax.plot(s.index, s.values / BASE, marker=mk, ls=ls, color=col, label=lab)
ax.axvline(8, color="gray", ls=":", lw=1.5)
ax.text(8.2, 0.55, "8 P-cores", rotation=90, color="gray", fontsize=9)
ax.set_xlabel("threads")
ax.set_ylabel(f"speed-up over best sequential ({BASE:.2f} GFLOP/s)")
ax.set_title("OpenMP speed-up, measured against the best sequential kernel")
ax.legend()
style(ax)
save(fig, "fig07_openmp_speedup.png")

fig, ax = plt.subplots(figsize=(7.5, 5))
for s, lab, col, mk, ls in series:
    ax.plot(s.index, s.values / BASE / s.index * 100, marker=mk, ls=ls,
            color=col, label=lab)
ax.axvline(8, color="gray", ls=":", lw=1.5)
ax.set_xlabel("threads")
ax.set_ylabel("parallel efficiency (%)")
ax.set_title("OpenMP efficiency against the best sequential kernel")
ax.legend()
style(ax)
save(fig, "fig08_openmp_efficiency.png")

# ------------------------------------------------- fig09: schedule bars
scheds = ["static", "static,1", "dynamic,8", "guided"]
thr = [4, 8, 16, 24]
d = omp[(omp.n == 10000) & (omp.firsttouch == 1)]
pv = d.groupby(["schedule", "threads"])["gflops"].median()
fig, ax = plt.subplots(figsize=(8, 5))
w = 0.2
for i, (s_, col) in enumerate(zip(scheds, (C["blue"], C["orange"],
                                           C["green"], C["red"]))):
    ax.bar(np.arange(len(thr)) + (i - 1.5) * w, [pv[(s_, t)] for t in thr],
           width=w * 0.94, color=col, label=s_)
ax.set_xticks(range(len(thr)), [f"{t} threads" for t in thr])
ax.set_ylabel("GFLOP/s")
ax.set_title("OpenMP schedule, n=10000 "
             "(past 8 threads the E-cores decide the outcome)")
ax.legend()
style(ax, "y")
save(fig, "fig09_openmp_schedule.png")

# ------------------------------------------------- fig10: first touch
d = omp[(omp.n == 10000) & (omp.schedule == "static")]
pv = d.groupby(["firsttouch", "threads"])["gflops"].median()
thr = [1, 2, 4, 8, 16, 24]
fig, ax = plt.subplots(figsize=(7.5, 5))
w = 0.38
ax.bar(np.arange(len(thr)) - w / 2, [pv[(1, t)] for t in thr], width=w * 0.94,
       color=C["blue"], label="first touch on")
ax.bar(np.arange(len(thr)) + w / 2, [pv[(0, t)] for t in thr], width=w * 0.94,
       color=C["orange"], label="first touch off")
ax.set_xticks(range(len(thr)), thr)
ax.set_xlabel("threads")
ax.set_ylabel("GFLOP/s")
ax.set_title("First-touch initialisation, n=10000, static schedule")
ax.legend()
style(ax, "y")
save(fig, "fig10_openmp_firsttouch.png")

# -------------------------- fig11: MPI speed-up + efficiency (two panels)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
for n_, col, mk in ((5000, C["blue"], "o"), (10000, C["orange"], "s"),
                    (15000, C["green"], "^")):
    d = mpi[mpi.n == n_]
    s = median_over_trials(d, ["threads"]).sort_index()
    ax1.plot(s.index, s.values / BASE, marker=mk, color=col, label=f"n={n_}")
    ax2.plot(s.index, s.values / BASE / s.index * 100, marker=mk, color=col,
             label=f"n={n_}")
for ax in (ax1, ax2):
    ax.axvline(8, color="gray", ls=":", lw=1.5)
    ax.set_xlabel("ranks")
    ax.legend()
    style(ax)
ax1.text(8.3, 1.15, "8 P-cores", rotation=90, color="gray", fontsize=9)
ax1.set_ylabel("speed-up over best sequential")
ax1.set_title("MPI speed-up")
ax2.set_ylabel("efficiency (%)")
ax2.set_title("MPI efficiency")
save(fig, "fig11_mpi_speedup_efficiency.png")

# ------------------------------------------------- fig12: MPI phases
d = mpi[mpi.n == 10000]
g = d.groupby("threads").agg(tot=("time_s", "median"), comm=("t_comm", "median"),
                             comp=("t_compute", "median")).sort_index()
fig, ax = plt.subplots(figsize=(7.5, 5))
x = np.arange(len(g))
ax.bar(x, g.comp, color=C["blue"], label="compute", log=True)
ax.bar(x, g.tot - g.comp, bottom=g.comp, color=C["orange"],
       label="bcast + scatter + gather")
for i, (p_, r) in enumerate(g.iterrows()):
    ax.text(i, r.tot * 1.06, f"{r.comm / r.tot * 100:.0f}% comm", ha="center",
            fontsize=9)
ax.set_xticks(x, g.index)
ax.set_xlabel("ranks")
ax.set_ylabel("time (s)")
ax.set_title("MPI phase breakdown, n=10000")
ax.legend()
style(ax, "y")
save(fig, "fig12_mpi_phases.png")

# ------------------------------------------------- fig13: CUDA block sweep
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
cfgs = ((("naive", 16), "naive blk=16", C["blue"], "o"),
        (("tiled", 8), "tiled blk=8", C["orange"], "s"),
        (("tiled", 16), "tiled blk=16", C["green"], "^"),
        (("tiled", 32), "tiled blk=32", C["red"], "D"))
for ax, plat, title in ((ax1, "colab_t4", "Tesla T4 (CC 7.5), FP64 1:32"),
                        (ax2, "kaggle_p100", "Tesla P100 (CC 6.0), FP64 1:2")):
    t = CUDA[plat]
    for cfg, lab, col, mk in cfgs:
        s = t.loc[cfg]["gk"].sort_index()
        ax.plot(s.index, s.values, marker=mk, color=col, label=lab)
    ax.axhline(PEAK[plat], color="black", ls="--", lw=1.2)
    ax.text(20000, PEAK[plat] * 1.02, f"FP64 peak {PEAK[plat]:.0f}",
            ha="right", va="bottom", fontsize=9)
    ax.set_ylim(0, PEAK[plat] * 1.12)
    ax.set_xlabel("matrix size n")
    ax.set_ylabel("GFLOP/s (kernel only)")
    ax.set_title(title)
    ax.legend()
    style(ax)
save(fig, "fig13_cuda_block_sweep.png")

# ------------------------------------------------- fig14: transfer share
fig, ax = plt.subplots(figsize=(7.5, 5))
for plat, col, lab in (("colab_t4", C["blue"], "T4"),
                       ("kaggle_p100", C["red"], "P100")):
    s = CUDA[plat].loc[("tiled", 32)]["xfer"].sort_index()
    ax.plot(s.index, s.values, marker="o", color=col, label=lab)
ax.set_xlabel("matrix size n")
ax.set_ylabel("PCIe transfer share of end-to-end time (%)")
ax.set_title("Host-device transfer cost: the faster the card, "
             "the more the bus matters")
ax.legend()
style(ax)
save(fig, "fig14_cuda_transfer_share.png")

# --------------------- fig15: same kernel on two rooflines (T4 vs P100)
AI_KERNEL = 5.57          # ncu on the T4, BLOCK=32, n=5000 (block-size specific)
t4_meas = CUDA["colab_t4"].loc[("tiled", 32, 20000), "gk"]
p100_meas = CUDA["kaggle_p100"].loc[("tiled", 32, 20000), "gk"]
fig, ax = plt.subplots(figsize=(8.5, 6))
ai = np.logspace(np.log10(0.06), 2, 300)
for peak, bw, col, ry, rva, name in (
        (254.4, 320.1, C["blue"], 40, "bottom", "Tesla T4 (CC 7.5)"),
        (4761.3, 732.2, C["red"], 2400, "top", "Tesla P100 (CC 6.0)")):
    ax.loglog(ai, np.minimum(bw * ai, peak), color=col, lw=2.2,
              label=f"{name} roofline")
    ridge = peak / bw
    ax.axvline(ridge, color=col, ls=":", lw=1.2)
    ax.text(ridge * 1.06, ry, f"ridge {ridge:.2f}", color=col, fontsize=8.5,
            rotation=90, va=rva)
ax.axvline(AI_KERNEL, color="black", ls="--", lw=1.4,
           label="kernel AI = 5.57 FLOP/byte\n(ncu on the T4, BLOCK=32)")
ax.plot(AI_KERNEL, t4_meas, "o", ms=13, color=C["blue"],
        label=f"T4 measured {t4_meas:.0f} GFLOP/s "
              f"({t4_meas / 254.4 * 100:.0f}% of peak)")
ax.plot(AI_KERNEL, p100_meas, "s", ms=13, color=C["red"],
        label=f"P100 measured {p100_meas:.0f} GFLOP/s "
              f"({p100_meas / 4761.3 * 100:.0f}% of peak)")
ax.annotate("gap: neither DRAM nor FP64\nbinds here (section 6.6)",
            xy=(AI_KERNEL, p100_meas), xytext=(13, 420), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="dimgray"))
ax.set_xlim(0.06, 100)
ax.set_ylim(20, 8000)
ax.set_xlabel("arithmetic intensity (FLOP/byte of DRAM traffic)")
ax.set_ylabel("GFLOP/s")
ax.set_title("Same kernel, two GPUs: the ridge moves across it")
ax.legend(loc="lower right", fontsize=9)
ax.grid(True, which="both", alpha=0.25)
ax.set_axisbelow(True)
save(fig, "fig15_cuda_roofline_t4_vs_p100.png")

# ------------------------------------------------- fig16: cross-paradigm
omp_best = omp[(omp.n == 10000) & (omp.schedule == "guided") &
               (omp.threads == 16) & (omp.firsttouch == 1)]["gflops"].median()
mpi_best = mpi[(mpi.n == 15000) & (mpi.threads == 8)]["gflops"].median()
t4 = CUDA["colab_t4"]
p100 = CUDA["kaggle_p100"]
entries = [
    ("serial\n1 core\nn=12000", BASE, "#7f7f7f"),
    ("OpenMP\n16 thr guided\nn=10000", omp_best, "#1c4e70"),
    ("MPI\n8 ranks\nn=15000", mpi_best, "#3d7ab5"),
    ("CUDA T4\nkernel\nn=20000", t4.loc[("tiled", 32, 20000), "gk"], "#5a9e4b"),
    ("CUDA T4\nend-to-end\nn=20000", t4.loc[("tiled", 32, 20000), "ge"], "#a5d296"),
    ("CUDA P100\nkernel\nn=20000", p100.loc[("tiled", 16, 20000), "gk"], "#c00000"),
    ("CUDA P100\nend-to-end\nn=20000", p100.loc[("tiled", 16, 20000), "ge"], "#f77f7f"),
]
fig, ax = plt.subplots(figsize=(9.5, 5.8))
xs = range(len(entries))
ax.bar(xs, [e[1] for e in entries], color=[e[2] for e in entries])
for x, (_, v, _c) in zip(xs, entries):
    ax.text(x, v + 22, f"{v:.0f}\n{v / BASE:.1f}x", ha="center", fontsize=10)
ax.set_xticks(list(xs), [e[0] for e in entries], fontsize=9.5)
ax.set_ylim(0, 1500)
ax.set_ylabel("GFLOP/s")
ax.set_title("Headline result per paradigm, double precision "
             f"(speed-up over the best sequential kernel, {BASE:.2f} GFLOP/s)")
style(ax, "y")
save(fig, "fig16_cross_paradigm.png")

print("done.")
