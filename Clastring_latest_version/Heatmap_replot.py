#!/usr/bin/env python3
"""
Paper 4a -- Appendix C heatmap (terminal intensity by relationship length) in the
paper's style, drawn from the cached terminal intensities of the no-advisor run:
  population_figures_Wcorr_noadvisor\\dyadic_r_terminal_Wcorr.pkl
Nothing is recomputed; no Neo4j. Runs in seconds.

One row per relationship length (span, first joint work to the dyad's end year;
lengths of 25 years or more pooled; lengths with < 50 dyads dropped), each row a
probability density over log10 r normalized separately; white line = row median.

Put this file in Clastring_latest_version (next to the population script) and press Run.
Output (same folder as the pkl):
  dyadic_intensity_by_length_heatmap_Wcorr_noadvisor.png   <- the paper's figure
  heatmap_data.csv, heatmap_medians.csv, heatmap_report.txt <- send these
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKL = os.path.join(SCRIPT_DIR, "population_figures_Wcorr_noadvisor", "dyadic_r_terminal_Wcorr.pkl")
LENGTH_MAX = 25
MIN_DYADS_PER_LENGTH = 50
LOG_EDGES = np.linspace(-6, 0, 61)          # 0.1 in log10 r
CMAP = LinearSegmentedColormap.from_list("g", ["#FFFFFF", "#4285F4", "#0B2A66"])
LABEL_FONT = dict(fontsize=14, fontweight="bold")


def tables(data):
    r = np.asarray(data["r"], dtype=float)
    L = np.minimum(np.asarray(data["span"], dtype=np.int64), LENGTH_MAX)
    ok = r > 0
    r, L = r[ok], L[ok]
    rows, meds = [], []
    for length in np.unique(L):
        v = r[L == length]
        if v.size < MIN_DYADS_PER_LENGTH:
            continue
        dens, _ = np.histogram(np.log10(v), bins=LOG_EDGES, density=True)
        rows.append(pd.Series(dens, name=int(length)))
        meds.append({"length": int(length), "n": int(v.size), "median": float(np.median(v))})
    H = pd.DataFrame(rows)
    H.columns = [f"{a:.1f}" for a in LOG_EDGES[:-1]]
    return H, pd.DataFrame(meds).set_index("length"), int(r.size)


def plot(H, M, path):
    lengths = H.index.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 6.5))
    im = ax.imshow(H.to_numpy(), aspect="auto", origin="lower", cmap=CMAP,
                   extent=[LOG_EDGES[0], LOG_EDGES[-1], lengths[0] - 0.5, lengths[-1] + 0.5])
    ax.plot(np.log10(M["median"]), lengths, color="white", lw=2.2, marker="o", ms=3.5, label="Median")
    ax.set_xticks(range(-6, 1))
    ax.set_xticklabels([f"$10^{{{t}}}$" for t in range(-6, 1)])
    ax.set_xlim(-6, 0)
    ticks = [l for l in lengths if l == 1 or l % 2 == 0]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{l}+" if l == LENGTH_MAX else str(l) for l in ticks])
    ax.set_xlabel(r"Terminal collaboration intensity $r_{ij}$", **LABEL_FONT)
    ax.set_ylabel("Relationship length (years)", **LABEL_FONT)
    ax.tick_params(labelsize=12)
    ax.grid(True, color="white", alpha=0.25, lw=0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Probability density (row)", **LABEL_FONT)
    cb.ax.tick_params(labelsize=11)
    leg = ax.legend(loc="upper right", fontsize=12, frameon=True, facecolor="0.3", edgecolor="none")
    for t in leg.get_texts():
        t.set_color("white")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    out_dir = os.path.dirname(PKL)
    with open(PKL, "rb") as fh:
        data = pickle.load(fh)
    H, M, n = tables(data)
    H.to_csv(os.path.join(out_dir, "heatmap_data.csv"))
    M.to_csv(os.path.join(out_dir, "heatmap_medians.csv"))
    rep = [f"source: {PKL}", f"dyads with r > 0: {n:,} (paper: 5,476,564)",
           f"lengths shown: {len(H)} (>= {MIN_DYADS_PER_LENGTH} dyads; {LENGTH_MAX}+ pooled)", "",
           M.to_string(float_format=lambda v: f"{v:.4f}")]
    with open(os.path.join(out_dir, "heatmap_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print("\n".join(rep))
    plot(H, M, os.path.join(out_dir, "dyadic_intensity_by_length_heatmap_Wcorr_noadvisor.png"))
    print("saved the figure to", out_dir)


if __name__ == "__main__":
    main()