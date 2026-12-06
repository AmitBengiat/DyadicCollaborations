#!/usr/bin/env python3
"""
Paper 4a -- redraw of the three R4 panels (Appendix "Advisor--advisee pairs") in the
paper's style, WITHOUT re-clustering: the mean trajectories are recomputed from the
saved cluster assignments of the no-advisor sweep and the stored trajectories.

  (a) R4_noadvisor_min05_vs_original.png       noadvisor_sweep_age15_Wcorr\\min05
  (b) R4_noadvisor_min03.png                   noadvisor_sweep_age15_Wcorr\\min03
  (c) R4_noadvisor_continuous5_vs_original.png the folder set in CONT_DIR below
      (the run on dyads with five active years within six consecutive years)

Solid = clusters without the identified pairs (column cluster_name); dashed = the
clusters of the same dyads in the clustering of all dyads (column cluster_original),
when the file has it. Means per age over the dyads still observed at that age; ages
observed by fewer than max(5, 1%) of a cluster's dyads are not drawn (as in the sweep).

Trajectories: dyad_r_series_min2_age15_Wcorr.pkl (built once by the sweep; every
tau >= 2 is a subset of it). No Neo4j, no clustering: a few minutes.
Put this file in 4a and press Run. Output: folder R4_replot\\ next to this script
(the three PNGs, R4_replot_data.csv, R4_replot_report.txt <- send the report).
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(SCRIPT_DIR, "R4_replot")

SERIES_PKL = r""   # dyad_r_series_min2_age15_Wcorr.pkl; empty = search
SWEEP_DIR = r""    # noadvisor_sweep_age15_Wcorr; empty = <this folder>\noadvisor_sweep_age15_Wcorr
CONT_DIR = r""     # folder of the "five active years within six consecutive years" run;
                   # empty = <this folder>\noadvisor_continuous5_gap1_anywhere_age15_Wcorr

COLORS = {"LS": "#4285F4", "MR": "#34A853", "HD": "#EA4335",
          "C1": "#4285F4", "C2": "#34A853", "C3": "#FBBC05", "C4": "#EA4335"}
ORDER = ["LS", "MR", "HD", "C1", "C2", "C3", "C4"]
LABEL_FONT = dict(fontsize=14, fontweight="bold")
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events", "node_events",
             "node_events_final", "node_events_corrected", "node_summary_corrected"}
REP = []


def log(line=""):
    print(line, flush=True)
    REP.append(str(line))


def find_file(name):
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if name in filenames:
            hits.append(os.path.join(dirpath, name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {PROJECT_ROOT}; set its path at the top.")
    return sorted(hits, key=os.path.getmtime, reverse=True)[0]


def mean_curve(P):
    with np.errstate(all="ignore"):
        mean = np.nanmean(P, axis=0)
    valid = np.sum(~np.isnan(P), axis=0) >= max(5, 0.01 * len(P))
    return mean, valid


def find_asg(folder):
    """dyad_cluster_assignments.csv in the folder or in one of its sub-folders."""
    hits = []
    for dirpath, _, filenames in os.walk(folder):
        if "dyad_cluster_assignments.csv" in filenames:
            hits.append(os.path.join(dirpath, "dyad_cluster_assignments.csv"))
    if not hits:
        raise SystemExit(f"no dyad_cluster_assignments.csv under {folder} -- send this report.")
    if len(hits) > 1:
        log(f"  several assignment files under {folder}: " + "; ".join(hits) + " -- using the first")
    return sorted(hits)[0]


def panel(series, asg_path, png, tag, rows):
    if not os.path.exists(asg_path):
        raise SystemExit(f"not found: {asg_path} -- send this report and the folder listing.")
    A = pd.read_csv(asg_path)
    need = {"a_idx", "b_idx", "cluster_name"}
    if not need <= set(A.columns):
        raise SystemExit(f"{asg_path}: columns are {list(A.columns)}; expected {sorted(need)} -- send this report.")
    keys = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(A.a_idx, A.b_idx)]
    missing = sum(k not in series for k in keys)
    if missing:
        raise SystemExit(f"{asg_path}: {missing:,} dyads have no trajectory -- send this report.")
    T = max(len(series[k]) for k in keys)
    P = np.full((len(keys), T), np.nan)
    for i, k in enumerate(keys):
        P[i, :len(series[k])] = series[k]
    new = A["cluster_name"].astype(str).to_numpy()
    orig = A["cluster_original"].astype(str).to_numpy() if "cluster_original" in A.columns else None
    log(f"\n[{tag}] {asg_path}")
    log(f"  dyads {len(A):,}; clusters: " + ", ".join(
        f"{g} {int((new == g).sum()):,} ({(new == g).mean() * 100:.1f}%)" for g in ORDER if (new == g).any()))
    ages = np.arange(T)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for g in [g for g in ORDER if (new == g).any()]:
        m, v = mean_curve(P[new == g])
        ax.plot(ages[v], m[v], color=COLORS[g], lw=2.6, label=f"{g} (n = {int((new == g).sum()):,})")
        rows += [{"panel": tag, "line": "solid", "cluster": g, "age": int(a), "mean": float(x)}
                 for a, x in zip(ages[v], m[v])]
        log(f"  {g}: mean at age 0 {m[0]:.4f}, peak {np.nanmax(m[v]):.4f} at age {int(ages[v][np.nanargmax(m[v])])}")
    if orig is not None:
        for g in [g for g in ORDER if (orig == g).any()]:
            m, v = mean_curve(P[orig == g])
            ax.plot(ages[v], m[v], color=COLORS[g], lw=1.6, ls="--",
                    label=f"{g}, all dyads (n = {int((orig == g).sum()):,})")
            rows += [{"panel": tag, "line": "dashed", "cluster": g, "age": int(a), "mean": float(x)}
                     for a, x in zip(ages[v], m[v])]
    ax.set_xlim(0, T - 1)
    ax.set_xticks(range(0, T, 1 if T <= 16 else 2))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Dyad age (years since first shared work)", **LABEL_FONT)
    ax.set_ylabel(r"Smoothed $r_{ij}(t)$", **LABEL_FONT)
    ax.grid(True, color="0.85", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=11, ncol=2 if orig is not None else 1, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, png), dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        spath = SERIES_PKL or find_file("dyad_r_series_min2_age15_Wcorr.pkl")
        sweep = SWEEP_DIR or os.path.join(SCRIPT_DIR, "noadvisor_sweep_age15_Wcorr")
        log(f"series: {spath}")
        with open(spath, "rb") as fh:
            raw = pickle.load(fh)["series"]
        series = {}
        for k, v in raw.items():
            a, b = int(k[0]), int(k[1])
            series[(a, b) if a < b else (b, a)] = np.asarray(v, dtype=float).ravel()
        del raw
        log(f"trajectories: {len(series):,}")
        rows = []
        panel(series, os.path.join(sweep, "min05", "dyad_cluster_assignments.csv"),
              "R4_noadvisor_min05_vs_original.png", "a: tau = 5", rows)
        panel(series, os.path.join(sweep, "min03", "dyad_cluster_assignments.csv"),
              "R4_noadvisor_min03.png", "b: tau = 3", rows)
        cont = CONT_DIR or os.path.join(SCRIPT_DIR, "noadvisor_continuous5_gap1_anywhere_age15_Wcorr")
        panel(series, find_asg(cont), "R4_noadvisor_continuous5_vs_original.png",
              "c: 5 of 6 consecutive years", rows)
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "R4_replot_data.csv"), index=False)
    finally:
        with open(os.path.join(OUT_DIR, "R4_replot_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nOutput in {OUT_DIR}")


if __name__ == "__main__":
    main()
