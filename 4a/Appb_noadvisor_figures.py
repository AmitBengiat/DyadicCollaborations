#!/usr/bin/env python3
"""
Appendix B (paper 4a) -- figures and counts of the clusterings WITHOUT the
advisor-advisee pairs, from the existing sweep (nothing is re-clustered).

  B.2  tau = 8 and 10: cluster profiles, count observed through age 15, and
       the trajectory figure, in the style of Figure 3 (no title).
  B.1  tau = 5, 8 and 10: elbow figures (no title), drawn from the inertia
       values written in each sweep folder's noadvisor_report.txt.

Reads (searched in the project if left empty):
  dyad_r_series_min{tau}_age15_Wcorr.pkl                       (trajectories)
  noadvisor_sweep_age15_Wcorr/min{tau:02d}/dyad_cluster_assignments.csv
  noadvisor_sweep_age15_Wcorr/min{tau:02d}/noadvisor_report.txt (elbow inertias)

Writes (folder appB_noadvisor/ next to this script):
  dyad_cluster_trajectories_min8_age15_Wcorr_noadvisor.png
  dyad_cluster_trajectories_min10_age15_Wcorr_noadvisor.png
  dyad_cluster_elbow_min5_age15_noadvisor.png
  dyad_cluster_elbow_min8_age15_noadvisor.png
  dyad_cluster_elbow_min10_age15_noadvisor.png
  per_age_stats_min{tau}_age15_Wcorr_noadvisor.csv
  appB_noadvisor_report.txt                                    <- send this

Put this file in the 4a folder and press Run. Takes a few minutes.
"""

import os
import re
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(SCRIPT_DIR, "appB_noadvisor")
SWEEP_DIR = os.path.join(SCRIPT_DIR, "noadvisor_sweep_age15_Wcorr")   # set if elsewhere

TRAJ_TAUS = [8, 10]
ELBOW_TAUS = [5, 8, 10]
MAX_AGE = 15
NAMES = ["LS", "MR", "HD"]
COLORS = {"LS": "tab:blue", "MR": "tab:orange", "HD": "tab:red"}   # as in Figure 3
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules",
             "dyad_events", "node_events", "node_events_final"}
REP = []


def log(*lines):
    for line in lines:
        print(line, flush=True)
        REP.append(str(line))


def find_file(name, must_contain=None):
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if name in filenames and (must_contain is None or must_contain in dirpath):
            hits.append(os.path.join(dirpath, name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {PROJECT_ROOT}.")
    hits = sorted(hits, key=os.path.getmtime, reverse=True)
    for h in hits[1:]:
        print(f"  (also found, not used: {h})")
    return hits[0]


def key(a, b):
    a, b = int(a), int(b)
    return (a, b) if a < b else (b, a)


def mean_curve(P):
    with np.errstate(all="ignore"):
        mean, std = np.nanmean(P, axis=0), np.nanstd(P, axis=0)
    n = np.sum(~np.isnan(P), axis=0)
    valid = n >= max(5, 0.01 * len(P))          # as in the sweep and Figure 3
    return mean, std, n, valid


def sweep_folder(tau):
    d = os.path.join(SWEEP_DIR, f"min{tau:02d}")
    if not os.path.isdir(d):
        raise FileNotFoundError(f"{d} not found; set SWEEP_DIR at the top.")
    return d


# ----------------------------------------------------------------------
# B.2: trajectories for tau = 8 and 10
# ----------------------------------------------------------------------
def trajectories(tau):
    log("", "=" * 78, f"tau = {tau}: clusters without the advisor-advisee pairs", "=" * 78)
    spath = find_file(f"dyad_r_series_min{tau}_age15_Wcorr.pkl")
    apath = os.path.join(sweep_folder(tau), "dyad_cluster_assignments.csv")
    log(f"series:      {spath}", f"assignments: {apath}")

    with open(spath, "rb") as fh:
        series = pickle.load(fh)["series"]
    series = {key(*k): np.asarray(v, dtype=float) for k, v in series.items()}
    asg = pd.read_csv(apath, usecols=["a_idx", "b_idx", "cluster_name"])
    log(f"trajectories in the series file: {len(series):,}; dyads in the assignments: {len(asg):,}")

    rows = [series.get(key(a, b)) for a, b in zip(asg.a_idx, asg.b_idx)]
    missing = sum(r is None for r in rows)
    if missing:
        raise SystemExit(f"{missing:,} assigned dyads have no trajectory in the series file -- send this output.")
    L = MAX_AGE + 1
    P = np.full((len(rows), L), np.nan)
    for i, r in enumerate(rows):
        P[i, :min(len(r), L)] = r[:L]
    names = asg.cluster_name.to_numpy()
    full = np.sum(~np.isnan(P), axis=1) == L
    log(f"dyads clustered: {len(P):,}",
        f"observed through age {MAX_AGE} (full {L}-year trajectory): {int(full.sum()):,} "
        f"({100 * full.mean():.1f}%)", "")

    stats_rows, summary = [], []
    for nm in NAMES:
        Q = P[names == nm]
        mean, std, n, valid = mean_curve(Q)
        for a in range(L):
            stats_rows.append(dict(cluster=nm, age=a, mean=mean[a], std=std[a], n=int(n[a])))
        ages = np.flatnonzero(valid)
        m = mean[ages]
        pk = int(np.argmax(m))
        summary.append(dict(cluster=nm, n=len(Q), share_pct=100 * len(Q) / len(P),
                            r_age0=m[0], peak_age=int(ages[pk]), peak=m[pk],
                            rise_pct=100 * (m[pk] / m[0] - 1),
                            decline_pct=100 * (1 - m[-1] / m[pk]),
                            value_last=m[-1], last_valid_age=int(ages[-1]),
                            full_length=int(full[names == nm].sum())))
    s = pd.DataFrame(summary)
    with pd.option_context("display.width", 200):
        log(s.round(4).to_string(index=False))
    pd.DataFrame(stats_rows).to_csv(
        os.path.join(OUT_DIR, f"per_age_stats_min{tau}_age15_Wcorr_noadvisor.csv"), index=False)

    ages = np.arange(L)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for nm in NAMES:
        Q = P[names == nm]
        mean, std, _, valid = mean_curve(Q)
        ax.plot(ages[valid], mean[valid], lw=2, color=COLORS[nm], label=f"{nm} (n={len(Q):,})")
        ax.fill_between(ages[valid], (mean - std)[valid], (mean + std)[valid], color=COLORS[nm], alpha=0.15)
    ax.set_xlabel("Dyad age (years since first shared work)")
    ax.set_ylabel(r"Smoothed $r_{ij}(t)$")
    ax.set_xticks(ages)
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = f"dyad_cluster_trajectories_min{tau}_age15_Wcorr_noadvisor.png"
    fig.savefig(os.path.join(OUT_DIR, out), dpi=300)
    plt.close(fig)
    log(f"figure: {out}")


# ----------------------------------------------------------------------
# B.1: elbow figures from the inertias in the sweep reports
# ----------------------------------------------------------------------
def elbow(tau):
    rpath = os.path.join(sweep_folder(tau), "noadvisor_report.txt")
    if not os.path.exists(rpath):
        log(f"tau = {tau}: {rpath} not found -- elbow figure skipped")
        return
    with open(rpath, encoding="utf-8") as fh:
        text = fh.read()
    pairs = [(int(k), float(v)) for k, v in re.findall(r"k=(\d+): inertia=([0-9.eE+-]+)", text)]
    sel = re.search(r"selected k = (\d+)", text)
    if not pairs:
        log(f"tau = {tau}: no inertia values found in {rpath} -- elbow figure skipped")
        return
    ks, inert = zip(*sorted(dict(pairs).items()))
    ks, inert = np.array(ks), np.array(inert)
    k_sel = int(sel.group(1)) if sel else None
    i1 = inert[ks == 1][0] if 1 in ks else np.nan
    log("", f"tau = {tau}: elbow inertias " + ", ".join(f"k={k}: {v:.4f}" for k, v in zip(ks, inert))
        + f"; selected k = {k_sel}")
    for k in [2, 3, 4]:
        if k in ks:
            log(f"  reduction of inertia from k = 1 to k = {k}: {100 * (1 - inert[ks == k][0] / i1):.1f}%")

    fig, ax = plt.subplots(figsize=(4, 3.2))
    ax.plot(ks, inert, marker="o", color="tab:blue", lw=1.5)
    if k_sel is not None and k_sel in ks:
        ax.plot([k_sel], inert[ks == k_sel], marker="o", ms=11, mfc="none", mec="black", mew=1.2)
    ax.set_xticks(ks)
    ax.set_xlabel("Number of clusters $k$")
    ax.set_ylabel("Inertia (DTW)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = f"dyad_cluster_elbow_min{tau}_age15_noadvisor.png"
    fig.savefig(os.path.join(OUT_DIR, out), dpi=300)
    plt.close(fig)
    log(f"figure: {out}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        for tau in TRAJ_TAUS:
            trajectories(tau)
        log("", "=" * 78, "Elbow scans", "=" * 78)
        for tau in ELBOW_TAUS:
            elbow(tau)
    finally:
        with open(os.path.join(OUT_DIR, "appB_noadvisor_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()