#!/usr/bin/env python3
"""
RQ2 -- figure, counts and cluster profiles of the tau = 5 clustering WITHOUT the
advisor-advisee pairs (the paper's main clustering).

Reads (searched in the project if left empty):
  SERIES_PKL  run_min5_age15_Wcorr/dyad_r_series_min5_age15_Wcorr.pkl
              (trajectories of all 188,099 dyads with >= 5 active years)
  ASSIGN_CSV  noadvisor_sweep_age15_Wcorr/min05/dyad_cluster_assignments.csv
              (the 145,604 kept dyads and their cluster, from the sweep)

Writes (folder rq2_noadvisor_min5/ next to this script):
  dyad_cluster_trajectories.png  Figure 3 of the paper (no title)
  per_age_stats_min5_age15_Wcorr_noadvisor.csv             cluster profiles by age
                                                           (needed later for the period analysis)
  rq2_noadvisor_report.txt                                 <- send this

Nothing is re-clustered: the assignments of the sweep are used as they are.
Just press Run.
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
OUT_DIR = os.path.join(SCRIPT_DIR, "rq2_noadvisor_min5")

SERIES_PKL = r""   # dyad_r_series_min5_age15_Wcorr.pkl; empty = search
ASSIGN_CSV = r""   # ...\noadvisor_sweep_age15_Wcorr\min05\dyad_cluster_assignments.csv; empty = search

MAX_AGE = 15
NAMES = ["LS", "MR", "HD"]
COLORS = {"LS": "tab:blue", "MR": "tab:orange", "HD": "tab:red"}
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
        raise FileNotFoundError(f"{name} not found under {PROJECT_ROOT}; set its path at the top.")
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
    valid = n >= max(5, 0.01 * len(P))          # as in the sweep
    return mean, std, n, valid


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    spath = SERIES_PKL or find_file("dyad_r_series_min5_age15_Wcorr.pkl")
    apath = ASSIGN_CSV or find_file("dyad_cluster_assignments.csv",
                                    must_contain=os.path.join("noadvisor_sweep_age15_Wcorr", "min05"))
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

    log("", f"dyads clustered: {len(P):,}",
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
                            last_valid_age=int(ages[-1]),
                            full_length=int(full[names == nm].sum())))
    s = pd.DataFrame(summary)
    with pd.option_context("display.width", 200):
        log(s.round(4).to_string(index=False))
    pd.DataFrame(stats_rows).to_csv(
        os.path.join(OUT_DIR, "per_age_stats_min5_age15_Wcorr_noadvisor.csv"), index=False)

    # ---- Figure 3: same construction as the sweep's plot, without a title ----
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
    fig.savefig(os.path.join(OUT_DIR, "dyad_cluster_trajectories.png"), dpi=300)
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "rq2_noadvisor_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(REP) + "\n")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()