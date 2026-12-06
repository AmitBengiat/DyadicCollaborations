#!/usr/bin/env python3
"""
Paper 4a -- redraw of the two A1 figures (shape vs. level) in the paper's style,
WITHOUT re-clustering. It recomputes the level-free trajectories exactly as
round1_4a_noadvisor.py does (complete trajectories, log, minus the dyad's mean)
and takes the shape labels from A1_shape_labels.csv saved by that script.

  (a) A1_level_free_shapes_noadvisor.png   mean +/- SD by original cluster (LS/MR/HD)
  (b) A1_shape_clusters_dtw_noadvisor.png  mean of the DTW shape clusters (S1/S2/S3)

It also saves the numbers behind both figures (A1_plot_data_clusters.csv,
A1_plot_data_shapes.csv) and checks them against round1_report_noadvisor_A1.txt.

Inputs (searched in the project if left empty), the same files as round 1:
  SERIES_PKL   run_min5_age15_Wcorr/dyad_r_series_min5_age15_Wcorr.pkl
  ASSIGN_CSV   noadvisor_sweep_age15_Wcorr/min05/dyad_cluster_assignments.csv
  LABELS_CSV   round1_4a_noadvisor/A1_shape_labels.csv
No Neo4j, no clustering: a few minutes. Put it in 4a (next to round1_4a_noadvisor.py)
and press Run. Output: round1_4a_noadvisor/ (the two PNGs, two CSVs, A1_replot_report.txt).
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
OUT_DIR = os.path.join(SCRIPT_DIR, "round1_4a_noadvisor")

SERIES_PKL = r""
ASSIGN_CSV = r""
LABELS_CSV = r""

GROUPS = ["LS", "MR", "HD"]
SHAPES = ["S1", "S2", "S3"]
GOOGLE = {"blue": "#4285F4", "red": "#EA4335", "yellow": "#FBBC05", "green": "#34A853"}
COLORS = {"LS": GOOGLE["blue"], "MR": GOOGLE["green"], "HD": GOOGLE["red"],
          "S1": GOOGLE["blue"], "S2": GOOGLE["red"], "S3": GOOGLE["yellow"]}
MARKERS = {"LS": "o", "MR": "s", "HD": "^", "S1": "o", "S2": "s", "S3": "^"}
LABEL_FONT = dict(fontsize=14, fontweight="bold")
TICK_SIZE, LEGEND_SIZE = 12, 13
YLIM = (-1.5, 0.75)          # the same for both panels, as Ariel marked on (b)
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events", "node_events",
             "node_events_final", "node_events_corrected", "node_summary_corrected"}

# from round1_report_noadvisor_A1.txt
EXPECTED_N = {"LS": 42_853, "MR": 13_715, "HD": 2_208, "S1": 14_235, "S2": 29_619, "S3": 14_922}
EXPECTED_AGE0 = {"LS": -0.547, "MR": -0.447, "HD": -0.026}
REP = []


def log(line=""):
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
    return sorted(hits, key=os.path.getmtime, reverse=True)[0]


def names_by_level(values_at_age0, labels):
    order = (pd.Series(np.asarray(values_at_age0)).groupby(np.asarray(labels)).mean()
             .sort_values().index.tolist())
    return dict(zip(order, GROUPS))


def style(ax, T):
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xlim(0, T - 1)
    ax.set_xticks(range(T))
    ax.set_ylim(*YLIM)
    ax.set_xlabel("Dyad age (years since first shared work)", **LABEL_FONT)
    ax.set_ylabel(r"log $\tilde{r}_{ij}$ minus the dyad's mean", **LABEL_FONT)
    ax.grid(True, color="0.85", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, framealpha=1, facecolor="white", edgecolor="none",
              fontsize=LEGEND_SIZE, loc="lower right")


def plot_clusters(d, path):
    T = d["age"].nunique()
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in GROUPS:
        s = d[d["group"] == c].sort_values("age")
        ax.fill_between(s["age"], s["mean"] - s["sd"], s["mean"] + s["sd"], color=COLORS[c], alpha=0.15, lw=0)
        ax.plot(s["age"], s["mean"], color=COLORS[c], lw=2.5, marker=MARKERS[c], ms=5,
                label=f"{c} (n = {int(s['n'].iloc[0]):,})")
    style(ax, T)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    log(f"saved {path}")


def plot_shapes(d, path):
    T = d["age"].nunique()
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in SHAPES:
        s = d[d["group"] == c].sort_values("age")
        ax.plot(s["age"], s["mean"], color=COLORS[c], lw=2.5, marker=MARKERS[c], ms=5,
                label=f"{c} (n = {int(s['n'].iloc[0]):,})")
    style(ax, T)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    log(f"saved {path}")


def table(Z, groups, names, with_sd):
    rows = []
    for c in names:
        m = groups == c
        mean, sd = Z[m].mean(0), Z[m].std(0)
        for a in range(Z.shape[1]):
            rows.append({"group": c, "age": a, "mean": mean[a], "sd": sd[a] if with_sd else np.nan,
                         "n": int(m.sum())})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        spath = SERIES_PKL or find_file("dyad_r_series_min5_age15_Wcorr.pkl")
        apath = ASSIGN_CSV or find_file("dyad_cluster_assignments.csv",
                                        must_contain=os.path.join("noadvisor_sweep_age15_Wcorr", "min05"))
        lpath = LABELS_CSV or find_file("A1_shape_labels.csv", must_contain="round1_4a_noadvisor")
        log(f"Series:       {spath}\nAssignments:  {apath}\nShape labels: {lpath}")

        with open(spath, "rb") as fh:
            series = pickle.load(fh)["series"]
        norm = {}
        for k, v in series.items():
            a, b = int(k[0]), int(k[1])
            norm[(a, b) if a < b else (b, a)] = np.asarray(v, dtype=float).ravel()
        del series
        asg = pd.read_csv(apath, usecols=["a_idx", "b_idx", "cluster"])
        keys = [(min(a, b), max(a, b)) for a, b in zip(asg.a_idx.astype(int), asg.b_idx.astype(int))]
        T = max(len(norm[k]) for k in keys)
        P = np.full((len(keys), T), np.nan)
        for i, k in enumerate(keys):
            P[i, :len(norm[k])] = norm[k]
        orig = asg["cluster"].map(names_by_level(P[:, 0], asg["cluster"].to_numpy())).to_numpy()

        # exactly as run_A1: complete trajectories, log, minus the dyad's mean
        complete = ~np.isnan(P).any(axis=1)
        X = np.log(P[complete])
        g = orig[complete]
        kk = np.asarray(keys, dtype="int64")[complete]
        ok = np.isfinite(X).all(axis=1)
        X, g, kk = X[ok], g[ok], kk[ok]
        Z = X - X.mean(axis=1, keepdims=True)
        log(f"complete trajectories: {len(Z):,}")

        dc = table(Z, g, GROUPS, True)
        dc.to_csv(os.path.join(OUT_DIR, "A1_plot_data_clusters.csv"), index=False)

        lab = pd.read_csv(lpath)
        zk = pd.DataFrame({"a_idx": kk[:, 0], "b_idx": kk[:, 1], "row": np.arange(len(kk))})
        m = zk.merge(lab[["a_idx", "b_idx", "shape_dtw"]], on=["a_idx", "b_idx"], how="inner")
        log(f"shape labels matched: {len(m):,} of {len(lab):,}")
        Zs = Z[m["row"].to_numpy()]
        ds = table(Zs, m["shape_dtw"].to_numpy(), SHAPES, False)
        ds.to_csv(os.path.join(OUT_DIR, "A1_plot_data_shapes.csv"), index=False)

        # checks against the round-1 report
        n_ok = all(int(dc[dc.group == c].n.iloc[0]) == EXPECTED_N[c] for c in GROUPS) and \
            all(int(ds[ds.group == c].n.iloc[0]) == EXPECTED_N[c] for c in SHAPES)
        a0 = {c: float(dc[(dc.group == c) & (dc.age == 0)]["mean"].iloc[0]) for c in GROUPS}
        m_ok = all(abs(a0[c] - EXPECTED_AGE0[c]) < 0.001 for c in GROUPS)
        log("n per group: " + ", ".join(f"{c} {int(d[d.group == c].n.iloc[0]):,}"
                                        for d, names in ((dc, GROUPS), (ds, SHAPES)) for c in names))
        log("level-free mean at age 0: " + ", ".join(f"{c} {v:.3f}" for c, v in a0.items()))
        log("CHECK against round1_report_noadvisor_A1.txt: " + ("OK" if n_ok and m_ok else "MISMATCH -- send this report"))

        plot_clusters(dc, os.path.join(OUT_DIR, "A1_level_free_shapes_noadvisor.png"))
        plot_shapes(ds, os.path.join(OUT_DIR, "A1_shape_clusters_dtw_noadvisor.png"))
    finally:
        with open(os.path.join(OUT_DIR, "A1_replot_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")


if __name__ == "__main__":
    main()