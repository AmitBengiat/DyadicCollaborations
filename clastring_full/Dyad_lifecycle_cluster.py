#!/usr/bin/env python3
"""
Stage 3 of the dyad-lifecycle-clustering pipeline.

Loads dyad_r_series.pkl (produced by dyad_lifecycle_build_series.py) --
one smoothed r_ij(t) trajectory per long-lived dyad, indexed by dyad age
0..MAX_DYAD_AGE -- and clusters the trajectories using DTW-based
time-series k-means (tslearn), mirroring the clustering approach used
for the alpha-parameter series in the Home Venues paper.

Steps:
  1. Load the series, stack into a tslearn-shaped array (n, T, 1).
  2. Fit TimeSeriesKMeans for a range of k, record inertia.
  3. Pick k via the elbow method (max distance from the chord joining
     the first and last inertia points -- same idea as Bholowalia &
     Kumar (2014), used elsewhere in this project).
  4. Refit at the chosen k, plot each cluster's mean +/- std trajectory
     (like Fig. 11a in the Home Venues paper), and save cluster
     assignments to CSV (joined back to node_index.csv's elementIds so
     you can later merge in h-index / academic age / etc.).

Run:
    pip install tslearn matplotlib pandas --break-system-packages
    python dyad_lifecycle_cluster.py
"""

import os
import pickle
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tslearn.clustering import TimeSeriesKMeans

# ----------------------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
SERIES_PATH  = os.path.join(SCRIPT_DIR, "dyad_r_series.pkl")
NODE_INDEX_PATH = os.path.join(SCRIPT_DIR, "dyad_events", "node_index.csv")

K_RANGE      = range(1, 9)     # candidate cluster counts to try for the elbow scan
RANDOM_STATE = 42
N_JOBS       = -1              # use all cores; set to 1 if this causes issues on Windows

# DTW k-means is expensive: fitting it K_RANGE times to scan for the elbow
# gets very slow once you have tens of thousands of series. Do the elbow
# scan on a random subsample for speed, then fit the FINAL chosen-k model
# on the full dataset (only one full DTW fit needed instead of 8).
# Set to None to always use the full dataset (fine for a few thousand
# series, but expect a long runtime once n is in the tens of thousands).
ELBOW_SAMPLE_SIZE = 5_000

OUT_ELBOW_PLOT   = os.path.join(SCRIPT_DIR, "dyad_cluster_elbow.png")
OUT_CLUSTER_PLOT = os.path.join(SCRIPT_DIR, "dyad_cluster_trajectories.png")
OUT_ASSIGNMENTS  = os.path.join(SCRIPT_DIR, "dyad_cluster_assignments.csv")


def load_series():
    with open(SERIES_PATH, "rb") as fh:
        series_dict = pickle.load(fh)
    keys = list(series_dict.keys())
    X = np.stack([series_dict[k] for k in keys])   # (n_dyads, T)
    return keys, X


def find_elbow_k(ks, inertias):
    """Distance-from-chord elbow detector: the elbow is the k whose point
    is farthest (perpendicularly) from the straight line joining the
    first and last (k, inertia) points on the curve."""
    ks = np.asarray(list(ks), dtype=float)
    inertias = np.asarray(inertias, dtype=float)

    p1 = np.array([ks[0], inertias[0]])
    p2 = np.array([ks[-1], inertias[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)
    line_unit = line_vec / line_len

    distances = []
    for k, inertia in zip(ks, inertias):
        p = np.array([k, inertia])
        proj_len = np.dot(p - p1, line_unit)
        proj_point = p1 + proj_len * line_unit
        distances.append(np.linalg.norm(p - proj_point))

    elbow_idx = int(np.argmax(distances))
    return int(ks[elbow_idx])


def scan_k(X_scan, n_full):
    print(f"Scanning k in {list(K_RANGE)} with DTW time-series k-means "
          f"(n={X_scan.shape[0]:,} series used for the scan"
          + (f", out of {n_full:,} total" if X_scan.shape[0] != n_full else "")
          + f", T={X_scan.shape[1]}) ...")
    inertias = []
    for k in K_RANGE:
        model = TimeSeriesKMeans(
            n_clusters=k, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS,
        )
        model.fit(X_scan[..., np.newaxis])
        inertias.append(model.inertia_)
        print(f"  k={k}: inertia={model.inertia_:.4f}")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(list(K_RANGE), inertias, marker="o")
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel("Inertia (DTW)")
    ax.set_title("Elbow scan -- dyad lifecycle clusters")
    fig.tight_layout()
    fig.savefig(OUT_ELBOW_PLOT, dpi=200)
    print(f"Elbow plot saved to {OUT_ELBOW_PLOT}")

    return inertias


def plot_clusters(X, labels, k):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    T = X.shape[1]
    ages = np.arange(T)
    colors = plt.cm.tab10(np.linspace(0, 1, k))

    for c in range(k):
        members = X[labels == c]
        if len(members) == 0:
            continue
        mean = members.mean(axis=0)
        std = members.std(axis=0)
        ax.plot(ages, mean, color=colors[c], lw=2, label=f"Cluster {c} (n={len(members)})")
        ax.fill_between(ages, mean - std, mean + std, color=colors[c], alpha=0.15)

    ax.set_xlabel("Dyad age (years since first shared work)")
    ax.set_ylabel(r"Smoothed $r_{ij}(t)$")
    ax.set_title("Dyad lifecycle clusters (mean $\\pm$ std)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_CLUSTER_PLOT, dpi=300)
    print(f"Cluster trajectory plot saved to {OUT_CLUSTER_PLOT}")


def save_assignments(keys, labels):
    df = pd.DataFrame(keys, columns=["a_idx", "b_idx"])
    df["cluster"] = labels

    if os.path.exists(NODE_INDEX_PATH):
        node_index = pd.read_csv(NODE_INDEX_PATH)
        id_map = dict(zip(node_index["node_idx"], node_index["element_id"]))
        df["a_element_id"] = df["a_idx"].map(id_map)
        df["b_element_id"] = df["b_idx"].map(id_map)
    else:
        print(f"NOTE: {NODE_INDEX_PATH} not found -- saving with raw int "
              f"indices only (no elementId mapping).")

    df.to_csv(OUT_ASSIGNMENTS, index=False)
    print(f"Cluster assignments saved to {OUT_ASSIGNMENTS}")


def main():
    keys, X = load_series()
    print(f"Loaded {X.shape[0]:,} dyad trajectories of length {X.shape[1]}.")

    rng = np.random.default_rng(RANDOM_STATE)
    if ELBOW_SAMPLE_SIZE and X.shape[0] > ELBOW_SAMPLE_SIZE:
        sample_idx = rng.choice(X.shape[0], size=ELBOW_SAMPLE_SIZE, replace=False)
        X_scan = X[sample_idx]
    else:
        X_scan = X

    t0 = time.time()
    inertias = scan_k(X_scan, n_full=X.shape[0])
    print(f"  (elbow scan took {time.time() - t0:.1f}s)")

    k_star = find_elbow_k(K_RANGE, inertias)
    print(f"\nElbow method selected k = {k_star}. "
          f"Inspect {OUT_ELBOW_PLOT} to sanity-check this before trusting it blindly.")

    print(f"\nRefitting final model with k = {k_star} on the FULL dataset "
          f"({X.shape[0]:,} series) -- this is the expensive step, be patient ...")
    t0 = time.time()
    final_model = TimeSeriesKMeans(
        n_clusters=k_star, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS,
    )
    labels = final_model.fit_predict(X[..., np.newaxis])
    print(f"  (final fit took {time.time() - t0:.1f}s)")

    plot_clusters(X, labels, k_star)
    save_assignments(keys, labels)

    print("\nCluster sizes:")
    for c in range(k_star):
        print(f"  cluster {c}: {(labels == c).sum():,} dyads")


if __name__ == "__main__":
    main()