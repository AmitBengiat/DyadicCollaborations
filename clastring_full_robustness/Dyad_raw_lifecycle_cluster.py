#!/usr/bin/env python3
"""
Stage 3 (v2) of the dyad-lifecycle-clustering pipeline.

Loads dyad_r_series*.pkl (v2 format: {"series": {...}, "meta": {...}})
produced by dyad_lifecycle_build_series.py, where each dyad's r_ij(t)
trajectory now has its OWN true length (truncated at data cutoff or at
a partner's retirement -- no artificial flat padding). Clusters these
variable-length trajectories with DTW time-series k-means, using
tslearn's to_time_series_dataset, which NaN-pads shorter series and
correctly restricts DTW computation to each series' real (non-NaN)
length.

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
from tslearn.utils import to_time_series_dataset

# ----------------------------------------------------------------------
RUN_SUFFIX = "_min5_age15_raw"

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
SERIES_PATH  = os.path.join(SCRIPT_DIR, f"dyad_r_series{RUN_SUFFIX}.pkl")
NODE_INDEX_PATH = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\clastring_full\dyad_events\node_index.csv"

K_RANGE      = range(1, 9)
RANDOM_STATE = 42
N_JOBS       = -1

ELBOW_SAMPLE_SIZE = 5_000

OUT_ELBOW_PLOT   = os.path.join(SCRIPT_DIR, f"dyad_cluster_elbow{RUN_SUFFIX}.png")
OUT_CLUSTER_PLOT = os.path.join(SCRIPT_DIR, f"dyad_cluster_trajectories{RUN_SUFFIX}.png")
OUT_ASSIGNMENTS  = os.path.join(SCRIPT_DIR, f"dyad_cluster_assignments{RUN_SUFFIX}.csv")


def load_series():
    with open(SERIES_PATH, "rb") as fh:
        payload = pickle.load(fh)
    series_dict = payload["series"]
    meta_dict = payload.get("meta", {})
    keys = list(series_dict.keys())
    series_list = [series_dict[k] for k in keys]   # list of 1D arrays, variable length
    return keys, series_list, meta_dict


def find_elbow_k(ks, inertias):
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
    return int(ks[int(np.argmax(distances))])


def scan_k(X_scan, n_full):
    print(f"Scanning k in {list(K_RANGE)} with DTW time-series k-means "
          f"(n={X_scan.shape[0]:,} series used for the scan"
          + (f", out of {n_full:,} total" if X_scan.shape[0] != n_full else "")
          + f", max_len={X_scan.shape[1]}) ...")
    inertias = []
    for k in K_RANGE:
        model = TimeSeriesKMeans(
            n_clusters=k, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS,
        )
        model.fit(X_scan)
        inertias.append(model.inertia_)
        print(f"  k={k}: inertia={model.inertia_:.4f}")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(list(K_RANGE), inertias, marker="o")
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel("Inertia (DTW)")
    ax.set_title("Elbow scan -- dyad lifecycle clusters (variable length)")
    fig.tight_layout()
    fig.savefig(OUT_ELBOW_PLOT, dpi=200)
    print(f"Elbow plot saved to {OUT_ELBOW_PLOT}")
    return inertias


def plot_clusters(series_list, labels, k):
    """Plot mean +/- std per cluster using nanmean/nanstd, so that ages
    beyond a given dyad's real (truncated) length simply don't
    contribute to that age's average -- no artificial flattening."""
    max_len = max(len(s) for s in series_list)
    padded = np.full((len(series_list), max_len), np.nan)
    for i, s in enumerate(series_list):
        padded[i, :len(s)] = s

    y_label = r"Raw $r_{ij}(t)$" if "raw" in RUN_SUFFIX else r"Smoothed $r_{ij}(t)$"

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ages = np.arange(max_len)
    colors = plt.cm.tab10(np.linspace(0, 1, k))

    for c in range(k):
        members = padded[labels == c]
        if len(members) == 0:
            continue
        with np.errstate(all="ignore"):
            mean = np.nanmean(members, axis=0)
            std = np.nanstd(members, axis=0)
        n_valid = np.sum(~np.isnan(members), axis=0)
        valid = n_valid >= max(5, 0.01 * len(members))  # hide ages with too few survivors
        ax.plot(ages[valid], mean[valid], color=colors[c], lw=2,
                label=f"Cluster {c} (n={len(members)})")
        ax.fill_between(ages[valid], (mean - std)[valid], (mean + std)[valid],
                         color=colors[c], alpha=0.15)

    ax.set_xlabel("Dyad age (years since first shared work)")
    ax.set_ylabel(y_label)
    ax.set_title("Dyad lifecycle clusters (mean $\\pm$ std, variable-length aware)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_CLUSTER_PLOT, dpi=300)
    print(f"Cluster trajectory plot saved to {OUT_CLUSTER_PLOT}")


def save_assignments(keys, labels, meta_dict):
    df = pd.DataFrame(keys, columns=["a_idx", "b_idx"])
    df["cluster"] = labels
    df["length"] = [meta_dict.get(k, {}).get("length") for k in keys]
    df["truncation_reason"] = [meta_dict.get(k, {}).get("truncation_reason") for k in keys]

    if os.path.exists(NODE_INDEX_PATH):
        node_index = pd.read_csv(NODE_INDEX_PATH)
        id_map = dict(zip(node_index["node_idx"], node_index["element_id"]))
        df["a_element_id"] = df["a_idx"].map(id_map)
        df["b_element_id"] = df["b_idx"].map(id_map)
    else:
        print(f"NOTE: {NODE_INDEX_PATH} not found -- saving without elementId mapping.")

    df.to_csv(OUT_ASSIGNMENTS, index=False)
    print(f"Cluster assignments saved to {OUT_ASSIGNMENTS}")


def main():
    keys, series_list, meta_dict = load_series()
    lengths = [len(s) for s in series_list]
    print(f"Loaded {len(series_list):,} dyad trajectories "
          f"(length range: {min(lengths)}-{max(lengths)}, mean {np.mean(lengths):.1f}).")

    reasons = pd.Series([meta_dict.get(k, {}).get("truncation_reason") for k in keys]).value_counts()
    print("Truncation reasons:")
    print(reasons.to_string())

    rng = np.random.default_rng(RANDOM_STATE)
    if ELBOW_SAMPLE_SIZE and len(series_list) > ELBOW_SAMPLE_SIZE:
        sample_idx = rng.choice(len(series_list), size=ELBOW_SAMPLE_SIZE, replace=False)
        scan_list = [series_list[i] for i in sample_idx]
    else:
        scan_list = series_list
    X_scan = to_time_series_dataset(scan_list)

    t0 = time.time()
    inertias = scan_k(X_scan, n_full=len(series_list))
    print(f"  (elbow scan took {time.time() - t0:.1f}s)")

    k_star = find_elbow_k(K_RANGE, inertias)
    print(f"\nElbow method selected k = {k_star}. "
          f"Inspect {OUT_ELBOW_PLOT} to sanity-check this before trusting it blindly.")

    print(f"\nBuilding full padded dataset ({len(series_list):,} series) and "
          f"refitting final model with k = {k_star} -- this is the expensive step ...")
    X_full = to_time_series_dataset(series_list)
    t0 = time.time()
    final_model = TimeSeriesKMeans(
        n_clusters=k_star, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS,
    )
    labels = final_model.fit_predict(X_full)
    print(f"  (final fit took {time.time() - t0:.1f}s)")

    plot_clusters(series_list, labels, k_star)
    save_assignments(keys, labels, meta_dict)

    print("\nCluster sizes:")
    for c in range(k_star):
        print(f"  cluster {c}: {(labels == c).sum():,} dyads")


if __name__ == "__main__":
    main()