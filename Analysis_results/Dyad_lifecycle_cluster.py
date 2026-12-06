#!/usr/bin/env python3
"""
Stage 3 (v3) of the dyad-lifecycle-clustering pipeline.

Same DTW time-series k-means clustering as before, but takes --run-suffix
as a CLI argument (matching whatever dyad_lifecycle_build_series.py
produced) instead of a hardcoded constant -- so sweeping configurations
(e.g. MIN_ACTIVE_YEARS in {5, 8, 10}, with or without an age cap) needs
no manual editing between runs.

Example:
    python dyad_lifecycle_cluster.py --run-suffix _min5_ageUncapped
    python dyad_lifecycle_cluster.py --run-suffix _min8_ageUncapped
    python dyad_lifecycle_cluster.py --run-suffix _min10_ageUncapped

Run:
    pip install tslearn matplotlib pandas --break-system-packages
"""

import os
import pickle
import time
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tslearn.clustering import TimeSeriesKMeans
from tslearn.utils import to_time_series_dataset

# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# node_index.csv lives inside THIS script's own dyad_events/ folder
# (produced by dyad_lifecycle_extract.py) -- self-contained, no
# dependency on any other project folder.
# Shared event tables of the pipeline (READ only) -- lives in the original clustering folder.
NODE_INDEX_PATH = os.path.join(r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\Clastring_latest_version\dyad_events", "node_index.csv")

K_RANGE      = range(1, 9)
RANDOM_STATE = 42
N_JOBS       = -1
ELBOW_SAMPLE_SIZE = 5_000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, required=True,
                    help="Must match the RUN_SUFFIX used/derived by "
                         "dyad_lifecycle_build_series.py, e.g. '_min5_ageUncapped'.")
    return p.parse_args()


def load_series(series_path):
    with open(series_path, "rb") as fh:
        payload = pickle.load(fh)
    series_dict = payload["series"]
    meta_dict = payload.get("meta", {})
    keys = list(series_dict.keys())
    series_list = [series_dict[k] for k in keys]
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


def scan_k(X_scan, n_full, out_elbow_plot):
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
    fig.savefig(out_elbow_plot, dpi=200)
    print(f"Elbow plot saved to {out_elbow_plot}")
    return inertias


def plot_clusters(series_list, labels, k, run_suffix, out_cluster_plot):
    max_len = max(len(s) for s in series_list)
    padded = np.full((len(series_list), max_len), np.nan)
    for i, s in enumerate(series_list):
        padded[i, :len(s)] = s

    y_label = r"Raw $r_{ij}(t)$" if "raw" in run_suffix else r"Smoothed $r_{ij}(t)$"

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
        valid = n_valid >= max(5, 0.01 * len(members))
        ax.plot(ages[valid], mean[valid], color=colors[c], lw=2,
                label=f"Cluster {c} (n={len(members)})")
        ax.fill_between(ages[valid], (mean - std)[valid], (mean + std)[valid],
                         color=colors[c], alpha=0.15)

    ax.set_xlabel("Dyad age (years since first shared work)")
    ax.set_ylabel(y_label)
    ax.set_title("Dyad lifecycle clusters (mean $\\pm$ std, variable-length aware)")
    ax.set_xticks(np.arange(max_len))          # one tick per year, not auto-spaced
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_cluster_plot, dpi=300)
    print(f"Cluster trajectory plot saved to {out_cluster_plot}")


def save_assignments(keys, labels, meta_dict, out_assignments):
    df = pd.DataFrame(keys, columns=["a_idx", "b_idx"])
    df["cluster"] = labels
    df["length"] = [meta_dict.get(k, {}).get("length") for k in keys]
    df["first_year"] = [meta_dict.get(k, {}).get("first_year") for k in keys]
    df["truncation_reason"] = [meta_dict.get(k, {}).get("truncation_reason") for k in keys]

    if os.path.exists(NODE_INDEX_PATH):
        node_index = pd.read_csv(NODE_INDEX_PATH)
        id_map = dict(zip(node_index["node_idx"], node_index["element_id"]))
        df["a_element_id"] = df["a_idx"].map(id_map)
        df["b_element_id"] = df["b_idx"].map(id_map)
    else:
        print(f"NOTE: {NODE_INDEX_PATH} not found -- saving without elementId mapping.")

    df.to_csv(out_assignments, index=False)
    print(f"Cluster assignments saved to {out_assignments}")


def main():
    args = parse_args()
    run_suffix = args.run_suffix

    run_dir = os.path.join(SCRIPT_DIR, f"run{run_suffix}")
    os.makedirs(run_dir, exist_ok=True)

    series_path = os.path.join(run_dir, f"dyad_r_series{run_suffix}.pkl")
    out_elbow_plot = os.path.join(run_dir, f"dyad_cluster_elbow{run_suffix}.png")
    out_cluster_plot = os.path.join(run_dir, f"dyad_cluster_trajectories{run_suffix}.png")
    out_assignments = os.path.join(run_dir, f"dyad_cluster_assignments{run_suffix}.csv")

    keys, series_list, meta_dict = load_series(series_path)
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
    inertias = scan_k(X_scan, n_full=len(series_list), out_elbow_plot=out_elbow_plot)
    print(f"  (elbow scan took {time.time() - t0:.1f}s)")

    k_star = find_elbow_k(K_RANGE, inertias)
    print(f"\nElbow method selected k = {k_star}. "
          f"Inspect {out_elbow_plot} to sanity-check this before trusting it blindly.")

    print(f"\nBuilding full padded dataset ({len(series_list):,} series) and "
          f"refitting final model with k = {k_star} -- this is the expensive step ...")
    X_full = to_time_series_dataset(series_list)
    t0 = time.time()
    final_model = TimeSeriesKMeans(
        n_clusters=k_star, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS,
    )
    labels = final_model.fit_predict(X_full)
    print(f"  (final fit took {time.time() - t0:.1f}s)")

    plot_clusters(series_list, labels, k_star, run_suffix, out_cluster_plot)
    save_assignments(keys, labels, meta_dict, out_assignments)

    print("\nCluster sizes:")
    for c in range(k_star):
        print(f"  cluster {c}: {(labels == c).sum():,} dyads")


if __name__ == "__main__":
    main()