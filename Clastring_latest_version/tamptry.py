#!/usr/bin/env python3
"""
Per-age mean / std / median / n for each cluster, plus truncation reasons,
computed from EXISTING runs (the .pkl series + the assignments CSV) -- no refit.

Just press Run in PyCharm: with no arguments it processes all three runs.
The file must sit in the same folder as the run_min5_age15/, run_min8_age15/,
run_min10_age15/ folders (i.e., next to dyad_lifecycle_cluster.py).
"""
import os
import sys
import pickle

import numpy as np
import pandas as pd

DEFAULT_SUFFIXES = ["_min5_age15", "_min8_age15", "_min10_age15"]
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

pd.set_option("display.width", 200)


def process(suffix):
    print("=" * 70)
    print(f"RUN {suffix}")
    print("=" * 70)

    run_dir = os.path.join(SCRIPT_DIR, f"run{suffix}")
    series_path = os.path.join(run_dir, f"dyad_r_series{suffix}.pkl")
    assign_path = os.path.join(run_dir, f"dyad_cluster_assignments{suffix}.csv")
    for p in (series_path, assign_path):
        if not os.path.exists(p):
            print(f"MISSING: {p}\n(skipping this run -- is the script in the right folder?)\n")
            return

    with open(series_path, "rb") as fh:
        series = list(pickle.load(fh)["series"].values())   # same order as in the clustering script
    assign = pd.read_csv(assign_path)
    labels = assign["cluster"].to_numpy()

    # Sanity check that series and assignments are aligned row by row
    assert len(series) == len(labels), "series and assignments differ in length"
    assert all(len(s) == int(l) for s, l in zip(series, assign["length"])), \
        "series lengths do not match the 'length' column -- files are not aligned"

    # ---------- truncation reasons ----------
    print("\nTruncation reasons (rows) by cluster (columns):")
    ct = pd.crosstab(assign["truncation_reason"], assign["cluster"], margins=True)
    print(ct.to_string())
    print("\nShares of all dyads:")
    print((assign["truncation_reason"].value_counts(normalize=True) * 100).round(1).to_string())
    ct.to_csv(os.path.join(run_dir, f"truncation_reasons{suffix}.csv"))

    # ---------- per-age stats ----------
    max_len = max(len(s) for s in series)
    padded = np.full((len(series), max_len), np.nan)
    for i, s in enumerate(series):
        padded[i, :len(s)] = s

    rows = []
    for c in np.unique(labels):
        members = padded[labels == c]
        for a in range(max_len):
            col = members[:, a]
            col = col[~np.isnan(col)]
            if len(col):
                rows.append(dict(cluster=int(c), age=a, n=len(col),
                                 mean=col.mean(), std=col.std(), median=np.median(col)))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(run_dir, f"per_age_stats{suffix}.csv"), index=False)
    print("\nPer-age statistics:")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()


def main():
    suffixes = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_SUFFIXES
    for s in suffixes:
        process(s)


if __name__ == "__main__":
    main()