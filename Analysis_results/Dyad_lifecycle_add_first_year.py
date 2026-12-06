#!/usr/bin/env python3
"""
Adds a 'first_year' column to an existing dyad_cluster_assignments*.csv by
joining it from the metadata already stored in the corresponding
dyad_r_series*.pkl (produced by dyad_lifecycle_build_series.py). This
avoids re-running the expensive DTW clustering just to expose a field that
was already computed and saved, just not previously written to the CSV.

Run:
    python dyad_lifecycle_add_first_year.py
"""

import os
import pickle
import argparse

import pandas as pd

# ----------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, required=True,
                    help="Must match the RUN_SUFFIX used by "
                         "dyad_lifecycle_build_series.py / dyad_lifecycle_cluster.py, "
                         "e.g. '_min5_ageUncapped'.")
    return p.parse_args()


args = parse_args()
RUN_SUFFIX = args.run_suffix

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(SCRIPT_DIR, f"run{RUN_SUFFIX}")
SERIES_PATH = os.path.join(RUN_DIR, f"dyad_r_series{RUN_SUFFIX}.pkl")
ASSIGNMENTS_PATH = os.path.join(RUN_DIR, f"dyad_cluster_assignments{RUN_SUFFIX}.csv")
OUT_PATH = ASSIGNMENTS_PATH   # overwrite in place; change if you want a separate file


def main():
    print(f"Loading metadata from {SERIES_PATH} ...")
    with open(SERIES_PATH, "rb") as fh:
        payload = pickle.load(fh)
    meta_dict = payload["meta"]

    print(f"Loading assignments from {ASSIGNMENTS_PATH} ...")
    df = pd.read_csv(ASSIGNMENTS_PATH)

    df["first_year"] = [
        meta_dict.get((row.a_idx, row.b_idx), {}).get("first_year")
        for row in df.itertuples()
    ]

    n_missing = df["first_year"].isna().sum()
    print(f"Joined first_year for {len(df) - n_missing:,} / {len(df):,} rows "
          f"({n_missing:,} missing -- should be 0).")

    df.to_csv(OUT_PATH, index=False)
    print(f"Saved updated assignments to {OUT_PATH}")


if __name__ == "__main__":
    main()