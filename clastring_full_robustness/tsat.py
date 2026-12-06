#!/usr/bin/env python3
"""
Quick inspection of a dyad_r_series*.pkl file (works for both the
smoothed and the raw/_recovered versions -- just point PKL_PATH at
whichever one you want to look at).

Shows:
  1. How many dyads, and the {"series", "meta"} structure.
  2. A handful of individual (a_idx, b_idx) entries printed as tables,
     with their metadata (length, first_year, truncation_reason).
  3. Summary stats over 'length' and 'truncation_reason'.
  4. A plot of N_EXAMPLES individual dyad trajectories (raw noise, not
     cluster averages) so you can see what the clustering actually saw
     for specific dyads.
  5. Optionally maps a_idx/b_idx back to elementId via node_index.csv,
     if available, so you can identify the actual researchers.

Run:
    pip install matplotlib pandas --break-system-packages
    python dyad_lifecycle_inspect_pkl.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PKL_PATH = os.path.join(SCRIPT_DIR, "dyad_r_series_min5_age15_raw.pkl")
NODE_INDEX_PATH = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\clastring_full\dyad_events\node_index.csv"

N_EXAMPLES = 8          # how many individual dyads to print/plot
RANDOM_STATE = 42


def main():
    print(f"Loading {PKL_PATH} ...")
    with open(PKL_PATH, "rb") as fh:
        payload = pickle.load(fh)

    series_dict = payload["series"]
    meta_dict = payload["meta"]
    print(f"Total dyads: {len(series_dict):,}\n")

    # ---- Summary stats ----
    meta_df = pd.DataFrame.from_dict(meta_dict, orient="index")
    meta_df.index = pd.MultiIndex.from_tuples(meta_df.index, names=["a_idx", "b_idx"])
    print("=== length summary ===")
    print(meta_df["length"].describe())
    print("\n=== truncation_reason counts ===")
    print(meta_df["truncation_reason"].value_counts())

    # ---- Optional elementId lookup ----
    id_map = None
    if os.path.exists(NODE_INDEX_PATH):
        node_index = pd.read_csv(NODE_INDEX_PATH)
        id_map = dict(zip(node_index["node_idx"], node_index["element_id"]))

    # ---- Sample a handful of dyads ----
    rng = np.random.default_rng(RANDOM_STATE)
    keys = list(series_dict.keys())
    sample_keys = [keys[i] for i in rng.choice(len(keys), size=min(N_EXAMPLES, len(keys)), replace=False)]

    print(f"\n=== {len(sample_keys)} example dyads ===")
    for (a, b) in sample_keys:
        s = series_dict[(a, b)]
        m = meta_dict[(a, b)]
        a_label = id_map.get(a, a) if id_map else a
        b_label = id_map.get(b, b) if id_map else b
        print(f"\nDyad ({a_label}, {b_label})  |  first_year={m['first_year']}  "
              f"length={m['length']}  truncation_reason={m['truncation_reason']}")
        print("  r_ij(t):", np.round(s, 4).tolist())

    # ---- Plot the sampled dyads ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (a, b) in sample_keys:
        s = series_dict[(a, b)]
        ax.plot(range(len(s)), s, marker="o", ms=3, lw=1,
                label=f"({a},{b})", alpha=0.8)
    ax.set_xlabel("Dyad age (years since first shared work)")
    ax.set_ylabel(r"$r_{ij}(t)$")
    ax.set_title(f"{N_EXAMPLES} individual dyad trajectories (from {os.path.basename(PKL_PATH)})")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path = os.path.join(SCRIPT_DIR, "dyad_series_examples.png")
    fig.savefig(out_path, dpi=200)
    print(f"\nExample plot saved to {out_path}")


if __name__ == "__main__":
    main()