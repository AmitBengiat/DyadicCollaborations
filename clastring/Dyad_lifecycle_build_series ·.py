#!/usr/bin/env python3
"""
Stage 2 of the dyad-lifecycle-clustering pipeline.

Consumes the node_events / dyad_events parquet tables written by
dyad_lifecycle_extract.py and builds, for every sufficiently long-lived
dyad, a dyad-age-indexed, exponentially smoothed r_ij(t) series:

  1. Aggregate events to (id, year) totals, then cumulative-sum over year
     -> W_i(t) per researcher and w_ij(t) per dyad   (Eqs. 1-2, Methods).
  2. For each dyad-year row, attach W_a(t) and W_b(t) via merge_asof
     (most recent cumulative value at or before that year).
  3. r_ij(t) = w_ij(t) / sqrt(W_a(t) * W_b(t))        (Eq. 2/3, Methods).
  4. Re-index each dyad's series onto "dyad age" (years since the dyad's
     first shared work), so dyads formed in different decades are
     directly comparable -- forward-filling between active years.
  5. Apply exponential smoothing (Eq. 4, Methods) with parameter ALPHA.
  6. Keep only dyads with >= MIN_ACTIVE_YEARS distinct active years
     (tune this using dyad_longevity_diagnostic.py's output first).
  7. Save {(a_idx, b_idx): smoothed_r_array} to disk for tslearn
     time-series k-means clustering (next stage, not yet built here).

Run:
    pip install pandas pyarrow --break-system-packages
    python dyad_lifecycle_build_series.py
"""

import os
import pickle

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# EVENTS_DIR is resolved relative to THIS script's location (not the
# current working directory), so it works whether you run this from
# the project root or from a subfolder. If dyad_lifecycle_extract.py
# wrote its output elsewhere, just hardcode the absolute path instead,
# e.g.: EVENTS_DIR = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\dyad_events"
SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
EVENTS_DIR      = os.path.join(SCRIPT_DIR, "dyad_events")
NODE_EVENTS_DIR = os.path.join(EVENTS_DIR, "node_events")
DYAD_EVENTS_DIR = os.path.join(EVENTS_DIR, "dyad_events")

ALPHA             = 0.3   # exponential smoothing parameter (Eq. 4, Methods)
MIN_ACTIVE_YEARS  = 8     # longevity filter -- set from the diagnostic script's output
MAX_DYAD_AGE      = 30    # length of the dense series each dyad is padded/truncated to

OUT_PATH = "dyad_r_series.pkl"


def load_events(events_dir):
    return pd.read_parquet(events_dir)


def cumulative_by_id(df, id_cols):
    """(id_cols..., year, contrib) -> (id_cols..., year, cum_contrib),
    one row per (id, year that had activity); cum_contrib is the running
    total up to and including that year."""
    yearly = df.groupby(id_cols + ["year"], as_index=False)["contrib"].sum()
    yearly = yearly.sort_values(id_cols + ["year"])
    yearly["cum_contrib"] = yearly.groupby(id_cols)["contrib"].cumsum()
    return yearly


def attach_node_cumulative(dyad_yearly, node_cum, node_id_col, out_col):
    """merge_asof the node's cumulative W(t) onto each dyad-year row,
    taking the most recent W value at or before that year."""
    left = dyad_yearly.sort_values("year").rename(columns={node_id_col: "node_idx"}).copy()
    right = node_cum.sort_values("year")[["node_idx", "year", "cum_contrib"]].copy()
    # 'year' can come back as different integer widths (e.g. int16 from
    # parquet vs int64 from numpy arange arithmetic) -- merge_asof requires
    # an exact dtype match on the join key, so normalize both sides.
    left["year"] = left["year"].astype("int64")
    right["year"] = right["year"].astype("int64")
    left["node_idx"] = left["node_idx"].astype("int64")
    right["node_idx"] = right["node_idx"].astype("int64")
    merged = pd.merge_asof(left, right, on="year", by="node_idx", direction="backward")
    merged = merged.rename(columns={"cum_contrib": out_col, "node_idx": node_id_col})
    return merged


def exponential_smooth(series, alpha=ALPHA):
    smoothed = np.empty_like(series, dtype=np.float64)
    smoothed[0] = series[0]
    for t in range(1, len(series)):
        smoothed[t] = alpha * series[t] + (1 - alpha) * smoothed[t - 1]
    return smoothed


def densify_and_smooth(grp):
    """grp: rows for ONE dyad, sorted by dyad_age, with r_ij_t at each
    active age. Forward-fill onto a dense 0..MAX_DYAD_AGE grid (r_ij is
    piecewise-constant between active years), then exponentially smooth."""
    ages = grp["dyad_age"].to_numpy()
    r_vals = grp["r_ij_t"].to_numpy()

    dense = np.full(MAX_DYAD_AGE + 1, np.nan)
    for age, r in zip(ages, r_vals):
        if 0 <= age <= MAX_DYAD_AGE:
            dense[age] = r

    last = r_vals[0]
    for t in range(MAX_DYAD_AGE + 1):
        if np.isnan(dense[t]):
            dense[t] = last
        else:
            last = dense[t]

    return exponential_smooth(dense)


def build_dense_skeleton(kept_first_years, global_max_year, max_dyad_age):
    """One row per (a_idx, b_idx, dyad_age) for every kept dyad, from
    age 0 up to max_dyad_age, capped so the resulting calendar year never
    exceeds global_max_year (no extrapolating past the observed data)."""
    ages = np.arange(0, max_dyad_age + 1)
    n_dyads = len(kept_first_years)

    skeleton = kept_first_years.reset_index()  # columns: a_idx, b_idx, year (=first_year)
    skeleton = skeleton.rename(columns={"year": "first_year"})
    skeleton = skeleton.loc[skeleton.index.repeat(len(ages))].reset_index(drop=True)
    skeleton["dyad_age"] = np.tile(ages, n_dyads)
    skeleton["year"] = skeleton["first_year"] + skeleton["dyad_age"]
    skeleton = skeleton[skeleton["year"] <= global_max_year].drop(columns=["first_year"])
    return skeleton


def main():
    print("Loading event tables ...")
    node_events = load_events(NODE_EVENTS_DIR)
    dyad_events = load_events(DYAD_EVENTS_DIR)
    print(f"  node_events: {len(node_events):,} rows | dyad_events: {len(dyad_events):,} rows")

    global_max_year = int(max(node_events["year"].max(), dyad_events["year"].max()))

    print("Building cumulative W_i(t) per researcher ...")
    node_cum = cumulative_by_id(node_events, ["node_idx"])

    print("Building cumulative w_ij(t) per dyad (sparse: only years with new joint work) ...")
    dyad_cum_sparse = cumulative_by_id(dyad_events, ["a_idx", "b_idx"])
    dyad_cum_sparse = dyad_cum_sparse.rename(columns={"cum_contrib": "w_ij_t"})

    print(f"Filtering to dyads with >= {MIN_ACTIVE_YEARS} active years ...")
    n_active = dyad_cum_sparse.groupby(["a_idx", "b_idx"])["year"].nunique()
    kept_pairs = n_active[n_active >= MIN_ACTIVE_YEARS].index
    print(f"  kept {len(kept_pairs):,} / {len(n_active):,} dyads")

    if len(kept_pairs) == 0:
        print("\nWARNING: no dyads passed the filter. Lower MIN_ACTIVE_YEARS, "
              "or re-run dyad_lifecycle_extract.py with EDGE_LIMIT=None to scan "
              "the full graph instead of a sample.")
        return

    first_years = (
        dyad_cum_sparse.groupby(["a_idx", "b_idx"])["year"].min()
        .loc[kept_pairs]
    )

    print(f"Building dense per-year skeleton (0..{MAX_DYAD_AGE} dyad-age, "
          f"capped at data year {global_max_year}) ...")
    skeleton = build_dense_skeleton(first_years, global_max_year, MAX_DYAD_AGE)
    print(f"  skeleton rows: {len(skeleton):,}")

    print("Forward-filling w_ij(t) onto the dense skeleton (constant between "
          "dyad-specific publications) ...")
    skeleton = skeleton.merge(
        dyad_cum_sparse[["a_idx", "b_idx", "year", "w_ij_t"]],
        on=["a_idx", "b_idx", "year"], how="left",
    ).sort_values(["a_idx", "b_idx", "year"])
    skeleton["w_ij_t"] = skeleton.groupby(["a_idx", "b_idx"])["w_ij_t"].ffill()

    print("Attaching W_a(t) and W_b(t) at EVERY year in the skeleton (this is "
          "what lets r_ij decay even without new dyad-specific publications, "
          "since W_a/W_b keep growing from each researcher's other work) ...")
    skeleton = attach_node_cumulative(skeleton, node_cum, "a_idx", "W_a_t")
    skeleton = attach_node_cumulative(skeleton, node_cum, "b_idx", "W_b_t")

    print("Computing r_ij(t) at every year ...")
    denom = np.sqrt(skeleton["W_a_t"].to_numpy() * skeleton["W_b_t"].to_numpy())
    skeleton["r_ij_t"] = np.where(denom > 0, skeleton["w_ij_t"] / denom, 0.0)

    print(f"Densifying to a fixed 0..{MAX_DYAD_AGE} grid and smoothing (alpha={ALPHA}) ...")
    series_dict = {}
    n_kept = 0
    for (a, b), grp in skeleton.groupby(["a_idx", "b_idx"], sort=False):
        grp = grp.sort_values("dyad_age")
        dense = np.full(MAX_DYAD_AGE + 1, np.nan)
        dense[grp["dyad_age"].to_numpy()] = grp["r_ij_t"].to_numpy()
        # ages beyond global_max_year were dropped from the skeleton -- hold
        # the last known value flat for those (researcher/dyad data ends)
        last = dense[~np.isnan(dense)][0] if np.any(~np.isnan(dense)) else 0.0
        for t in range(MAX_DYAD_AGE + 1):
            if np.isnan(dense[t]):
                dense[t] = last
            else:
                last = dense[t]
        series_dict[(a, b)] = exponential_smooth(dense)
        n_kept += 1
        if n_kept % 20_000 == 0:
            print(f"  ... {n_kept:,} dyads processed so far")

    print(f"\nKept {n_kept:,} dyads.")

    with open(OUT_PATH, "wb") as fh:
        pickle.dump(series_dict, fh)
    print(f"Saved dyad r_ij(t) series to {OUT_PATH} -- ready for tslearn clustering.")


if __name__ == "__main__":
    main()