#!/usr/bin/env python3
"""
Stage 2 (v2) of the dyad-lifecycle-clustering pipeline.

Builds a dyad-age-indexed, exponentially smoothed r_ij(t) series for
every sufficiently long-lived dyad -- same core logic as v1 -- but fixes
a methodological issue: v1 forward-filled every dyad out to a fixed
MAX_DYAD_AGE, which silently manufactured "flat" tails in two situations
that have nothing to do with real collaboration stability:

  (a) The dyad started recently, so there simply isn't MAX_DYAD_AGE years
      of data yet (we only have data through GLOBAL_MAX_YEAR).
  (b) One of the two researchers effectively RETIRED -- stopped
      publishing anything, anywhere, for >= RETIREMENT_GAP_YEARS
      consecutive years -- so W_i(t) and w_ij(t) both freeze not because
      the collaboration stabilized, but because there's no more activity
      to measure.

This version instead:
  1. Detects retirement per researcher from their own full publication
     record (node.works), for every researcher appearing in a kept dyad.
  2. Truncates each dyad's series at the EARLIER of: MAX_DYAD_AGE,
     GLOBAL_MAX_YEAR, or (either partner's retirement year - 1).
  3. Produces a VARIABLE-LENGTH series per dyad (no padding) -- ready for
     tslearn, which natively supports variable-length DTW clustering via
     to_time_series_dataset.
  4. Drops dyads whose truncated series ends up shorter than
     MIN_SERIES_LENGTH (too little real signal left to cluster on).
  5. Records, per dyad, WHY it was truncated (if at all) -- 'retirement',
     'data_cutoff', or 'none' (reached the full MAX_DYAD_AGE) -- as
     metadata saved alongside the series.

Run:
    pip install neo4j pandas pyarrow --break-system-packages
    python dyad_lifecycle_build_series.py
"""

import os
import re
import json
import pickle

import numpy as np
import pandas as pd
from neo4j import GraphDatabase

# ----------------------------------------------------------------------
SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
# NOTE: pointing this at the dyad_events/ already extracted by
# dyad_lifecycle_extract.py. Adjust if your extraction lives elsewhere.
EVENTS_DIR      = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\clastring_full\dyad_events"
NODE_EVENTS_DIR = os.path.join(EVENTS_DIR, "node_events")
DYAD_EVENTS_DIR = os.path.join(EVENTS_DIR, "dyad_events")
NODE_INDEX_PATH = os.path.join(EVENTS_DIR, "node_index.csv")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

ALPHA               = 0.3   # exponential smoothing parameter (Eq. 4, Methods)
MIN_ACTIVE_YEARS    = 5     # longevity filter (years with new dyad-specific work)
MAX_DYAD_AGE        = 15    # upper cap on dyad-age series length (was 30)
RETIREMENT_GAP_YEARS = 3    # >= this many consecutive silent years => "retired"
MIN_SERIES_LENGTH   = 3     # drop dyads whose truncated series ends up shorter than this

RUN_SUFFIX = "_min5_age15"
OUT_PATH = os.path.join(SCRIPT_DIR, f"dyad_r_series{RUN_SUFFIX}.pkl")


# ----------------------------------------------------------------------
# Event loading + cumulative-sum helpers (same as v1)
# ----------------------------------------------------------------------
def load_events(events_dir):
    return pd.read_parquet(events_dir)


def cumulative_by_id(df, id_cols):
    yearly = df.groupby(id_cols + ["year"], as_index=False)["contrib"].sum()
    yearly = yearly.sort_values(id_cols + ["year"])
    yearly["cum_contrib"] = yearly.groupby(id_cols)["contrib"].cumsum()
    return yearly


def attach_node_cumulative(dyad_yearly, node_cum, node_id_col, out_col):
    left = dyad_yearly.sort_values("year").rename(columns={node_id_col: "node_idx"}).copy()
    right = node_cum.sort_values("year")[["node_idx", "year", "cum_contrib"]].copy()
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


def build_dense_skeleton(kept_first_years, global_max_year, max_dyad_age):
    ages = np.arange(0, max_dyad_age + 1)
    n_dyads = len(kept_first_years)
    skeleton = kept_first_years.reset_index().rename(columns={"year": "first_year"})
    skeleton = skeleton.loc[skeleton.index.repeat(len(ages))].reset_index(drop=True)
    skeleton["dyad_age"] = np.tile(ages, n_dyads)
    skeleton["year"] = skeleton["first_year"] + skeleton["dyad_age"]
    skeleton = skeleton[skeleton["year"] <= global_max_year].drop(columns=["first_year"])
    return skeleton


# ----------------------------------------------------------------------
# Retirement detection
# ----------------------------------------------------------------------
def parse_works(raw):
    """Same defensive parser used elsewhere: node.works can come back as
    a list of dicts, a list of JSON-object strings, or one big string."""
    if raw is None:
        return []
    if isinstance(raw, list):
        if len(raw) == 0:
            return []
        if isinstance(raw[0], dict):
            return raw
        works = []
        for item in raw:
            works.extend(_parse_one(str(item)))
        return works
    return _parse_one(str(raw))


def _parse_one(raw):
    candidate = raw.strip()
    if not candidate:
        return []
    if not candidate.startswith("["):
        candidate = "[" + candidate + "]"
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        dates = re.findall(r'"publication_date":\s*"(\d{4})-\d{2}-\d{2}"', raw)
        return [{"publication_date": f"{y}-01-01"} for y in dates]


def fetch_retirement_info(element_ids, global_max_year):
    """For each researcher, fetch their full publication record (works)
    and flag them as 'retired' if their last publication is >=
    RETIREMENT_GAP_YEARS years before global_max_year (i.e. they have
    gone silent through the end of the observed data). Returns a
    DataFrame indexed by element_id: last_pub_year, retired, retirement_year.
    """
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    rows = []
    element_ids = list(element_ids)
    print(f"Fetching publication records for {len(element_ids):,} researchers "
          f"(retirement detection) ...")

    BATCH = 5_000
    with driver.session(database=NEO4J_DATABASE) as session:
        for i in range(0, len(element_ids), BATCH):
            batch_ids = element_ids[i:i + BATCH]
            result = session.run(
                "MATCH (n) WHERE elementId(n) IN $ids "
                "RETURN elementId(n) AS element_id, n.works AS works",
                ids=batch_ids,
            )
            for rec in result:
                works = parse_works(rec["works"])
                years = []
                for w in works:
                    d = w.get("publication_date")
                    if d:
                        m = re.match(r"(\d{4})", d)
                        if m:
                            years.append(int(m.group(1)))
                if not years:
                    rows.append({"element_id": rec["element_id"], "last_pub_year": None,
                                 "retired": False, "retirement_year": None})
                    continue
                last_pub_year = max(years)
                gap = global_max_year - last_pub_year
                retired = gap >= RETIREMENT_GAP_YEARS
                rows.append({
                    "element_id": rec["element_id"],
                    "last_pub_year": last_pub_year,
                    "retired": retired,
                    "retirement_year": (last_pub_year + 1) if retired else None,
                })
            print(f"  fetched {min(i + BATCH, len(element_ids)):,} / {len(element_ids):,}")

    driver.close()
    return pd.DataFrame(rows).set_index("element_id")


# ----------------------------------------------------------------------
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
        print("\nWARNING: no dyads passed the filter.")
        return

    first_years = dyad_cum_sparse.groupby(["a_idx", "b_idx"])["year"].min().loc[kept_pairs]

    # ---- Retirement detection for every researcher in a kept dyad ----
    print("Loading node_index.csv for elementId <-> node_idx mapping ...")
    node_index = pd.read_csv(NODE_INDEX_PATH)
    idx_to_eid = dict(zip(node_index["node_idx"], node_index["element_id"]))

    kept_df = pd.DataFrame(list(kept_pairs), columns=["a_idx", "b_idx"])
    unique_idxs = pd.unique(pd.concat([kept_df["a_idx"], kept_df["b_idx"]]))
    element_ids = [idx_to_eid[i] for i in unique_idxs if i in idx_to_eid]

    retirement_df = fetch_retirement_info(element_ids, global_max_year)
    eid_to_idx = {v: k for k, v in idx_to_eid.items()}
    retirement_df["node_idx"] = retirement_df.index.map(eid_to_idx)
    retirement_lookup = retirement_df.dropna(subset=["node_idx"]).set_index("node_idx")

    n_retired = int(retirement_lookup["retired"].sum())
    print(f"  {n_retired:,} / {len(retirement_lookup):,} researchers detected as retired "
          f"(no publications for >= {RETIREMENT_GAP_YEARS} years through {global_max_year})")

    def retirement_cutoff(node_idx):
        """Last calendar year this researcher's activity can still be
        trusted; +inf if not retired / unknown."""
        if node_idx in retirement_lookup.index:
            row = retirement_lookup.loc[node_idx]
            if bool(row["retired"]):
                return int(row["retirement_year"]) - 1
        return np.inf

    print(f"Building dense per-year skeleton (0..{MAX_DYAD_AGE} dyad-age, "
          f"capped at data year {global_max_year}) ...")
    skeleton = build_dense_skeleton(first_years, global_max_year, MAX_DYAD_AGE)
    print(f"  skeleton rows: {len(skeleton):,}")

    print("Forward-filling w_ij(t) onto the dense skeleton ...")
    skeleton = skeleton.merge(
        dyad_cum_sparse[["a_idx", "b_idx", "year", "w_ij_t"]],
        on=["a_idx", "b_idx", "year"], how="left",
    ).sort_values(["a_idx", "b_idx", "year"])
    skeleton["w_ij_t"] = skeleton.groupby(["a_idx", "b_idx"])["w_ij_t"].ffill()

    print("Attaching W_a(t) and W_b(t) at every year in the skeleton ...")
    skeleton = attach_node_cumulative(skeleton, node_cum, "a_idx", "W_a_t")
    skeleton = attach_node_cumulative(skeleton, node_cum, "b_idx", "W_b_t")

    print("Computing r_ij(t) at every year ...")
    denom = np.sqrt(skeleton["W_a_t"].to_numpy() * skeleton["W_b_t"].to_numpy())
    skeleton["r_ij_t"] = np.where(denom > 0, skeleton["w_ij_t"] / denom, 0.0)

    print("Truncating each dyad at data-cutoff / retirement, smoothing, "
          "dropping too-short series ...")
    series_dict = {}
    meta_dict = {}
    n_kept, n_dropped_short, n_trunc_retirement, n_trunc_cutoff, n_full = 0, 0, 0, 0, 0

    for (a, b), grp in skeleton.groupby(["a_idx", "b_idx"], sort=False):
        grp = grp.sort_values("dyad_age")
        first_year = int(first_years.loc[(a, b)])

        data_cap_age = min(MAX_DYAD_AGE, global_max_year - first_year)
        cutoff_a = retirement_cutoff(a)
        cutoff_b = retirement_cutoff(b)
        retire_cap_age = min(cutoff_a, cutoff_b) - first_year  # may be +inf

        final_age_cap = int(min(data_cap_age, retire_cap_age))
        if final_age_cap < 0:
            n_dropped_short += 1
            continue

        length = final_age_cap + 1
        if length < MIN_SERIES_LENGTH:
            n_dropped_short += 1
            continue

        if retire_cap_age < data_cap_age:
            reason = "retirement"
            n_trunc_retirement += 1
        elif final_age_cap < MAX_DYAD_AGE:
            reason = "data_cutoff"
            n_trunc_cutoff += 1
        else:
            reason = "none"
            n_full += 1

        sub = grp[grp["dyad_age"] <= final_age_cap]
        dense = np.full(length, np.nan)
        dense[sub["dyad_age"].to_numpy()] = sub["r_ij_t"].to_numpy()
        # forward-fill internal gaps (years with no NEW dyad work but
        # still within the trusted range) -- age 0 always has a value
        last = dense[0]
        for t in range(length):
            if np.isnan(dense[t]):
                dense[t] = last
            else:
                last = dense[t]

        series_dict[(a, b)] = exponential_smooth(dense)
        meta_dict[(a, b)] = {
            "length": length, "first_year": first_year,
            "truncation_reason": reason,
        }
        n_kept += 1
        if n_kept % 20_000 == 0:
            print(f"  ... {n_kept:,} dyads processed so far")

    print(f"\nKept {n_kept:,} dyads.")
    print(f"  full length (reached MAX_DYAD_AGE): {n_full:,}")
    print(f"  truncated by data cutoff (too young): {n_trunc_cutoff:,}")
    print(f"  truncated by a partner's retirement: {n_trunc_retirement:,}")
    print(f"  dropped (too short after truncation): {n_dropped_short:,}")

    with open(OUT_PATH, "wb") as fh:
        pickle.dump({"series": series_dict, "meta": meta_dict}, fh)
    print(f"Saved variable-length dyad r_ij(t) series + metadata to {OUT_PATH}")


if __name__ == "__main__":
    main()