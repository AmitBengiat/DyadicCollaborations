#!/usr/bin/env python3
"""
Stage 2 (v3) of the dyad-lifecycle-clustering pipeline.

v3.1: new optional --node-events-dir (source of W; default = original
in-graph node_events), and the data cutoff year is taken from the
co-authorship events only.

Same logic as v2 (retirement-aware, variable-length, no artificial
forward-fill), but:

  1. MAX_DYAD_AGE is now a CLI argument. Passing 0 (or omitting it)
     means UNCAPPED: a dyad's trajectory is truncated only at the
     genuine data cutoff (GLOBAL_MAX_YEAR) or at a partner's detected
     retirement -- never at an arbitrary fixed age ceiling. This also
     retires the old, slightly misleading 'none' truncation_reason
     (which used to mean "hit the arbitrary cap", not "wasn't
     truncated") -- with no cap, that category can no longer occur, so
     every truncation_reason now reflects a real, data-driven boundary.

  2. RUN_SUFFIX is auto-derived from --min-active-years and
     --max-dyad-age, so sweeping MIN_ACTIVE_YEARS in {5, 8, 10} (or any
     other set of configurations) is just a different CLI call -- no
     manual editing of constants in the file.

Examples:
    python dyad_lifecycle_build_series.py --min-active-years 5
        -> uncapped age, RUN_SUFFIX = "_min5_ageUncapped"
    python dyad_lifecycle_build_series.py --min-active-years 8 --max-dyad-age 15
        -> RUN_SUFFIX = "_min8_age15"

Run:
    pip install neo4j pandas pyarrow --break-system-packages
"""

import os
import re
import json
import time
import pickle
import argparse

import numpy as np
import pandas as pd
from neo4j import GraphDatabase

# ----------------------------------------------------------------------
SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
# Points at the dyad_events/ produced by dyad_lifecycle_extract.py --
# relative to THIS script's own folder, so the whole pipeline is
# self-contained wherever you place these files (no dependency on any
# other, older project folder).
# Shared event tables of the pipeline (READ only) -- lives in the original clustering folder.
EVENTS_DIR      = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\Clastring_latest_version\dyad_events"
NODE_EVENTS_DIR = os.path.join(EVENTS_DIR, "node_events")
DYAD_EVENTS_DIR = os.path.join(EVENTS_DIR, "dyad_events")
NODE_INDEX_PATH = os.path.join(EVENTS_DIR, "node_index.csv")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

ALPHA                 = 0.3   # exponential smoothing parameter (Eq. 4, Methods)
RETIREMENT_GAP_YEARS  = 3     # >= this many consecutive silent years => "retired"
MIN_SERIES_LENGTH     = 3     # drop dyads whose truncated series ends up shorter than this


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--min-active-years", type=int, required=True,
                    help="Longevity filter: dyad must have new joint work in at "
                         "least this many distinct years to be retained.")
    p.add_argument("--max-dyad-age", type=int, default=0,
                    help="Upper cap on dyad-age series length, in years. "
                         "0 (default) means UNCAPPED -- truncate only at the "
                         "data cutoff or a partner's retirement.")
    p.add_argument("--node-events-dir", type=str, default=None,
                    help="Folder with the researcher-level events used for W "
                         "(same format as dyad_events/node_events). Default: the "
                         "original in-graph node_events. For the corrected W, pass "
                         "the node_events_final folder produced by Stage W3.")
    p.add_argument("--run-suffix", type=str, default=None,
                    help="Override the auto-derived RUN_SUFFIX if you want a "
                         "custom output filename.")
    return p.parse_args()


def derive_run_suffix(min_active_years, max_dyad_age, override=None):
    if override:
        return override
    age_part = "ageUncapped" if not max_dyad_age or max_dyad_age <= 0 else f"age{max_dyad_age}"
    return f"_min{min_active_years}_{age_part}"


# ----------------------------------------------------------------------
# Event loading + cumulative-sum helpers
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


def build_dense_skeleton(kept_first_years, global_max_year, effective_max_age):
    """effective_max_age is the largest age we will EVER need a skeleton
    row for -- either the user's MAX_DYAD_AGE, or (when uncapped) the
    largest age any dyad could possibly reach given the data (i.e.
    global_max_year minus the earliest first_year in the kept set)."""
    ages = np.arange(0, effective_max_age + 1)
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


RETIREMENT_CACHE = os.path.join(SCRIPT_DIR, "retirement_last_pub_cache.csv")
FETCH_BATCH = 1_000     # researchers per Neo4j query
MIN_BATCH = 25          # batches are split in half on memory errors, down to this size


def _last_pub_years(session, ids):
    result = session.run(
        "MATCH (n) WHERE elementId(n) IN $ids "
        "RETURN elementId(n) AS element_id, n.works AS works",
        ids=ids,
    )
    out = {}
    for rec in result:
        years = []
        for w in parse_works(rec["works"]):
            d = w.get("publication_date") if isinstance(w, dict) else None
            if d:
                m = re.match(r"(\d{4})", d)
                if m:
                    years.append(int(m.group(1)))
        out[rec["element_id"]] = max(years) if years else None
    return [(e, out.get(e)) for e in ids]


def fetch_retirement_info(element_ids, global_max_year):
    """Last publication year per researcher (cached on disk, so later runs and
    re-runs only fetch researchers not seen before), then the retirement rule.
    Neo4j batches are split in half automatically on memory errors."""
    element_ids = list(element_ids)
    cache = {}
    if os.path.exists(RETIREMENT_CACHE):
        c = pd.read_csv(RETIREMENT_CACHE)
        cache = dict(zip(c["element_id"], c["last_pub_year"]))
    todo = [e for e in element_ids if e not in cache]
    print(f"Retirement detection: {len(element_ids):,} researchers "
          f"({len(element_ids) - len(todo):,} from cache, {len(todo):,} to fetch) ...")

    if todo:
        state = {"driver": GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))}

        def fetch(ids):
            for attempt in range(1, 7):
                try:
                    with state["driver"].session(database=NEO4J_DATABASE) as session:
                        return _last_pub_years(session, ids)
                except Exception as e:
                    msg = f"{type(e).__name__}: {str(e)[:160]}"
                    is_db_error = (type(e).__module__.startswith("neo4j")
                                   or isinstance(e, (OSError, ConnectionError))
                                   or "memory" in msg.lower())
                    if not is_db_error:
                        raise          # a bug, not a database problem -- fail immediately
                    if "memory" in msg.lower() and len(ids) > MIN_BATCH:
                        half = len(ids) // 2
                        print(f"  memory error on a batch of {len(ids):,} -- splitting in two")
                        return fetch(ids[:half]) + fetch(ids[half:])
                    wait = min(30 * attempt, 180)
                    print(f"  WARNING: batch of {len(ids):,} failed (attempt {attempt}/6): {msg}")
                    print(f"  retrying in {wait}s (if Neo4j crashed, restart it now) ...")
                    try:
                        state["driver"].close()
                    except Exception:
                        pass
                    time.sleep(wait)
                    state["driver"] = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
            raise RuntimeError("Neo4j did not respond after several attempts. Restart Neo4j and re-run; "
                               "researchers already fetched are cached in " + RETIREMENT_CACHE)

        header = not os.path.exists(RETIREMENT_CACHE)
        for i in range(0, len(todo), FETCH_BATCH):
            rows = fetch(todo[i:i + FETCH_BATCH])
            pd.DataFrame(rows, columns=["element_id", "last_pub_year"]).to_csv(
                RETIREMENT_CACHE, mode="a", header=header, index=False)
            header = False
            cache.update(dict(rows))
            print(f"  fetched {min(i + FETCH_BATCH, len(todo)):,} / {len(todo):,}")
        state["driver"].close()

    rows = []
    for e in element_ids:
        last = cache.get(e)
        if last is None or pd.isna(last):
            rows.append({"element_id": e, "last_pub_year": None, "retired": False, "retirement_year": None})
            continue
        last = int(last)
        retired = (global_max_year - last) >= RETIREMENT_GAP_YEARS
        rows.append({"element_id": e, "last_pub_year": last, "retired": retired,
                     "retirement_year": (last + 1) if retired else None})
    return pd.DataFrame(rows).set_index("element_id")


# ----------------------------------------------------------------------
def main():
    args = parse_args()
    min_active_years = args.min_active_years
    max_dyad_age = args.max_dyad_age if args.max_dyad_age and args.max_dyad_age > 0 else None
    run_suffix = derive_run_suffix(min_active_years, args.max_dyad_age, args.run_suffix)

    # All outputs for this configuration go into their own subfolder,
    # e.g. run_min5_ageUncapped/, so sweeping thresholds doesn't dump a
    # pile of same-looking files into one flat directory.
    run_dir = os.path.join(SCRIPT_DIR, f"run{run_suffix}")
    os.makedirs(run_dir, exist_ok=True)
    out_path = os.path.join(run_dir, f"dyad_r_series{run_suffix}.pkl")

    print(f"Config: MIN_ACTIVE_YEARS={min_active_years}, "
          f"MAX_DYAD_AGE={'UNCAPPED' if max_dyad_age is None else max_dyad_age}, "
          f"RUN_SUFFIX={run_suffix}")

    print("Loading event tables ...")
    node_events_dir = args.node_events_dir or NODE_EVENTS_DIR
    print(f"  W source: {node_events_dir}")
    node_events = load_events(node_events_dir)
    dyad_events = load_events(DYAD_EVENTS_DIR)
    print(f"  node_events: {len(node_events):,} rows | dyad_events: {len(dyad_events):,} rows")

    global_max_year = int(dyad_events["year"].max())
    node_events = node_events[node_events["year"] <= global_max_year]

    print("Building cumulative W_i(t) per researcher ...")
    node_cum = cumulative_by_id(node_events, ["node_idx"])

    print("Building cumulative w_ij(t) per dyad (sparse: only years with new joint work) ...")
    dyad_cum_sparse = cumulative_by_id(dyad_events, ["a_idx", "b_idx"])
    dyad_cum_sparse = dyad_cum_sparse.rename(columns={"cum_contrib": "w_ij_t"})

    print(f"Filtering to dyads with >= {min_active_years} active years ...")
    n_active = dyad_cum_sparse.groupby(["a_idx", "b_idx"])["year"].nunique()
    kept_pairs = n_active[n_active >= min_active_years].index
    print(f"  kept {len(kept_pairs):,} / {len(n_active):,} dyads")

    if len(kept_pairs) == 0:
        print("\nWARNING: no dyads passed the filter.")
        return

    first_years = dyad_cum_sparse.groupby(["a_idx", "b_idx"])["year"].min().loc[kept_pairs]

    # Effective upper bound for the skeleton's age axis
    if max_dyad_age is not None:
        effective_max_age = max_dyad_age
    else:
        effective_max_age = int(global_max_year - first_years.min())
    print(f"  skeleton will span dyad-age 0..{effective_max_age}")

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
        if node_idx in retirement_lookup.index:
            row = retirement_lookup.loc[node_idx]
            if bool(row["retired"]):
                return int(row["retirement_year"]) - 1
        return np.inf

    print(f"Building dense per-year skeleton (0..{effective_max_age} dyad-age, "
          f"capped at data year {global_max_year}) ...")
    skeleton = build_dense_skeleton(first_years, global_max_year, effective_max_age)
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

    print("Truncating each dyad at data-cutoff / retirement "
          + ("(no age cap)" if max_dyad_age is None else f"/ MAX_DYAD_AGE={max_dyad_age}")
          + ", smoothing, dropping too-short series ...")
    series_dict = {}
    meta_dict = {}
    n_kept = 0
    n_dropped_short = 0
    n_trunc_retirement = 0
    n_trunc_cutoff = 0
    n_trunc_agecap = 0
    n_full = 0

    for (a, b), grp in skeleton.groupby(["a_idx", "b_idx"], sort=False):
        grp = grp.sort_values("dyad_age")
        first_year = int(first_years.loc[(a, b)])

        natural_cap_age = global_max_year - first_year   # bound with NO age cap
        data_cap_age = natural_cap_age if max_dyad_age is None else min(max_dyad_age, natural_cap_age)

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

        # Determine, in priority order, why (if at all) this series is
        # shorter than the theoretically-unbounded maximum.
        if retire_cap_age < natural_cap_age and retire_cap_age <= data_cap_age:
            reason = "retirement"
            n_trunc_retirement += 1
        elif max_dyad_age is not None and data_cap_age == max_dyad_age and max_dyad_age < natural_cap_age:
            reason = "capped_at_max_age"
            n_trunc_agecap += 1
        elif final_age_cap < natural_cap_age:
            reason = "data_cutoff"
            n_trunc_cutoff += 1
        else:
            reason = "none"   # only possible when uncapped and the dyad
            n_full += 1        # simply runs right up to the data cutoff

        sub = grp[grp["dyad_age"] <= final_age_cap]
        dense = np.full(length, np.nan)
        dense[sub["dyad_age"].to_numpy()] = sub["r_ij_t"].to_numpy()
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
    print(f"  reached the natural data-cutoff boundary (no age cap in effect): {n_full:,}")
    print(f"  truncated by data cutoff (too young to reach MAX_DYAD_AGE): {n_trunc_cutoff:,}")
    print(f"  truncated by the fixed MAX_DYAD_AGE ceiling: {n_trunc_agecap:,}")
    print(f"  truncated by a partner's retirement: {n_trunc_retirement:,}")
    print(f"  dropped (too short after truncation): {n_dropped_short:,}")

    with open(out_path, "wb") as fh:
        pickle.dump({"series": series_dict, "meta": meta_dict,
                     "config": {"min_active_years": min_active_years,
                                "max_dyad_age": max_dyad_age,
                                "global_max_year": global_max_year}}, fh)
    print(f"Saved variable-length dyad r_ij(t) series + metadata to {out_path}")


if __name__ == "__main__":
    main()