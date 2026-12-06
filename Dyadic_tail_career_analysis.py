#!/usr/bin/env python3
"""
Career-length distributions vs. dyadic collaboration intensity.

Computes the Salton intensity r_ij for every dyad, then compares the career-length
distribution of three groups of researchers:
  - all researchers in the network (baseline),
  - the top 5% of dyads by r_ij,
  - the bottom 5% of dyads by r_ij.

Career length = latest minus earliest publication year (from each researcher's
`works` field), discarding malformed dates and implausible spans.

The script fetches career length for ALL researchers once (cached), then derives
the three groups, prints a numeric summary, and saves an overlaid histogram.

Run:
    pip install neo4j numpy matplotlib
    python dyadic_tail_career_analysis.py
"""

import os
import re
import pickle
import numpy as np
import matplotlib.pyplot as plt
from neo4j import GraphDatabase

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

COAUTHOR_REL = "COLLABORATED_WITH"
W_PROPERTY   = "Fractional_collaboration_weight"

TAIL_PCT      = 5
BATCH_SIZE    = 5000
CAREER_CACHE  = "career_lengths.pkl"   # id -> career length, so works is fetched once
OUT_FIG       = "dyadic_tail_career_distribution.png"
OUT_STATS     = "dyadic_tail_career_stats.txt"

YEAR_RE  = re.compile(r'"publication_date":\s*"(\d{4})')
YEAR_MIN = 1900    # discard malformed dates outside a plausible range
YEAR_MAX = 2026
MAX_CAREER = 70    # spans above this almost always signal a malformed date

EDGE_QUERY = f"""
MATCH (a)-[e:{COAUTHOR_REL}]-(b)
WHERE a.id < b.id
  AND e.{W_PROPERTY} IS NOT NULL
  AND e.{W_PROPERTY} > 0
RETURN a.id AS i, b.id AS j, e.{W_PROPERTY} AS w
"""

WORKS_QUERY = "MATCH (a) WHERE a.id IN $ids RETURN a.id AS id, a.works AS works"


# ----------------------------------------------------------------------
def _years_from_works(works):
    """works may be a JSON string or a list of strings; keep only plausible years."""
    if works is None:
        return []
    text = " ".join(str(w) for w in works) if isinstance(works, (list, tuple)) else str(works)
    years = [int(y) for y in YEAR_RE.findall(text)]
    return [y for y in years if YEAR_MIN <= y <= YEAR_MAX]


def fetch_dyads(session):
    """Return i_arr, j_arr (int-encoded ids), w_arr, and the id list (int->id)."""
    node_index, ids = {}, []

    def idx(key):
        k = node_index.get(key)
        if k is None:
            k = len(node_index)
            node_index[key] = k
            ids.append(key)
        return k

    i_list, j_list, w_list = [], [], []
    print("Querying dyads from Neo4j ...")
    for rec in session.run(EDGE_QUERY):
        i_list.append(idx(rec["i"]))
        j_list.append(idx(rec["j"]))
        w_list.append(rec["w"])

    i_arr = np.asarray(i_list, dtype=np.int64)
    j_arr = np.asarray(j_list, dtype=np.int64)
    w_arr = np.asarray(w_list, dtype=np.float64)
    print(f"Retrieved {len(w_arr):,} dyads over {len(ids):,} researchers.")
    return i_arr, j_arr, w_arr, ids


def compute_r(i_arr, j_arr, w_arr, n_nodes):
    W = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(W, i_arr, w_arr)
    np.add.at(W, j_arr, w_arr)
    denom = np.sqrt(W[i_arr] * W[j_arr])
    return np.where(denom > 0, w_arr / denom, 0.0)


def unique_researchers(i_arr, j_arr, mask):
    return np.unique(np.concatenate([i_arr[mask], j_arr[mask]]))


def compute_all_careers(session, ids):
    """Career length for every researcher, aligned with `ids` (np.nan if no valid data)."""
    id_to_idx = {key: k for k, key in enumerate(ids)}
    careers = np.full(len(ids), np.nan, dtype=np.float64)
    total, done = len(ids), 0
    for start in range(0, total, BATCH_SIZE):
        batch = ids[start:start + BATCH_SIZE]
        for rec in session.run(WORKS_QUERY, ids=batch):
            yrs = _years_from_works(rec["works"])
            if yrs:
                length = max(yrs) - min(yrs)
                if length <= MAX_CAREER:
                    careers[id_to_idx[rec["id"]]] = length
        done += len(batch)
        if (start // BATCH_SIZE) % 20 == 0:
            print(f"  ... {done:,}/{total:,} researchers processed")
    return careers


def load_or_compute_careers(session, ids):
    if os.path.exists(CAREER_CACHE):
        with open(CAREER_CACHE, "rb") as fh:
            cache = pickle.load(fh)
        careers = np.array([cache.get(k, np.nan) for k in ids], dtype=np.float64)
        if np.isfinite(careers).any():
            print(f"Loaded career lengths from {CAREER_CACHE}")
            return careers
        print(f"{CAREER_CACHE} did not match current ids; recomputing.")
    print("Fetching works / career lengths for ALL researchers (slow, one-time) ...")
    careers = compute_all_careers(session, ids)
    cache = {k: careers[i] for i, k in enumerate(ids) if np.isfinite(careers[i])}
    with open(CAREER_CACHE, "wb") as fh:
        pickle.dump(cache, fh)
    print(f"Saved career lengths to {CAREER_CACHE}")
    return careers


def summarise(name, n_group, careers):
    valid = careers[np.isfinite(careers)]
    lines = [f"=== {name} ==="]
    lines.append(f"n researchers (total)      : {n_group:,}")
    lines.append(f"n with valid career data   : {valid.size:,}")
    if valid.size:
        lines.append(f"career length mean   : {valid.mean():.2f}")
        lines.append(f"career length median : {np.median(valid):.2f}")
        lines.append(f"career length std    : {valid.std():.2f}")
        for p in (25, 50, 75, 90):
            lines.append(f"{p:>2}th percentile     : {np.percentile(valid, p):.2f}")
        lines.append(f"career length max    : {valid.max():.2f}")
    report = "\n".join(lines)
    print("\n" + report)
    return report


def plot_careers(all_c, top_c, bot_c):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    hi = int(max(all_c.max() if all_c.size else 0,
                 top_c.max() if top_c.size else 0,
                 bot_c.max() if bot_c.size else 0))
    bins = np.arange(0, hi + 2)
    # all-population baseline as a gray outline so it does not hide the tails
    ax.hist(all_c, bins=bins, density=True, histtype="step",
            color="0.35", lw=2, label="All researchers")
    ax.hist(bot_c, bins=bins, density=True, alpha=0.55, color="#DD8452",
            edgecolor="white", linewidth=0.3, label=f"Bottom {TAIL_PCT}%")
    ax.hist(top_c, bins=bins, density=True, alpha=0.55, color="#4C72B0",
            edgecolor="white", linewidth=0.3, label=f"Top {TAIL_PCT}%")
    ax.set_xlabel("Researcher career length (years)")
    ax.set_ylabel("Probability density")
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    print(f"\nFigure saved to {OUT_FIG}")


# ----------------------------------------------------------------------
if __name__ == "__main__":
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session(database=NEO4J_DATABASE) as session:
        i_arr, j_arr, w_arr, ids = fetch_dyads(session)
        r = compute_r(i_arr, j_arr, w_arr, len(ids))

        lo_thr = np.percentile(r, TAIL_PCT)
        hi_thr = np.percentile(r, 100 - TAIL_PCT)
        top_mask = r >= hi_thr
        bot_mask = r <= lo_thr
        print(f"\nThresholds: bottom {TAIL_PCT}% = r<={lo_thr:.6f}, "
              f"top {TAIL_PCT}% = r>={hi_thr:.6f}")

        top_ids = unique_researchers(i_arr, j_arr, top_mask)
        bot_ids = unique_researchers(i_arr, j_arr, bot_mask)
        print(f"Unique researchers: all={len(ids):,}, "
              f"top={top_ids.size:,}, bottom={bot_ids.size:,}")

        careers = load_or_compute_careers(session, ids)
    driver.close()

    all_careers = careers
    top_careers = careers[top_ids]
    bot_careers = careers[bot_ids]

    rep_all = summarise("All researchers", len(ids), all_careers)
    rep_top = summarise(f"Top {TAIL_PCT}% (by r_ij)", top_ids.size, top_careers)
    rep_bot = summarise(f"Bottom {TAIL_PCT}% (by r_ij)", bot_ids.size, bot_careers)
    with open(OUT_STATS, "w", encoding="utf-8") as fh:
        fh.write("\n\n".join([rep_all, rep_top, rep_bot]) + "\n")
    print(f"\nStats written to {OUT_STATS}")

    plot_careers(all_careers[np.isfinite(all_careers)],
                 top_careers[np.isfinite(top_careers)],
                 bot_careers[np.isfinite(bot_careers)])