#!/usr/bin/env python3
"""
Population-wide distribution of dyadic collaboration intensity.

For every COAUTHORED edge in the Neo4j graph this script reads the
pre-computed fractional weight w_ij, accumulates the total fractional output
W_i of each researcher, computes the Salton-normalised score r_ij in [0, 1],
and plots the histogram of r_ij across all dyads (x = collaboration intensity,
y = probability density) with Pareto and log-normal fits (R^2 reported),
following the distribution-fitting style of the GIF and Home-Venues studies.

Definitions (see Methods):
    w_ij = sum_k 1/(n_k - 1)        (already stored as Fractional_collaboration_weight)
    W_i  = sum_{j'} w_{ij'}         total fractional output of researcher i
    r_ij = w_ij / sqrt(W_i * W_j)   Salton (cosine) normalisation, in [0, 1]

Run:
    pip install neo4j numpy scipy matplotlib
    python dyadic_intensity_distribution.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from neo4j import GraphDatabase

# ----------------------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------------------
NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

COAUTHOR_REL = "COLLABORATED_WITH"
W_PROPERTY   = "Fractional_collaboration_weight"   # pre-computed w_ij on each edge

CACHE_PATH = "dyadic_r_values.npy"   # cache so Neo4j is queried only once
OUT_FIG    = "dyadic_intensity_distribution.png"
OUT_STATS  = "dyadic_r_stats.txt"    # all numbers that feed the Results paragraph
N_BINS     = 45
SHOW_GAUSSIAN_FIT = True   # overlay the log-normal (Gaussian-in-log) fit

# Each undirected edge is returned once via elementId(a) < elementId(b).
EDGE_WEIGHT_QUERY = f"""
MATCH (a)-[e:{COAUTHOR_REL}]-(b)
WHERE elementId(a) < elementId(b)
  AND e.{W_PROPERTY} IS NOT NULL
  AND e.{W_PROPERTY} > 0
RETURN elementId(a) AS i, elementId(b) AS j, e.{W_PROPERTY} AS w
"""


# ----------------------------------------------------------------------
# 2. DATA RETRIEVAL
# ----------------------------------------------------------------------
def fetch_r_values():
    """Stream every edge once, map node ids to ints, compute r_ij vectorised."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    node_index = {}
    i_list, j_list, w_list = [], [], []

    def idx(eid):
        k = node_index.get(eid)
        if k is None:
            k = len(node_index)
            node_index[eid] = k
        return k

    with driver.session(database=NEO4J_DATABASE) as session:
        print("Querying Neo4j (this is the slow step) ...")
        for rec in session.run(EDGE_WEIGHT_QUERY):
            i_list.append(idx(rec["i"]))
            j_list.append(idx(rec["j"]))
            w_list.append(rec["w"])
    driver.close()

    i_arr = np.asarray(i_list, dtype=np.int64)
    j_arr = np.asarray(j_list, dtype=np.int64)
    w_arr = np.asarray(w_list, dtype=np.float64)
    print(f"Retrieved {len(w_arr):,} dyads over {len(node_index):,} researchers.")

    # W_i = sum of w over all edges incident to i (each edge feeds both endpoints)
    W = np.zeros(len(node_index), dtype=np.float64)
    np.add.at(W, i_arr, w_arr)
    np.add.at(W, j_arr, w_arr)

    denom = np.sqrt(W[i_arr] * W[j_arr])
    r = np.where(denom > 0, w_arr / denom, 0.0)
    return r


def load_or_fetch():
    if os.path.exists(CACHE_PATH):
        cached = np.load(CACHE_PATH)
        if cached.size > 0:
            print(f"Loading {cached.size:,} cached r_ij values from {CACHE_PATH}")
            return cached
        print(f"Cache {CACHE_PATH} is empty; ignoring it and re-querying Neo4j.")
    r = fetch_r_values()
    if r.size == 0:
        raise RuntimeError(
            "Query returned 0 dyads. Check COAUTHOR_REL and the connection "
            "before trusting the output."
        )
    np.save(CACHE_PATH, r)
    print(f"Saved {len(r):,} r_ij values to {CACHE_PATH}")
    return r


# ----------------------------------------------------------------------
# 3. DESCRIPTIVE STATISTICS  (feeds the Results paragraph)
# ----------------------------------------------------------------------
def describe(r):
    """Build the full numeric summary, print it, and save it to OUT_STATS."""
    r_pos = r[r > 0]
    log_r = np.log10(r_pos)
    mu, sigma = stats.norm.fit(log_r)   # log-normal params (in log10 space)

    lines = []
    lines.append("=== r_ij summary across all dyads ===")
    lines.append(f"n dyads (r>0)     : {len(r_pos):,}")
    lines.append(f"n dyads (total)   : {len(r):,}")
    lines.append(f"mean              : {np.mean(r_pos):.4f}")
    lines.append(f"median            : {np.median(r_pos):.4f}")
    lines.append(f"std               : {np.std(r_pos):.4f}")
    lines.append(f"min               : {np.min(r_pos):.6f}")
    for p in (25, 50, 75, 90, 95, 99):
        lines.append(f"{p:>2}th percentile  : {np.percentile(r_pos, p):.4f}")
    lines.append(f"max               : {np.max(r_pos):.4f}")
    lines.append(f"share r = 1.0     : {np.mean(np.isclose(r_pos, 1.0)):.4f}")
    lines.append("")
    lines.append("--- log-normal fit (Gaussian on log10 r) ---")
    lines.append(f"mu (log10)        : {mu:.4f}")
    lines.append(f"sigma (log10)     : {sigma:.4f}")
    lines.append(f"geometric mean    : {10**mu:.4f}")

    report = "\n".join(lines)
    print("\n" + report)
    with open(OUT_STATS, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\nStats written to {OUT_STATS}")


# ----------------------------------------------------------------------
# 4. PLOT + DISTRIBUTION FITS
# ----------------------------------------------------------------------
def r_squared(observed, predicted):
    ss_res = np.sum((observed - predicted) ** 2)
    ss_tot = np.sum((observed - np.mean(observed)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def plot_distribution(r):
    """Histogram of log10(r_ij). Since r_ij is log-normal, its log is normal,
    so the distribution shows up as a clean bell on a log-scaled x-axis."""
    r_pos = r[r > 0]
    log_r = np.log10(r_pos)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts, edges, _ = ax.hist(
        log_r, bins=N_BINS, density=True,
        color="#4C72B0", alpha=0.70, edgecolor="white", linewidth=0.4,
        label="Empirical",
    )
    centers = 0.5 * (edges[:-1] + edges[1:])

    if SHOW_GAUSSIAN_FIT:
        mu, sigma = stats.norm.fit(log_r)   # log-normal in r <=> normal in log10(r)
        xs = np.linspace(edges[0], edges[-1], 400)
        r2 = r_squared(counts, stats.norm.pdf(centers, mu, sigma))
        ax.plot(xs, stats.norm.pdf(xs, mu, sigma), "r-", lw=2,
                label=f"Log-normal fit ($R^2$={r2:.2f})")

    med = np.median(r_pos)
    ax.axvline(np.log10(med), color="0.4", ls=":", lw=1.4)
    ax.text(np.log10(med), ax.get_ylim()[1] * 0.95, f"  median = {med:.3f}",
            color="0.3", fontsize=9, va="top")

    # label the x-axis with the real r_ij values (powers of ten)
    ticks = np.arange(np.floor(edges[0]), np.ceil(edges[-1]) + 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"$10^{{{int(t)}}}$" for t in ticks])

    ax.set_xlabel(r"Dyadic collaboration intensity  $r_{ij}$")
    ax.set_ylabel("Probability density")
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    print(f"\nFigure saved to {OUT_FIG}")


# ----------------------------------------------------------------------
if __name__ == "__main__":
    r = load_or_fetch()
    describe(r)
    plot_distribution(r)