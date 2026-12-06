#!/usr/bin/env python3
"""
Relationship-length-resolved distribution of TERMINAL dyadic intensity.

This is a rewrite of `dyadic_intensity_by_year.py`. The 3D bar histogram
is kept, but its second axis changes: the original plotted r_ij against
CALENDAR YEAR, re-reporting the same dyad once per year it published, so
a long-lived pair contributed many correlated points and every slice
mixed together relationships at completely different stages of their
lives. Here each dyad contributes EXACTLY ONE r_ij, and the second axis
is the dyad's own RELATIONSHIP LENGTH -- so a slice reads as "this is
what collaboration intensity looks like among pairs that lasted L years".

The r_ij definition is unchanged (Salton-normalised fractional weight):

    w_ij(<=Y) = sum_{k in shared works published in or before Y} 1/(n_k - 1)
    W_i(<=Y)  = sum_{k in i's non-solo works published in or before Y} 1/(n_k - 1)
    r_ij(<=Y) = w_ij(<=Y) / sqrt(W_i(<=Y) * W_j(<=Y))     in (0, 1]

What changed is WHERE the cumulative sums are evaluated. Each dyad is
evaluated once, at its END YEAR -- the last calendar year in which the
collaboration could still plausibly have been alive:

    end_year(i, j) = min( DATA_CUTOFF_YEAR,
                          last_pub_year(i) if i retired else +inf,
                          last_pub_year(j) if j retired else +inf )

and its relationship length is measured against that same end year:

    length(i, j) = end_year - first_joint_work_year + 1     (LENGTH_METRIC="span")
                 = number of years with a new joint work    (LENGTH_METRIC="active")

RETIREMENT (same rule as dyad_lifecycle_build_series.py): a researcher is
flagged as retired if they published NOTHING AT ALL -- including solo work
-- for >= RETIREMENT_GAP_YEARS consecutive years through the end of the
observed data. Their retirement year is the year after their last
publication, so the last trusted year of their activity is that last
publication year itself.

Why the retirement cut matters for both axes. Suppose A stops publishing
in 2000 while B keeps publishing until the data cutoff. Their shared w_ij
is frozen from 2000 on (no new joint work is possible), but W_B keeps
growing for another two decades, so r_ij evaluated at the cutoff decays
towards zero -- not because the collaboration weakened, but because one
side left the field and the denominator kept moving. The same dyad would
also be credited with a 25-year "relationship" when it in fact ended.
Cutting at end_year fixes the intensity and the length together.

Notes on the raw fields (see Methods):
    - Node property `works`: JSON-object list (comma-joined, no enclosing
      brackets) with per-work `coauthors_count` = n_k - 1 (i.e. number of
      OTHER authors on that paper, already excluding the researcher).
      Solo works (coauthors_count == 0) contribute nothing to W_i, but
      they DO count as publication activity for retirement detection.
    - Edge property `shared_works_json`: same format, but `authors_count`
      = n_k (the FULL author count of the shared paper).

Run:
    pip install neo4j numpy matplotlib
    python dyadic_intensity_terminal.py
"""

import os
import json
import math
import pickle
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)
from neo4j import GraphDatabase

# ----------------------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------------------
NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

COAUTHOR_REL     = "COLLABORATED_WITH"
NODE_WORKS_PROP  = "works"               # per-node JSON-object list
EDGE_SHARED_PROP = "shared_works_json"   # per-edge JSON-object list

CACHE_PATH  = "dyadic_r_terminal.pkl"     # cache so Neo4j is queried once
OUT_FIG_3D  = "dyadic_intensity_by_length_3d.png"
OUT_FIG_2D  = "dyadic_intensity_terminal.png"
OUT_STATS   = "dyadic_r_terminal_stats.txt"

RETIREMENT_GAP_YEARS = 3      # >= this many silent years through the data end => retired
GLOBAL_MAX_YEAR      = None   # reference year for retirement detection; None = auto-detect
DATA_CUTOFF_YEAR     = None   # last trusted year for non-retired pairs; None = GLOBAL_MAX_YEAR

N_BINS = 40                   # bins for r in [0, 1]

# --- second axis of the 3D figure: relationship length -----------------
# "span"   -> calendar years from the dyad's first joint work to its end
#             year, inclusive (retirement-aware; a one-year pair = 1)
# "active" -> number of distinct years in which the pair published a NEW
#             joint work (ignores silent years inside the relationship)
LENGTH_METRIC        = "span"
LENGTH_MAX           = 25     # lengths above this are pooled into the top slice; None = no cap
MIN_DYADS_PER_LENGTH = 50     # length slices thinner than this are dropped from the 3D plot

# Optional longevity filter. Kept OFF by default -- the whole point of this
# script is that the distribution is NOT conditioned on relationship length.
# Set to an integer only for a robustness check.
MIN_SHARED_ACTIVE_YEARS = None

NODE_QUERY = f"""
MATCH (n)
WHERE n.{NODE_WORKS_PROP} IS NOT NULL
RETURN elementId(n) AS id, n.{NODE_WORKS_PROP} AS works
"""

# Each undirected edge is returned once via elementId(a) < elementId(b).
EDGE_QUERY = f"""
MATCH (a)-[e:{COAUTHOR_REL}]-(b)
WHERE elementId(a) < elementId(b)
  AND e.{EDGE_SHARED_PROP} IS NOT NULL
RETURN elementId(a) AS i, elementId(b) AS j, e.{EDGE_SHARED_PROP} AS shared
"""


# ----------------------------------------------------------------------
# 2. PARSING HELPERS  (unchanged from the by-year version)
# ----------------------------------------------------------------------
def parse_json_items(raw):
    """Normalise the `works` / `shared_works_json` property into a list of
    plain dicts, regardless of how the driver/DB actually stored it:
      - a Neo4j LIST of maps            -> already list[dict], pass through
      - a Neo4j LIST of JSON strings    -> json.loads each element
      - a single comma-joined string    -> wrap in brackets and json.loads
      - None / empty                    -> []
    Malformed individual elements are skipped rather than aborting the run."""
    if raw is None:
        return []

    if isinstance(raw, list):
        items = []
        for el in raw:
            if isinstance(el, dict):
                items.append(el)
            elif isinstance(el, str) and el.strip():
                try:
                    items.append(json.loads(el))
                except json.JSONDecodeError:
                    continue
        return items

    if isinstance(raw, str):
        if not raw.strip():
            return []
        try:
            return json.loads("[" + raw + "]")
        except json.JSONDecodeError:
            return []

    return []


def year_of(work):
    date = work.get("publication_date")
    if not date or len(date) < 4:
        return None
    try:
        return int(date[:4])
    except ValueError:
        return None


def build_node_cumulative(node_year_W):
    """Turn {node_id: {year: contribution}} into {node_id: (years_sorted,
    cumsum_array)} so that W_i(<=Y) for any Y is an O(log k) lookup."""
    node_cum = {}
    for node_id, year_dict in node_year_W.items():
        years_sorted = np.array(sorted(year_dict.keys()), dtype=np.int64)
        contribs = np.array([year_dict[y] for y in years_sorted], dtype=np.float64)
        node_cum[node_id] = (years_sorted, np.cumsum(contribs))
    return node_cum


def W_cumulative_at(node_cum, node_id, year):
    """Cumulative W_i(<=year) via step-function lookup (0 before the
    researcher's first non-solo publication)."""
    entry = node_cum.get(node_id)
    if entry is None:
        return 0.0
    years_sorted, cumsum = entry
    idx = np.searchsorted(years_sorted, year, side="right") - 1
    if idx < 0:
        return 0.0
    return float(cumsum[idx])


# ----------------------------------------------------------------------
# 3. DATA RETRIEVAL
# ----------------------------------------------------------------------
def fetch_node_data():
    """One pass over `works` produces two things per researcher:

      node_year_W[id][year] -- that year's contribution to W_i (non-solo
                               works only: 1/coauthors_count each)
      node_last_pub[id]     -- last year with ANY publication, solo
                               included; this is what retirement is
                               detected from.
    """
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    node_year_W = defaultdict(lambda: defaultdict(float))
    node_last_pub = {}

    with driver.session(database=NEO4J_DATABASE) as session:
        print("Querying node works (this can take a while) ...")
        n_nodes = 0
        for rec in session.run(NODE_QUERY):
            n_nodes += 1
            node_id = rec["id"]
            last_year = None
            for w in parse_json_items(rec["works"]):
                y = year_of(w)
                if y is None:
                    continue
                # activity for retirement detection: every work counts
                if last_year is None or y > last_year:
                    last_year = y
                # contribution to W_i: non-solo works only
                coauth = w.get("coauthors_count", 0)
                if coauth and coauth > 0:
                    node_year_W[node_id][y] += 1.0 / coauth
            if last_year is not None:
                node_last_pub[node_id] = last_year
            if n_nodes % 25_000 == 0:
                print(f"  ... {n_nodes:,} researchers processed")
    driver.close()
    print(f"Processed works for {n_nodes:,} researchers "
          f"({len(node_last_pub):,} with a usable publication year).")
    return node_year_W, node_last_pub


def build_retirement_table(node_last_pub, global_max_year):
    """last trusted year of activity per researcher:
         retired  -> their last publication year
         active   -> +inf (nothing to truncate on)
    Retirement rule: no publication of any kind for >= RETIREMENT_GAP_YEARS
    consecutive years through global_max_year."""
    last_trusted = {}
    n_retired = 0
    for node_id, last_year in node_last_pub.items():
        if global_max_year - last_year >= RETIREMENT_GAP_YEARS:
            last_trusted[node_id] = last_year
            n_retired += 1
        else:
            last_trusted[node_id] = math.inf
    print(f"  {n_retired:,} / {len(node_last_pub):,} researchers flagged as retired "
          f"(silent for >= {RETIREMENT_GAP_YEARS} years through {global_max_year}).")
    return last_trusted, n_retired


def fetch_terminal_r(node_cum, last_trusted, data_cutoff_year):
    """One r_ij per dyad, evaluated at that dyad's end year."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    r_values, end_years, reasons, spans, actives = [], [], [], [], []
    n_edges = 0
    n_no_dates = 0        # edge had no parseable shared work at all
    n_no_work_in_window = 0   # all shared works fall after end_year (data inconsistency)
    n_zero_W = 0          # a partner has no non-solo works up to end_year
    n_short = 0           # dropped by the optional longevity filter

    with driver.session(database=NEO4J_DATABASE) as session:
        print("Querying edges (this is the slow step) ...")
        for rec in session.run(EDGE_QUERY):
            n_edges += 1
            if n_edges % 250_000 == 0:
                print(f"  ... {n_edges:,} edges processed")

            year_w = defaultdict(float)
            for w in parse_json_items(rec["shared"]):
                y = year_of(w)
                n_k = w.get("authors_count", 0)
                if y is not None and n_k and n_k > 1:
                    year_w[y] += 1.0 / (n_k - 1)
            if not year_w:
                n_no_dates += 1
                continue

            i_id, j_id = rec["i"], rec["j"]
            trust_i = last_trusted.get(i_id, math.inf)
            trust_j = last_trusted.get(j_id, math.inf)
            partner_cut = min(trust_i, trust_j)
            end_year = int(min(data_cutoff_year, partner_cut))
            reason = "retirement" if partner_cut < data_cutoff_year else "data_cutoff"

            active_years = [y for y in year_w if y <= end_year]
            if not active_years:
                n_no_work_in_window += 1
                continue
            if MIN_SHARED_ACTIVE_YEARS and len(active_years) < MIN_SHARED_ACTIVE_YEARS:
                n_short += 1
                continue

            w_cum = sum(year_w[y] for y in active_years)
            Wi = W_cumulative_at(node_cum, i_id, end_year)
            Wj = W_cumulative_at(node_cum, j_id, end_year)
            if Wi <= 0 or Wj <= 0:
                n_zero_W += 1
                continue

            r = w_cum / math.sqrt(Wi * Wj)
            r_values.append(min(r, 1.0))   # guard tiny float overshoot
            end_years.append(end_year)
            reasons.append(reason)
            # relationship length -- the second axis of the 3D figure.
            # span: calendar years from first joint work to the dyad's end
            #       year, inclusive (so a pair with one joint year = 1).
            # active: number of distinct years with a NEW joint work.
            spans.append(end_year - min(active_years) + 1)
            actives.append(len(active_years))

    driver.close()
    print(f"Processed {n_edges:,} edges -> {len(r_values):,} dyads with a terminal r.")
    print(f"  skipped: {n_no_dates:,} without dated shared works | "
          f"{n_no_work_in_window:,} with no shared work at or before the end year | "
          f"{n_zero_W:,} with a zero-W partner"
          + (f" | {n_short:,} below the longevity filter" if MIN_SHARED_ACTIVE_YEARS else ""))

    return {
        "r": np.asarray(r_values, dtype=np.float64),
        "end_year": np.asarray(end_years, dtype=np.int64),
        "reason": np.asarray(reasons, dtype=object),
        "span": np.asarray(spans, dtype=np.int64),
        "active_years": np.asarray(actives, dtype=np.int64),
    }


def load_or_fetch():
    required = ("r", "span", "active_years", "reason")
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as fh:
            cached = pickle.load(fh)
        if cached and len(cached.get("r", [])) and all(k in cached for k in required):
            print(f"Loading {len(cached['r']):,} cached terminal r_ij values from {CACHE_PATH}")
            return cached
        print(f"Cache {CACHE_PATH} is empty or was written by an older version "
              f"(missing per-dyad length fields); re-querying Neo4j.")

    node_year_W, node_last_pub = fetch_node_data()
    if not node_last_pub:
        raise RuntimeError(
            "No researcher had a parseable publication year. Check that node "
            "`works` is populated before trusting anything downstream."
        )

    global_max = GLOBAL_MAX_YEAR if GLOBAL_MAX_YEAR is not None else max(node_last_pub.values())
    cutoff = DATA_CUTOFF_YEAR if DATA_CUTOFF_YEAR is not None else global_max
    print(f"Reference year for retirement detection: {global_max} | "
          f"data cutoff for still-active pairs: {cutoff}")

    last_trusted, n_retired = build_retirement_table(node_last_pub, global_max)
    node_cum = build_node_cumulative(node_year_W)
    data = fetch_terminal_r(node_cum, last_trusted, cutoff)

    if data["r"].size == 0:
        raise RuntimeError(
            "No dyad produced a terminal r value. Check that node `works` and "
            "edge `shared_works_json` are populated."
        )

    data["config"] = {
        "global_max_year": global_max,
        "data_cutoff_year": cutoff,
        "retirement_gap_years": RETIREMENT_GAP_YEARS,
        "n_retired_researchers": n_retired,
        "n_researchers": len(node_last_pub),
        "min_shared_active_years": MIN_SHARED_ACTIVE_YEARS,
    }
    with open(CACHE_PATH, "wb") as fh:
        pickle.dump(data, fh)
    print(f"Saved {data['r'].size:,} terminal r_ij values to {CACHE_PATH}")
    return data


# ----------------------------------------------------------------------
# 4. DESCRIPTIVE STATISTICS  (feeds the Results paragraph)
# ----------------------------------------------------------------------
def summarise(label, vals, n_total):
    return (f"{label:<22} n={vals.size:8,d} ({100.0 * vals.size / n_total:5.1f}%)  "
            f"mean={np.mean(vals):.4f}  median={np.median(vals):.4f}  "
            f"std={np.std(vals):.4f}  p90={np.percentile(vals, 90):.4f}  "
            f"max={np.max(vals):.4f}")


def describe(data):
    r = data["r"]
    reason = data["reason"]
    cfg = data.get("config", {})

    lines = ["=== Terminal r_ij distribution (one value per dyad) ==="]
    if cfg:
        n_res = max(cfg["n_researchers"], 1)
        pct_retired = 100.0 * cfg["n_retired_researchers"] / n_res
        lines.append(
            f"retirement rule: >= {cfg['retirement_gap_years']} silent years through "
            f"{cfg['global_max_year']}; {cfg['n_retired_researchers']:,} / "
            f"{cfg['n_researchers']:,} researchers retired ({pct_retired:.1f}%)"
        )
        lines.append(f"data cutoff for still-active pairs: {cfg['data_cutoff_year']}")
        if cfg.get("min_shared_active_years"):
            lines.append(f"longevity filter applied: >= {cfg['min_shared_active_years']} active years")
    lines.append("")
    lines.append(summarise("ALL DYADS", r, r.size))
    for key in ("retirement", "data_cutoff"):
        mask = reason == key
        if mask.any():
            lines.append(summarise(f"ended by {key}", r[mask], r.size))

    lines.append("")
    lines.append(f"=== per relationship length ({LENGTH_METRIC}) ===")
    lengths, _ = length_axis(data)
    for L in np.unique(lengths):
        vals = r[lengths == L]
        if vals.size == 0:
            continue
        tag = f"{int(L)}+" if (LENGTH_MAX is not None and L == LENGTH_MAX) else f"{int(L)}"
        lines.append(summarise(f"length = {tag} yr", vals, r.size))

    report = "\n".join(lines)
    print("\n" + report)
    with open(OUT_STATS, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\nStats written to {OUT_STATS}")


# ----------------------------------------------------------------------
# 5. PLOTS
# ----------------------------------------------------------------------
def length_axis(data):
    """Relationship length per dyad, pooled at LENGTH_MAX so the long thin
    tail doesn't produce dozens of near-empty slices. Returns the length
    array and the label to put on the axis."""
    key = "span" if LENGTH_METRIC == "span" else "active_years"
    lengths = data[key].astype(np.int64).copy()
    if LENGTH_MAX is not None:
        lengths = np.minimum(lengths, LENGTH_MAX)
    label = ("Relationship length (years, first joint work to end of dyad)"
             if key == "span" else
             "Relationship length (years with a new joint work)")
    return lengths, label


def plot_distribution_3d(data):
    """3D bar histogram: x = terminal r_ij, y = relationship length,
    z = probability density. Each length slice is normalised on its own,
    so slices are comparable in shape even though short relationships are
    far more numerous than long ones."""
    r = data["r"]
    lengths, y_label = length_axis(data)

    uniq = np.unique(lengths)
    keep = [L for L in uniq if np.sum(lengths == L) >= MIN_DYADS_PER_LENGTH]
    if not keep:
        raise RuntimeError(
            f"No relationship length has >= {MIN_DYADS_PER_LENGTH} dyads. "
            f"Lower MIN_DYADS_PER_LENGTH."
        )

    bin_edges = np.linspace(0.0, 1.0, N_BINS + 1)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bar_dx = (bin_edges[1] - bin_edges[0]) * 0.85
    bar_dy = 0.6

    fig = plt.figure(figsize=(11, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("viridis")
    colors = cmap(np.linspace(0, 1, len(keep)))

    for color, L in zip(colors, keep):
        vals = r[lengths == L]
        counts, _ = np.histogram(vals, bins=bin_edges, density=True)
        ax.bar(
            centers, counts,
            zs=int(L), zdir="y",
            width=bar_dx, color=color, edgecolor="white", linewidth=0.15,
            alpha=0.9,
        )

    ax.set_xlabel(r"Terminal collaboration intensity  $r_{ij}$", labelpad=12)
    ax.set_ylabel(y_label, labelpad=12)
    ax.set_zlabel("Probability density", labelpad=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(keep[0] - 1, keep[-1] + 1)
    ax.view_init(elev=22, azim=-60)

    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(vmin=keep[0], vmax=keep[-1]))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.08, label="Relationship length (years)")
    if LENGTH_MAX is not None and keep[-1] == LENGTH_MAX:
        cbar.ax.set_title(f"{LENGTH_MAX}+ pooled", fontsize=8, pad=6)

    fig.tight_layout()
    fig.savefig(OUT_FIG_3D, dpi=300)
    print(f"\n3D figure saved to {OUT_FIG_3D}")


def plot_distribution_2d(data):
    """Marginal (length-collapsed) view, kept as a companion figure: the
    whole-population distribution plus the split by how the dyad's
    observation window closed."""
    r = data["r"]
    reason = data["reason"]
    bin_edges = np.linspace(0.0, 1.0, N_BINS + 1)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    ax.hist(r, bins=bin_edges, density=True, color="#3b6ea5",
            edgecolor="white", linewidth=0.4)
    ax.axvline(np.median(r), color="#c1443c", lw=1.5, ls="--",
               label=f"median = {np.median(r):.3f}")
    ax.set_xlabel(r"Terminal collaboration intensity  $r_{ij}$")
    ax.set_ylabel("Probability density")
    ax.set_xlim(0, 1)
    ax.set_title(f"All dyads, pooled over length (n = {r.size:,})")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    palette = {"retirement": "#c1443c", "data_cutoff": "#3b6ea5"}
    labels = {"retirement": "ended by partner retirement",
              "data_cutoff": "still active at data cutoff"}
    for key, color in palette.items():
        mask = reason == key
        if not mask.any():
            continue
        counts, _ = np.histogram(r[mask], bins=bin_edges, density=True)
        ax.plot(centers, counts, color=color, lw=2,
                label=f"{labels[key]} (n = {int(mask.sum()):,})")
        ax.fill_between(centers, 0, counts, color=color, alpha=0.15)
    ax.set_xlabel(r"Terminal collaboration intensity  $r_{ij}$")
    ax.set_ylabel("Probability density")
    ax.set_xlim(0, 1)
    ax.set_title("By reason the dyad's observation window closed")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_FIG_2D, dpi=300)
    print(f"2D companion figure saved to {OUT_FIG_2D}")


# ----------------------------------------------------------------------
if __name__ == "__main__":
    data = load_or_fetch()
    describe(data)
    plot_distribution_3d(data)
    plot_distribution_2d(data)