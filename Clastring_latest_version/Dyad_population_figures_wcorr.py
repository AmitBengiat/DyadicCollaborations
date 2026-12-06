#!/usr/bin/env python3
"""
Population-level figures with the CORRECTED W -- WITHOUT the advisor-advisee pairs.

Same script as Dyad_population_figures_Wcorr.py (figures A and B, identical
definitions, statistics and plots), with one change: the dyads identified as
advisor-advisee pairs by TPFG (column adv_theta of candidates_tpfg.csv from the
Advisor_TPFG.py run with likelihood = kulc+ir) are removed before any dyad-level
statistic is computed.

NEW: figure B now also draws the heatmap of the terminal intensity by
relationship length (Appendix C of the paper): one row per length (lengths of
LENGTH_MAX years or more pooled), each row a density over log10 r normalized
separately, with the median of each row as a white line; no title.

FAST MODE (recommended now): --only H draws only the heatmap from the cached
terminal intensities (dyadic_r_terminal_Wcorr.pkl in the output folder, written
by the earlier run of figure B). Nothing else is recomputed and Neo4j is not
needed. In PyCharm: set RUN_ONLY = "H" below and press Run.

What the removal touches, and what it does not:
  - removed: the dyads themselves (their w_ij, their r_ij, their terminal r_ij)
  - NOT removed: each researcher's corrected output W_i (node_events_final), which
    counts all his/her co-authored works, including those with the removed partner
  - NOT removed: the in-graph W of the comparison in figure A, which is still summed
    over ALL edges of the network, as in the original definition

Additional statistics written to the reports (for the text of the paper):
  - share of dyads with r above 0.075 and 0.1
  - share of dyads with a single joint work and with >= 5 active years
  - number of advisor-advisee pairs found among the dyads, and dyads kept

Retirement (figure B) uses build_series' cache retirement_last_pub_cache.csv; since the
kept dyads are a subset of all dyads, every researcher should already be in it, and
Neo4j should not be needed.

Place this script next to Dyad_population_figures_Wcorr.py (Clastring_latest_version)
and press Run. Output folder: population_figures_Wcorr_noadvisor/
"""

import os
import re
import json
import time
import pickle
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)
from scipy import stats

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Which part to run when no --only is given on the command line:
#   None = everything (A and B, including the heatmap); "H" = heatmap only, from the cache
RUN_ONLY = "H"

# ---- advisor-advisee exclusion ------------------------------------------------
EXCLUDE_ADVISORS    = True          # False = the original analysis on all dyads
EXCLUDE_COLUMN      = "adv_theta"   # TPFG P@(2, theta), the paper's main rule
EXPECTED_LIKELIHOOD = "kulc+ir"     # only a candidates file of this run is accepted
TPFG_CANDIDATES     = r""           # candidates_tpfg.csv; empty = search (kulc+ir run only)
KEY = 10 ** 8                       # pair key = min_idx * KEY + max_idx (node_idx < 1e8)

SUFFIX  = "_noadvisor" if EXCLUDE_ADVISORS else ""
OUT_DIR = os.path.join(SCRIPT_DIR, "population_figures_Wcorr" + SUFFIX)

EVENTS_DIR        = r""   # folder with node_index.csv and dyad_events/; empty = search
NODE_EVENTS_FINAL = r""   # corrected W; empty = search
RETIREMENT_CACHE  = r""   # build_series' retirement_last_pub_cache.csv; empty = search
LAST_PUB_SOURCE   = "neo4j"   # "neo4j" (exact build_series rule) or "events" (no Neo4j)

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

PAIR = ["a_idx", "b_idx"]

# --- figure A (as dyadic_intensity_distribution.py) ---
N_BINS_A = 45
SHOW_GAUSSIAN_FIT = True
SHARE_THRESHOLDS = (0.075, 0.1)

# --- figure B (as dyadic_intensity_terminal.py) ---
RETIREMENT_GAP_YEARS = 3
N_BINS = 40
LENGTH_METRIC = "span"
LENGTH_MAX = 25
MIN_DYADS_PER_LENGTH = 50

# --- heatmap (Appendix C) ---
HEAT_LOG_MIN = -6.0      # x axis from 10^-6 ...
HEAT_LOG_MAX = 0.0       # ... to 10^0
HEAT_BINS = 40

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_events",
             "node_events_corrected", "node_summary_corrected"}

OUT = {
    "A_fig": "dyadic_intensity_distribution_Wcorr.png",
    "A_cmp": "dyadic_intensity_distribution_Wcorr_vs_graphW.png",
    "A_stats": "dyadic_r_stats_Wcorr.txt",
    "B_3d": "dyadic_intensity_by_length_3d_Wcorr.png",
    "B_2d": "dyadic_intensity_terminal_Wcorr.png",
    "B_heat": f"dyadic_intensity_by_length_heatmap_Wcorr{SUFFIX}.png",
    "B_heat_stats": "dyadic_r_terminal_heatmap_report.txt",
    "B_stats": "dyadic_r_terminal_stats_Wcorr.txt",
    "B_cache": "dyadic_r_terminal_Wcorr.pkl",
}

EXCL_NOTE = ["advisor-advisee pairs: not removed (EXCLUDE_ADVISORS = False)"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=["A", "B", "H"], default=RUN_ONLY,
                   help="A or B: build only one of the figures; H: heatmap only, from the cache.")
    return p.parse_args()


def out(key):
    return os.path.join(OUT_DIR, OUT[key])


# ----------------------------------------------------------------------
# Locating inputs
# ----------------------------------------------------------------------
def _walk(accept_dir=None, want_file=None):
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        if want_file and want_file in filenames:
            hits.append(os.path.join(dirpath, want_file))
        if accept_dir and accept_dir(dirpath):
            hits.append(dirpath)
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if _descend(d, accept_dir is not None)]
    return hits


def _descend(d, looking_for_dir):
    if d in ("dyad_events", "node_events_final"):
        return looking_for_dir          # heavy parquet folders: enter only when searching for them
    return d not in SKIP_DIRS and not d.startswith("run_")


def pick(hits, what):
    if len(hits) == 1:
        print(f"  found {what}: {hits[0]}")
        return hits[0]
    if not hits:
        return None
    local = [h for h in hits if os.path.dirname(h) == SCRIPT_DIR or h.startswith(SCRIPT_DIR + os.sep)]
    if len(local) == 1:
        print(f"  found {what} (next to this script): {local[0]}")
        return local[0]
    raise FileNotFoundError(f"Several candidates for {what} -- set it at the top:\n  " + "\n  ".join(hits))


def locate_inputs():
    if EVENTS_DIR:
        events_dir = EVENTS_DIR
    elif os.path.exists(os.path.join(SCRIPT_DIR, "dyad_events", "node_index.csv")):
        events_dir = os.path.join(SCRIPT_DIR, "dyad_events")
    else:
        events_dir = pick(_walk(accept_dir=lambda p: os.path.basename(p) == "dyad_events"
                                and os.path.exists(os.path.join(p, "node_index.csv"))), "dyad_events")
    if not events_dir:
        raise FileNotFoundError("dyad_events (with node_index.csv) not found; set EVENTS_DIR at the top.")
    if NODE_EVENTS_FINAL:
        ne_dir = NODE_EVENTS_FINAL
    elif os.path.isdir(os.path.join(SCRIPT_DIR, "node_events_final")):
        ne_dir = os.path.join(SCRIPT_DIR, "node_events_final")
    else:
        ne_dir = pick(_walk(accept_dir=lambda p: os.path.basename(p) == "node_events_final"),
                      "node_events_final")
    if not ne_dir:
        raise FileNotFoundError("node_events_final not found; set NODE_EVENTS_FINAL at the top.")
    return events_dir, ne_dir


def _likelihood_ok(cand_path):
    summ = os.path.join(os.path.dirname(cand_path), "tpfg_summary.txt")
    if not os.path.exists(summ):
        return False
    with open(summ, encoding="utf-8", errors="ignore") as fh:
        return f"likelihood = {EXPECTED_LIKELIHOOD}," in fh.read()


def locate_candidates():
    if TPFG_CANDIDATES:
        print(f"  TPFG candidates (set at the top): {TPFG_CANDIDATES}")
        return TPFG_CANDIDATES
    hits = _walk(want_file="candidates_tpfg.csv")
    ok = [h for h in hits if _likelihood_ok(h)]
    for h in hits:
        if h not in ok:
            print(f"  (skipped, not a likelihood = {EXPECTED_LIKELIHOOD} run: {h})")
    if not ok:
        raise FileNotFoundError(f"No candidates_tpfg.csv of a likelihood = {EXPECTED_LIKELIHOOD} run "
                                "found; set TPFG_CANDIDATES at the top.")
    ok = sorted(ok, key=os.path.getmtime, reverse=True)
    print(f"  found TPFG candidates: {ok[0]}")
    for h in ok[1:]:
        print(f"      (also found, not used: {h})")
    return ok[0]


# ----------------------------------------------------------------------
# Event tables
# ----------------------------------------------------------------------
def load_events(events_dir, ne_dir):
    print("Loading dyad_events ...")
    ev = pd.read_parquet(os.path.join(events_dir, "dyad_events"),
                         columns=["a_idx", "b_idx", "year", "contrib"])
    for c in ["a_idx", "b_idx", "year"]:
        ev[c] = ev[c].astype("int64")
    cutoff = int(ev["year"].max())
    print("Loading node_events_final (corrected W) ...")
    ne = pd.read_parquet(ne_dir, columns=["node_idx", "year", "contrib"])
    ne["node_idx"] = ne["node_idx"].astype("int64")
    ne["year"] = ne["year"].astype("int64")
    ne = ne[ne["year"] <= cutoff]
    return ev, ne, cutoff


def pair_keys(a, b):
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    return np.minimum(a, b) * KEY + np.maximum(a, b)


def drop_advisor_pairs(ev, cand_path):
    """Remove every event of the dyads identified as advisor-advisee pairs."""
    global EXCL_NOTE
    c = pd.read_csv(cand_path, usecols=["advisee", "advisor", EXCLUDE_COLUMN])
    flag = c[EXCLUDE_COLUMN].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    adv = pd.to_numeric(c["advisee"], errors="coerce").to_numpy()[flag]
    sup = pd.to_numeric(c["advisor"], errors="coerce").to_numpy()[flag]
    ok = np.isfinite(adv) & np.isfinite(sup)
    excl = np.unique(pair_keys(adv[ok], sup[ok]))

    k = pair_keys(ev["a_idx"].to_numpy(), ev["b_idx"].to_numpy())
    hit = np.isin(k, excl)
    n_pairs_all = np.unique(k).size
    n_pairs_removed = np.unique(k[hit]).size
    EXCL_NOTE = [
        f"advisor-advisee pairs ({EXCLUDE_COLUMN}, likelihood = {EXPECTED_LIKELIHOOD}): {cand_path}",
        f"  pairs identified in the candidates file: {int(flag.sum()):,} "
        f"(unreadable ids: {int((~ok).sum()):,})",
        f"  dyads in dyad_events: {n_pairs_all:,}; identified pairs found among them: {n_pairs_removed:,}; "
        f"dyads kept: {n_pairs_all - n_pairs_removed:,}",
        f"  event rows removed: {int(hit.sum()):,} of {len(ev):,}",
        "  W_i (corrected) is NOT changed; the in-graph W of the comparison uses ALL edges",
    ]
    print("\n".join(EXCL_NOTE))
    return ev[~hit]


# ----------------------------------------------------------------------
# A. All-time r distribution (plotting and statistics as in the original)
# ----------------------------------------------------------------------
def r_squared(observed, predicted):
    ss_res = np.sum((observed - predicted) ** 2)
    ss_tot = np.sum((observed - np.mean(observed)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def describe_A(r, title):
    r_pos = r[r > 0]
    log_r = np.log10(r_pos)
    mu, sigma = stats.norm.fit(log_r)
    counts, edges = np.histogram(log_r, bins=N_BINS_A, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    r2 = r_squared(counts, stats.norm.pdf(centers, mu, sigma))
    lines = [f"=== {title} ===",
             f"n dyads (r>0)     : {len(r_pos):,}",
             f"n dyads (total)   : {len(r):,}",
             f"mean              : {np.mean(r_pos):.4f}",
             f"median            : {np.median(r_pos):.4f}",
             f"std               : {np.std(r_pos):.4f}",
             f"min               : {np.min(r_pos):.6f}"]
    for p in (25, 50, 75, 90, 95, 99):
        lines.append(f"{p:>2}th percentile  : {np.percentile(r_pos, p):.4f}")
    for thr in SHARE_THRESHOLDS:
        lines.append(f"share r > {thr:<6}  : {100 * np.mean(r_pos > thr):.2f}%")
    lines += [f"max               : {np.max(r_pos):.4f}",
              f"share r = 1.0     : {np.mean(np.isclose(r_pos, 1.0)):.4f}",
              "--- log-normal fit (Gaussian on log10 r) ---",
              f"mu (log10)        : {mu:.4f}",
              f"sigma (log10)     : {sigma:.4f}",
              f"geometric mean    : {10 ** mu:.4f}",
              f"R^2 of the fit    : {r2:.3f}   ({N_BINS_A} bins)"]
    return lines


def plot_A(r, path):
    r_pos = r[r > 0]
    log_r = np.log10(r_pos)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts, edges, _ = ax.hist(log_r, bins=N_BINS_A, density=True, color="#4C72B0", alpha=0.70,
                               edgecolor="white", linewidth=0.4, label="Empirical")
    centers = 0.5 * (edges[:-1] + edges[1:])
    if SHOW_GAUSSIAN_FIT:
        mu, sigma = stats.norm.fit(log_r)
        xs = np.linspace(edges[0], edges[-1], 400)
        r2 = r_squared(counts, stats.norm.pdf(centers, mu, sigma))
        ax.plot(xs, stats.norm.pdf(xs, mu, sigma), "r-", lw=2, label=f"Log-normal fit ($R^2$={r2:.3f})")
    med = np.median(r_pos)
    ax.axvline(np.log10(med), color="0.4", ls=":", lw=1.4)
    ax.text(np.log10(med), ax.get_ylim()[1] * 0.95, f"  median = {med:.4f}", color="0.3", fontsize=9, va="top")
    ticks = np.arange(np.floor(edges[0]), np.ceil(edges[-1]) + 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"$10^{{{int(t)}}}$" for t in ticks])
    ax.set_xlabel(r"Dyadic collaboration intensity  $r_{ij}$")
    ax.set_ylabel("Probability density")
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Figure saved to {path}")


def plot_A_compare(r_corr, r_graph, path):
    a, b = np.log10(r_corr[r_corr > 0]), np.log10(r_graph[r_graph > 0])
    edges = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), N_BINS_A + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(b, bins=edges, density=True, histtype="step", lw=1.6, color="0.45",
            label=f"in-graph W (original), median = {np.median(r_graph[r_graph > 0]):.4f}")
    ax.hist(a, bins=edges, density=True, histtype="step", lw=1.8, color="#4C72B0",
            label=f"corrected W, median = {np.median(r_corr[r_corr > 0]):.4f}")
    ticks = np.arange(np.floor(edges[0]), np.ceil(edges[-1]) + 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"$10^{{{int(t)}}}$" for t in ticks])
    ax.set_xlabel(r"Dyadic collaboration intensity  $r_{ij}$")
    ax.set_ylabel("Probability density")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Comparison figure saved to {path}")


def figure_A(ev_all, ev, ne):
    """ev_all: all dyads (used only for the in-graph W); ev: the dyads analysed."""
    print("\n--- Figure A: all-time r over all (kept) dyads ---")
    dy_all = ev_all.groupby(PAIR, as_index=False)["contrib"].sum().rename(columns={"contrib": "w"})
    dy_all = dy_all[dy_all["w"] > 0]
    W_graph = (pd.concat([dy_all[["a_idx", "w"]].rename(columns={"a_idx": "node_idx"}),
                          dy_all[["b_idx", "w"]].rename(columns={"b_idx": "node_idx"})])
                 .groupby("node_idx")["w"].sum())
    del dy_all
    dy = ev.groupby(PAIR, as_index=False)["contrib"].sum().rename(columns={"contrib": "w"})
    dy = dy[dy["w"] > 0]
    W_corr = ne.groupby("node_idx")["contrib"].sum()

    # composition of the analysed dyads (one event row per joint work)
    n_works = ev.groupby(PAIR).size()
    n_years = ev.groupby(PAIR)["year"].nunique()
    comp = [f"dyads analysed: {len(n_works):,}",
            f"  with a single joint work      : {100 * np.mean(n_works.to_numpy() == 1):.1f}%",
            f"  with >= 5 distinct active years: {100 * np.mean(n_years.to_numpy() >= 5):.1f}%"]

    res = {}
    notes = []
    for label, W in [("corrected", W_corr), ("graph", W_graph)]:
        Wa = dy["a_idx"].map(W).to_numpy(float)
        Wb = dy["b_idx"].map(W).to_numpy(float)
        ok = np.isfinite(Wa) & np.isfinite(Wb) & (Wa > 0) & (Wb > 0)
        r = dy["w"].to_numpy(float)[ok] / np.sqrt(Wa[ok] * Wb[ok])
        notes.append(f"{label} W: {len(dy):,} dyads; dropped (missing or zero W): {(~ok).sum():,}; "
                     f"r > 1 before clipping: {(r > 1 + 1e-9).mean() * 100:.2f}%")
        res[label] = np.minimum(r, 1.0)
    med_ratio = np.median(res["graph"][res["graph"] > 0]) / np.median(res["corrected"][res["corrected"] > 0])
    lines = ["All-time Salton intensity r_ij = w_ij / sqrt(W_i W_j), one value per dyad.",
             *EXCL_NOTE, "", *comp, "", *notes,
             f"median r, in-graph W / corrected W: {med_ratio:.2f}", ""]
    lines += describe_A(res["corrected"], "r_ij with the CORRECTED W (node_events_final)")
    lines += [""] + describe_A(res["graph"], "r_ij with the ORIGINAL in-graph W (for comparison)")
    rep = "\n".join(lines)
    print("\n" + rep)
    with open(out("A_stats"), "w", encoding="utf-8") as fh:
        fh.write(rep + "\n")
    plot_A(res["corrected"], out("A_fig"))
    plot_A_compare(res["corrected"], res["graph"], out("A_cmp"))


# ----------------------------------------------------------------------
# B. Last publication years (retirement rule of build_series)
# ----------------------------------------------------------------------
def parse_works(raw):
    if raw is None:
        return []
    if isinstance(raw, list):
        items = []
        for el in raw:
            if isinstance(el, dict):
                items.append(el)
            elif isinstance(el, str) and el.strip():
                items.extend(_parse_one(el))
        return items
    return _parse_one(str(raw))


def _parse_one(raw):
    c = raw.strip()
    if not c:
        return []
    if not c.startswith("["):
        c = "[" + c + "]"
    try:
        parsed = json.loads(c)
        return parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        return [{"publication_date": f"{y}-01-01"}
                for y in re.findall(r'"publication_date":\s*"(\d{4})-\d{2}-\d{2}"', raw)]


def fetch_last_pub(element_ids, cache_path):
    """Fetch the last publication year (any work, solo included) and append
    to the cache as we go, so an interrupted run resumes where it stopped."""
    from neo4j import GraphDatabase
    todo = list(element_ids)
    print(f"Fetching last publication years for {len(todo):,} researchers from Neo4j ...")
    batch, min_batch, done = 1_000, 25, 0
    header = not os.path.exists(cache_path)
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    i = 0
    failures = 0
    while i < len(todo):
        ids = todo[i:i + batch]
        try:
            with driver.session(database=NEO4J_DATABASE) as s:
                res = s.run("MATCH (n) WHERE elementId(n) IN $ids "
                            "RETURN elementId(n) AS element_id, n.works AS works", ids=ids)
                found = {}
                for rec in res:
                    years = []
                    for w in parse_works(rec["works"]):
                        d = w.get("publication_date") if isinstance(w, dict) else None
                        m = re.match(r"(\d{4})", str(d)) if d else None
                        if m:
                            years.append(int(m.group(1)))
                    found[rec["element_id"]] = max(years) if years else None
            pd.DataFrame({"element_id": ids, "last_pub_year": [found.get(e) for e in ids]}).to_csv(
                cache_path, mode="a", header=header, index=False)
            header = False
            i += len(ids)
            done += len(ids)
            failures = 0
            if done % 20_000 < len(ids):
                print(f"  fetched {done:,} / {len(todo):,}")
        except Exception as e:
            failures += 1
            msg = str(e).lower()
            if ("memory" in msg or "transaction" in msg) and batch > min_batch:
                batch = max(batch // 2, min_batch)
                print(f"  memory error -- batch size now {batch}")
                continue
            if failures > 6:
                driver.close()
                raise RuntimeError("Neo4j keeps failing. Restart it and re-run: researchers already "
                                   f"fetched are kept in {cache_path}.")
            wait = min(30 * failures, 180)
            print(f"  WARNING: {type(e).__name__}; retrying in {wait}s (restart Neo4j if it crashed)")
            try:
                driver.close()
            except Exception:
                pass
            time.sleep(wait)
            driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    driver.close()


def last_pub_years(nodes, events_dir, ne):
    """Series node_idx -> last publication year (NaN if unknown), and a note."""
    if LAST_PUB_SOURCE == "events":
        last = ne.groupby("node_idx")["year"].max()
        return last.reindex(nodes), "last year with a co-authored work (node_events_final; solo works ignored)"
    idx = pd.read_csv(os.path.join(events_dir, "node_index.csv"))
    idx = idx[idx["node_idx"].isin(nodes)]
    cache_path = RETIREMENT_CACHE
    if not cache_path:
        hits = _walk(want_file="retirement_last_pub_cache.csv")
        # several copies (e.g. one per build_series folder): use the one with the most researchers
        cache_path = max(hits, key=os.path.getsize) if hits else os.path.join(OUT_DIR, "retirement_last_pub_cache.csv")
    cache = {}
    if os.path.exists(cache_path):
        c = pd.read_csv(cache_path)
        cache = dict(zip(c["element_id"], c["last_pub_year"]))
    todo = [e for e in idx["element_id"] if e not in cache]
    print(f"Last publication years: {len(idx) - len(todo):,} in cache ({cache_path}), "
          f"{len(todo):,} to fetch from Neo4j.")
    if todo:
        print("  (Set LAST_PUB_SOURCE = 'events' at the top to skip Neo4j, at the cost of ignoring "
              "solo-only final years.)")
        fetch_last_pub(todo, cache_path)
        c = pd.read_csv(cache_path)
        cache = dict(zip(c["element_id"], c["last_pub_year"]))
    last = pd.Series(idx["element_id"].map(cache).astype(float).to_numpy(), index=idx["node_idx"].to_numpy())
    return last.reindex(nodes), f"last publication of any kind (n.works via {cache_path})"


# ----------------------------------------------------------------------
# B. Terminal r per dyad
# ----------------------------------------------------------------------
def terminal_r(ev, ne, cutoff, last):
    trusted = pd.Series(np.where((cutoff - last) >= RETIREMENT_GAP_YEARS, last, np.inf), index=last.index)
    trusted[last.isna()] = np.inf
    n_known = int(last.notna().sum())
    n_retired = int(((cutoff - last) >= RETIREMENT_GAP_YEARS).sum())

    dyy = ev.groupby(PAIR + ["year"], as_index=False)["contrib"].sum()
    dy = dyy[PAIR].drop_duplicates()
    ta = dy["a_idx"].map(trusted).fillna(np.inf).to_numpy()
    tb = dy["b_idx"].map(trusted).fillna(np.inf).to_numpy()
    partner_cut = np.minimum(ta, tb)
    dy["end_year"] = np.minimum(cutoff, partner_cut).astype("int64")
    dy["reason"] = np.where(partner_cut < cutoff, "retirement", "data_cutoff")

    dyy = dyy.merge(dy, on=PAIR)
    dyy = dyy[dyy["year"] <= dyy["end_year"]]
    agg = (dyy.groupby(PAIR).agg(w=("contrib", "sum"), active_years=("year", "size"),
                                 first=("year", "min"), end_year=("end_year", "first"),
                                 reason=("reason", "first")).reset_index())
    n_no_window = len(dy) - len(agg)

    nc = ne.groupby(["node_idx", "year"], as_index=False)["contrib"].sum().sort_values(["node_idx", "year"])
    nc["cum"] = nc.groupby("node_idx")["contrib"].cumsum()
    right = nc[["node_idx", "year", "cum"]].sort_values("year")
    agg = agg.sort_values("end_year")
    for col, W in [("a_idx", "Wa"), ("b_idx", "Wb")]:
        left = agg.assign(node_idx=agg[col], year=agg["end_year"]).sort_values("year")
        m = pd.merge_asof(left, right, on="year", by="node_idx", direction="backward")
        agg = m.drop(columns=["node_idx", "year"]).rename(columns={"cum": W})
    ok = agg["Wa"].gt(0) & agg["Wb"].gt(0) & agg["w"].gt(0)
    n_zero_W = int((~ok).sum())
    agg = agg[ok]
    r = (agg["w"] / np.sqrt(agg["Wa"] * agg["Wb"])).to_numpy()
    over = float((r > 1 + 1e-9).mean() * 100)
    print(f"Terminal r: {len(r):,} dyads | skipped: {n_no_window:,} with no shared work up to the end "
          f"year, {n_zero_W:,} with a zero or missing W | r > 1 before clipping: {over:.2f}%")
    return {
        "r": np.minimum(r, 1.0),
        "end_year": agg["end_year"].to_numpy(np.int64),
        "reason": agg["reason"].to_numpy(object),
        "span": (agg["end_year"] - agg["first"] + 1).to_numpy(np.int64),
        "active_years": agg["active_years"].to_numpy(np.int64),
        "config": {"global_max_year": cutoff, "data_cutoff_year": cutoff,
                   "retirement_gap_years": RETIREMENT_GAP_YEARS,
                   "n_retired_researchers": n_retired, "n_researchers": n_known,
                   "min_shared_active_years": None, "r_over_1_pct": over,
                   "skipped_no_window": n_no_window, "skipped_zero_W": n_zero_W},
    }


# ---- statistics and figures: as in dyadic_intensity_terminal.py ----
def summarise(label, vals, n_total):
    return (f"{label:<22} n={vals.size:8,d} ({100.0 * vals.size / n_total:5.1f}%)  "
            f"mean={np.mean(vals):.4f}  median={np.median(vals):.4f}  "
            f"std={np.std(vals):.4f}  p90={np.percentile(vals, 90):.4f}  "
            f"max={np.max(vals):.4f}")


def length_axis(data):
    key = "span" if LENGTH_METRIC == "span" else "active_years"
    lengths = data[key].astype(np.int64).copy()
    if LENGTH_MAX is not None:
        lengths = np.minimum(lengths, LENGTH_MAX)
    label = ("Relationship length (years, first joint work to end of dyad)"
             if key == "span" else "Relationship length (years with a new joint work)")
    return lengths, label


def describe_B(data, note):
    r, reason, cfg = data["r"], data["reason"], data["config"]
    n_res = max(cfg["n_researchers"], 1)
    lines = ["=== Terminal r_ij distribution (one value per dyad), CORRECTED W ===",
             *EXCL_NOTE,
             f"retirement rule: >= {cfg['retirement_gap_years']} silent years through "
             f"{cfg['global_max_year']}; {cfg['n_retired_researchers']:,} / {cfg['n_researchers']:,} "
             f"researchers retired ({100.0 * cfg['n_retired_researchers'] / n_res:.1f}%)",
             f"last publication year source: {note}",
             f"data cutoff for still-active pairs: {cfg['data_cutoff_year']}",
             f"r > 1 before clipping: {cfg['r_over_1_pct']:.2f}% | skipped: {cfg['skipped_no_window']:,} "
             f"(no shared work up to end year), {cfg['skipped_zero_W']:,} (zero or missing W)"]
    log_r = np.log10(r[r > 0])
    mu, sigma = stats.norm.fit(log_r)
    counts, edges = np.histogram(log_r, bins=N_BINS_A, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    lines.append(f"log-normal fit of the terminal r: R^2 = "
                 f"{r_squared(counts, stats.norm.pdf(centers, mu, sigma)):.3f} ({N_BINS_A} bins)")
    lines += ["", summarise("ALL DYADS", r, r.size)]
    for key in ("retirement", "data_cutoff"):
        mask = reason == key
        if mask.any():
            lines.append(summarise(f"ended by {key}", r[mask], r.size))
    lines += ["", f"=== per relationship length ({LENGTH_METRIC}) ==="]
    lengths, _ = length_axis(data)
    for L in np.unique(lengths):
        vals = r[lengths == L]
        if vals.size:
            tag = f"{int(L)}+" if (LENGTH_MAX is not None and L == LENGTH_MAX) else f"{int(L)}"
            lines.append(summarise(f"length = {tag} yr", vals, r.size))
    rep = "\n".join(lines)
    print("\n" + rep)
    with open(out("B_stats"), "w", encoding="utf-8") as fh:
        fh.write(rep + "\n")


def plot_B_3d(data):
    r = data["r"]
    lengths, y_label = length_axis(data)
    keep = [L for L in np.unique(lengths) if np.sum(lengths == L) >= MIN_DYADS_PER_LENGTH]
    if not keep:
        raise RuntimeError(f"No relationship length has >= {MIN_DYADS_PER_LENGTH} dyads.")
    bin_edges = np.linspace(0.0, 1.0, N_BINS + 1)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bar_dx = (bin_edges[1] - bin_edges[0]) * 0.85
    fig = plt.figure(figsize=(11, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("viridis")
    for color, L in zip(cmap(np.linspace(0, 1, len(keep))), keep):
        counts, _ = np.histogram(r[lengths == L], bins=bin_edges, density=True)
        ax.bar(centers, counts, zs=int(L), zdir="y", width=bar_dx, color=color,
               edgecolor="white", linewidth=0.15, alpha=0.9)
    ax.set_xlabel(r"Terminal collaboration intensity  $r_{ij}$", labelpad=12)
    ax.set_ylabel(y_label, labelpad=12)
    ax.set_zlabel("Probability density", labelpad=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(keep[0] - 1, keep[-1] + 1)
    ax.view_init(elev=22, azim=-60)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=keep[0], vmax=keep[-1]))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.08, label="Relationship length (years)")
    if LENGTH_MAX is not None and keep[-1] == LENGTH_MAX:
        cbar.ax.set_title(f"{LENGTH_MAX}+ pooled", fontsize=8, pad=6)
    fig.tight_layout()
    fig.savefig(out("B_3d"), dpi=300)
    plt.close(fig)
    print(f"3D figure saved to {out('B_3d')}")


def plot_B_2d(data):
    r, reason = data["r"], data["reason"]
    bin_edges = np.linspace(0.0, 1.0, N_BINS + 1)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    ax.hist(r, bins=bin_edges, density=True, color="#3b6ea5", edgecolor="white", linewidth=0.4)
    ax.axvline(np.median(r), color="#c1443c", lw=1.5, ls="--", label=f"median = {np.median(r):.3f}")
    ax.set_xlabel(r"Terminal collaboration intensity  $r_{ij}$")
    ax.set_ylabel("Probability density")
    ax.set_xlim(0, 1)
    ax.set_title(f"All dyads, pooled over length (n = {r.size:,})")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    palette = {"retirement": "#c1443c", "data_cutoff": "#3b6ea5"}
    labels = {"retirement": "ended by partner retirement", "data_cutoff": "still active at data cutoff"}
    for key, color in palette.items():
        mask = reason == key
        if not mask.any():
            continue
        counts, _ = np.histogram(r[mask], bins=bin_edges, density=True)
        ax.plot(centers, counts, color=color, lw=2, label=f"{labels[key]} (n = {int(mask.sum()):,})")
        ax.fill_between(centers, 0, counts, color=color, alpha=0.15)
    ax.set_xlabel(r"Terminal collaboration intensity  $r_{ij}$")
    ax.set_ylabel("Probability density")
    ax.set_xlim(0, 1)
    ax.set_title("By reason the dyad's observation window closed")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out("B_2d"), dpi=300)
    plt.close(fig)
    print(f"2D companion figure saved to {out('B_2d')}")


def plot_B_heatmap(data):
    """Appendix C: terminal r by relationship length, one row per length,
    each row a density over log10 r normalized separately; white line = row median."""
    r = data["r"]
    lengths, y_label = length_axis(data)
    keep = [int(L) for L in np.unique(lengths) if np.sum(lengths == L) >= MIN_DYADS_PER_LENGTH]
    if not keep:
        raise RuntimeError(f"No relationship length has >= {MIN_DYADS_PER_LENGTH} dyads.")
    rows = np.arange(keep[0], keep[-1] + 1)             # contiguous rows; missing ones stay empty
    x_edges = np.linspace(HEAT_LOG_MIN, HEAT_LOG_MAX, HEAT_BINS + 1)
    pos = r > 0
    log_r = np.log10(r[pos])
    L_pos = lengths[pos]
    below = np.mean(log_r < HEAT_LOG_MIN) * 100
    H = np.full((len(rows), HEAT_BINS), np.nan)
    med = np.full(len(rows), np.nan)
    rep = ["=== Heatmap of the terminal r by relationship length (Appendix C) ===", *EXCL_NOTE,
           f"dyads: {r.size:,}; with r > 0: {pos.sum():,}; below 10^{HEAT_LOG_MIN:g} "
           f"(outside the x axis, counted in the median): {below:.3f}%",
           f"rows: lengths {rows[0]}..{rows[-1]} ({LENGTH_MAX}+ pooled); rows with fewer than "
           f"{MIN_DYADS_PER_LENGTH} dyads are left empty", "",
           f"{'length':>7} {'n':>10} {'median r':>10}"]
    for i, L in enumerate(rows):
        v = log_r[L_pos == L]
        if v.size < MIN_DYADS_PER_LENGTH:
            continue
        H[i], _ = np.histogram(np.clip(v, HEAT_LOG_MIN, HEAT_LOG_MAX), bins=x_edges, density=True)
        med[i] = np.median(v)
        tag = f"{L}+" if (LENGTH_MAX is not None and L == LENGTH_MAX) else f"{L}"
        rep.append(f"{tag:>7} {v.size:>10,} {10 ** med[i]:>10.4f}")
    m2_16 = [10 ** med[i] for i, L in enumerate(rows) if 2 <= L <= 16 and np.isfinite(med[i])]
    if m2_16:
        rep += ["", f"median r for lengths 2..16: {min(m2_16):.4f} to {max(m2_16):.4f}"]
    text = "\n".join(rep)
    print("\n" + text)
    with open(out("B_heat_stats"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")

    y_edges = np.append(rows - 0.5, rows[-1] + 0.5)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    pc = ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(H), cmap="viridis", shading="flat")
    ok = np.isfinite(med)
    ax.plot(med[ok], rows[ok], color="white", lw=1.5, label="median")
    ticks = np.arange(HEAT_LOG_MIN, HEAT_LOG_MAX + 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"$10^{{{int(t)}}}$" for t in ticks])
    ax.set_xlim(HEAT_LOG_MIN, HEAT_LOG_MAX)
    yt = [t for t in (5, 10, 15, 20, 25) if rows[0] <= t <= rows[-1]]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{t}+" if (LENGTH_MAX is not None and t == LENGTH_MAX) else f"{t}" for t in yt])
    ax.set_ylim(y_edges[0], y_edges[-1])
    ax.set_xlabel(r"Terminal collaboration intensity  $r_{ij}$")
    ax.set_ylabel(y_label)
    fig.colorbar(pc, ax=ax, label=r"Probability density (per unit $\log_{10} r$, per row)")
    ax.legend(loc="upper left", frameon=False, labelcolor="white")
    fig.tight_layout()
    fig.savefig(out("B_heat"), dpi=300)
    plt.close(fig)
    print(f"Heatmap saved to {out('B_heat')}")


def figure_B(ev, ne, cutoff, events_dir):
    print("\n--- Figure B: terminal r by relationship length ---")
    nodes = pd.unique(pd.concat([ev["a_idx"], ev["b_idx"]]))
    last, note = last_pub_years(nodes, events_dir, ne)
    data = terminal_r(ev, ne, cutoff, last)
    data["config"]["last_pub_source"] = note
    with open(out("B_cache"), "wb") as fh:
        pickle.dump(data, fh)
    describe_B(data, note)
    plot_B_3d(data)
    plot_B_2d(data)
    plot_B_heatmap(data)


def heatmap_from_cache():
    global EXCL_NOTE
    path = out("B_cache")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found -- run figure B first (set RUN_ONLY = 'B').")
    print(f"Loading the cached terminal intensities: {path}")
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    EXCL_NOTE = [f"source: cached terminal r of the {'no-advisor' if EXCLUDE_ADVISORS else 'all-dyads'} "
                 f"run ({path})"]
    plot_B_heatmap(data)


# ----------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.only == "H":
        heatmap_from_cache()
        print(f"\nAll outputs in {OUT_DIR}")
        return
    events_dir, ne_dir = locate_inputs()
    print(f"Events: {events_dir}\nW source (corrected): {ne_dir}")
    ev_all, ne, cutoff = load_events(events_dir, ne_dir)
    print(f"Data cutoff (last year in dyad_events): {cutoff}")
    ev = drop_advisor_pairs(ev_all, locate_candidates()) if EXCLUDE_ADVISORS else ev_all
    if args.only in (None, "A"):
        figure_A(ev_all, ev, ne)
    if args.only in (None, "B"):
        figure_B(ev, ne, cutoff, events_dir)
    print(f"\nAll outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()