#!/usr/bin/env python3
"""
Stage 4 (v2, time-aware) of the dyad-lifecycle-clustering pipeline.

The original dyad_lifecycle_characterize.py compared cluster members using
each researcher's CURRENT (2025) h-index, publication count, citation
count, and academic age. That conflates "how accomplished is this
researcher today" with "how accomplished were they when this specific
collaboration was actually happening" -- a dyad from 1990 and a dyad from
2020 get compared on the same, present-day yardstick.

This version instead computes, for each researcher IN EACH DYAD, their
publication record AS OF the dyad's own first-shared-work year:

  - academic_age_at_start   = dyad_start_year - researcher_first_pub_year
  - total_publications_at_start = # of the researcher's works with
                                   publication_date <= dyad_start_year
  - total_citations_at_start    = sum of citations of those works
  - h_index_at_start             = h-index computed over those works
  - i10_index_at_start            = # of those works with >= 10 citations

IMPORTANT CAVEAT: citation counts stored on each work are the FINAL
(2025) citation totals, not the citation count as of dyad_start_year --
OpenAlex does not expose a citation trajectory over time. So
h_index_at_start / total_citations_at_start restrict to the correct SET of
publications (right-censoring on publication date is handled correctly),
but each publication's citation count still reflects citations accumulated
all the way through 2025 (i.e., NOT right-censored on citation date). This
is a standard, disclosed limitation when historical citation trajectories
are unavailable -- state it explicitly wherever these figures are reported.

cs_relevance and BFS depth have no time-resolved equivalent (they are
static node properties) and are carried over unchanged from the original
characterize.py, with the same caveat noted.

Run:
    pip install neo4j pandas scipy matplotlib --break-system-packages
    python dyad_lifecycle_characterize_temporal.py
"""

import os
import re
import json
import time
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from neo4j import GraphDatabase

# ----------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, required=True,
                    help="Must match the RUN_SUFFIX produced by "
                         "dyad_lifecycle_build_series.py / dyad_lifecycle_cluster.py "
                         "/ dyad_lifecycle_add_first_year.py, e.g. '_min5_ageUncapped'.")
    return p.parse_args()


args = parse_args()
RUN_SUFFIX = args.run_suffix

SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
RUN_DIR          = os.path.join(SCRIPT_DIR, f"run{RUN_SUFFIX}")
ASSIGNMENTS_PATH = os.path.join(RUN_DIR, f"dyad_cluster_assignments{RUN_SUFFIX}.csv")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

# Nested inside the per-threshold run folder, e.g.
# run_min5_ageUncapped/temporal_characterize/
OUT_DIR = os.path.join(RUN_DIR, "temporal_characterize")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_FEATURES_CSV = os.path.join(OUT_DIR, f"dyad_cluster_features_temporal{RUN_SUFFIX}.csv")
OUT_STATS_TXT    = os.path.join(OUT_DIR, f"dyad_cluster_stats_temporal{RUN_SUFFIX}.txt")
OUT_BOXPLOT_DIR  = OUT_DIR

ALPHA = 0.05


# ----------------------------------------------------------------------
# Work-record parsing (same defensive parser used elsewhere)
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
        return [{"publication_date": f"{y}-01-01", "citations": 0} for y in dates]


def extract_year(date_str):
    if not date_str:
        return None
    m = re.match(r"(\d{4})", date_str)
    return int(m.group(1)) if m else None


def compute_h_index(citations):
    sorted_c = sorted(citations, reverse=True)
    h = 0
    for i, c in enumerate(sorted_c, start=1):
        if c >= i:
            h = i
        else:
            break
    return h


# ----------------------------------------------------------------------
# 1. Fetch full work records (year, citations) per researcher
# ----------------------------------------------------------------------
FETCH_BATCH = 1_000     # researchers per Neo4j query
MIN_BATCH = 25          # batches are split in half on memory errors, down to this size


def _work_records(session, ids):
    result = session.run(
        "MATCH (n) WHERE elementId(n) IN $ids "
        "RETURN elementId(n) AS element_id, n.works AS works, "
        "       n.cs_relevance AS cs_relevance, n.depth AS depth",
        ids=ids,
    )
    out = []
    for rec in result:
        pairs = []
        for w in parse_works(rec["works"]):
            if not isinstance(w, dict):
                continue
            y = extract_year(w.get("publication_date"))
            c = w.get("citations")
            if y is not None:
                pairs.append((y, c if isinstance(c, (int, float)) else 0))
        out.append((rec["element_id"], pairs,
                    {"cs_relevance": rec["cs_relevance"], "depth": rec["depth"]}))
    return out


def fetch_work_records(element_ids):
    """Same output as before; Neo4j batches are smaller and are split in half
    automatically on memory errors."""
    element_ids = list(element_ids)
    print(f"Fetching full publication records for {len(element_ids):,} researchers ...")
    records, static_attrs = {}, {}
    state = {"driver": GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))}

    def fetch(ids):
        for attempt in range(1, 7):
            try:
                with state["driver"].session(database=NEO4J_DATABASE) as session:
                    return _work_records(session, ids)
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
        raise RuntimeError("Neo4j did not respond after several attempts. Restart Neo4j and re-run.")

    for i in range(0, len(element_ids), FETCH_BATCH):
        for eid, pairs, attrs in fetch(element_ids[i:i + FETCH_BATCH]):
            records[eid] = pairs
            static_attrs[eid] = attrs
        print(f"  fetched {min(i + FETCH_BATCH, len(element_ids)):,} / {len(element_ids):,}")
    state["driver"].close()
    return records, static_attrs


def metrics_as_of(pairs, cutoff_year):
    """Given a researcher's (year, citations) pairs and a cutoff year,
    compute publication/citation/h-index/i10-index metrics restricted to
    works published on or before cutoff_year. See module docstring for the
    citation-censoring caveat."""
    subset = [c for (y, c) in pairs if y is not None and y <= cutoff_year]
    if not subset:
        return {"total_publications_at_start": 0, "total_citations_at_start": 0,
                "h_index_at_start": 0, "i10_index_at_start": 0}
    return {
        "total_publications_at_start": len(subset),
        "total_citations_at_start": sum(subset),
        "h_index_at_start": compute_h_index(subset),
        "i10_index_at_start": sum(1 for c in subset if c >= 10),
    }


def first_pub_year(pairs):
    years = [y for (y, c) in pairs if y is not None]
    return min(years) if years else None


# ----------------------------------------------------------------------
# 2. Build per-dyad, time-sliced features
# ----------------------------------------------------------------------
TIME_METRICS = ["academic_age_at_start", "total_publications_at_start",
                 "total_citations_at_start", "h_index_at_start", "i10_index_at_start"]
STATIC_METRICS = ["cs_relevance", "depth"]


def build_dyad_features(assignments, work_records, static_attrs):
    records = []
    for row in assignments.itertuples():
        a, b, start_year = row.a_element_id, row.b_element_id, row.first_year
        if a not in work_records or b not in work_records or pd.isna(start_year):
            continue
        start_year = int(start_year)

        fpy_a = first_pub_year(work_records[a])
        fpy_b = first_pub_year(work_records[b])
        m_a = metrics_as_of(work_records[a], start_year)
        m_b = metrics_as_of(work_records[b], start_year)
        m_a["academic_age_at_start"] = (start_year - fpy_a) if fpy_a is not None else np.nan
        m_b["academic_age_at_start"] = (start_year - fpy_b) if fpy_b is not None else np.nan

        rec = {"a_idx": row.a_idx, "b_idx": row.b_idx, "cluster": row.cluster,
               "first_year": start_year}

        for m in TIME_METRICS:
            va, vb = m_a.get(m), m_b.get(m)
            if va is None or vb is None or pd.isna(va) or pd.isna(vb):
                rec[f"{m}_min"] = rec[f"{m}_max"] = rec[f"{m}_mean"] = rec[f"{m}_gap"] = np.nan
                continue
            rec[f"{m}_min"] = min(va, vb)
            rec[f"{m}_max"] = max(va, vb)
            rec[f"{m}_mean"] = (va + vb) / 2.0
            rec[f"{m}_gap"] = abs(va - vb)

        sa, sb = static_attrs.get(a, {}), static_attrs.get(b, {})
        for m in STATIC_METRICS:
            va, vb = sa.get(m), sb.get(m)
            if va is None or vb is None:
                rec[f"{m}_min"] = rec[f"{m}_max"] = rec[f"{m}_mean"] = rec[f"{m}_gap"] = np.nan
                continue
            rec[f"{m}_min"] = min(va, vb)
            rec[f"{m}_max"] = max(va, vb)
            rec[f"{m}_mean"] = (va + vb) / 2.0
            rec[f"{m}_gap"] = abs(va - vb)

        records.append(rec)

    return pd.DataFrame(records)


# ----------------------------------------------------------------------
# 3. Statistics: Kruskal-Wallis + pairwise Mann-Whitney (Bonferroni) + effect sizes
# ----------------------------------------------------------------------
def rank_biserial(g1, g2, u_stat):
    n1, n2 = len(g1), len(g2)
    return 1.0 - (2.0 * u_stat) / (n1 * n2)


def eta_squared_kw(h_stat, n_total, n_groups):
    return (h_stat - n_groups + 1) / (n_total - n_groups)


def effect_size_label_r(abs_r):
    if abs_r < 0.10: return "negligible"
    if abs_r < 0.30: return "small"
    if abs_r < 0.50: return "medium"
    return "large"


def effect_size_label_eta_sq(eta_sq):
    if eta_sq < 0.01: return "negligible"
    if eta_sq < 0.06: return "small"
    if eta_sq < 0.14: return "medium"
    return "large"


def test_feature_across_clusters(df, feature_col, report_lines):
    clusters = sorted(df["cluster"].dropna().unique())
    groups = [df.loc[df["cluster"] == c, feature_col].dropna() for c in clusters]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) < 2:
        return

    stat, p = stats.kruskal(*groups)
    n_total = sum(len(g) for g in groups)
    eta_sq = eta_squared_kw(stat, n_total, len(groups))
    report_lines.append(f"\n--- {feature_col} ---")
    report_lines.append(
        f"Kruskal-Wallis: H={stat:.3f}, p={p:.4g}, "
        f"eta-sq={eta_sq:.4f} ({effect_size_label_eta_sq(eta_sq)})"
    )
    for c, g in zip(clusters, groups):
        report_lines.append(f"  cluster {c}: n={len(g)}, mean={g.mean():.3f}, median={g.median():.3f}")

    if p >= ALPHA:
        report_lines.append("  (not significant -- skipping pairwise post-hoc)")
        return

    pairs = list(combinations(clusters, 2))
    n_comparisons = len(pairs)
    for c1, c2 in pairs:
        g1 = df.loc[df["cluster"] == c1, feature_col].dropna()
        g2 = df.loc[df["cluster"] == c2, feature_col].dropna()
        if len(g1) == 0 or len(g2) == 0:
            continue
        u_stat, u_p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
        u_p_corrected = min(u_p * n_comparisons, 1.0)
        r = rank_biserial(g1, g2, u_stat)
        sig = "*" if u_p_corrected < ALPHA else ""
        report_lines.append(
            f"  pairwise {c1} vs {c2}: U={u_stat:.1f}, p={u_p:.4g}, "
            f"p_bonferroni={u_p_corrected:.4g} {sig} | "
            f"rank-biserial r={r:.3f} ({effect_size_label_r(abs(r))})"
        )


def boxplot_feature(df, feature_col):
    clusters = sorted(df["cluster"].dropna().unique())
    data = [df.loc[df["cluster"] == c, feature_col].dropna() for c in clusters]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot(data, tick_labels=[f"Cluster {c}" for c in clusters], showmeans=True)
    ax.set_ylabel(feature_col)
    ax.set_title(feature_col + " (at collaboration start)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path = os.path.join(OUT_BOXPLOT_DIR, f"boxplot_temporal_{feature_col}{RUN_SUFFIX}.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
def main():
    assignments = pd.read_csv(ASSIGNMENTS_PATH)
    if "first_year" not in assignments.columns:
        raise RuntimeError(
            f"{ASSIGNMENTS_PATH} has no 'first_year' column -- run "
            f"dyad_lifecycle_add_first_year.py first."
        )

    element_ids = pd.unique(
        pd.concat([assignments["a_element_id"], assignments["b_element_id"]])
    )
    work_records, static_attrs = fetch_work_records(element_ids)

    print("Building time-sliced per-dyad features (at collaboration start) ...")
    dyad_features = build_dyad_features(assignments, work_records, static_attrs)
    dyad_features.to_csv(OUT_FEATURES_CSV, index=False)
    print(f"Saved {OUT_FEATURES_CSV} ({len(dyad_features):,} dyads)")

    print("Running Kruskal-Wallis + pairwise Mann-Whitney (Bonferroni) + effect sizes ...")
    report_lines = [f"Dyad lifecycle cluster characterization -- AT COLLABORATION START "
                     f"(n={len(dyad_features):,} dyads)",
                     "CAVEAT: citation counts are final (2025) totals restricted to works "
                     "published on/before the dyad's start year -- NOT citations accrued "
                     "only up to that year. h_index_at_start / total_citations_at_start "
                     "therefore right-censor on publication date correctly, but not on "
                     "citation accumulation date. cs_relevance / depth have no "
                     "time-resolved equivalent and reflect the present-day (2025) value."]
    feature_cols = [c for c in dyad_features.columns
                     if c not in ("a_idx", "b_idx", "cluster", "first_year")]
    for col in feature_cols:
        test_feature_across_clusters(dyad_features, col, report_lines)
        boxplot_feature(dyad_features, col)

    report = "\n".join(report_lines)
    print("\n" + report)
    with open(OUT_STATS_TXT, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\nFull report saved to {OUT_STATS_TXT}")


if __name__ == "__main__":
    main()