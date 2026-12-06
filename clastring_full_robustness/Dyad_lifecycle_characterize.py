#!/usr/bin/env python3
"""
Stage 4 of the dyad-lifecycle-clustering pipeline.

Takes dyad_cluster_assignments.csv (from dyad_lifecycle_cluster.py) and
asks: do the lifecycle clusters differ systematically in who the two
researchers in the dyad ARE -- their h-index, academic age, productivity,
CS-relevance -- and in the ASYMMETRY between them (e.g. a big h-index gap
suggesting a senior/junior or mentor/mentee pairing)?

This mirrors the statistical approach of the Home Venues paper: Kruskal-
Wallis across clusters for each feature, then pairwise Mann-Whitney U
tests with Bonferroni correction between cluster pairs.

Steps:
  1. Read the unique elementIds referenced in dyad_cluster_assignments.csv.
  2. Query Neo4j for each researcher's h_index, total_publications,
     total_citations, cs_relevance, and 'works' (parsed to derive
     academic age = CURRENT_YEAR - first publication year).
  3. Build per-dyad features: for each metric, the MIN (junior side), MAX
     (senior side), MEAN, and GAP (|a - b|) across the two researchers.
  4. Kruskal-Wallis test per feature across clusters; if significant,
     pairwise Mann-Whitney U with Bonferroni correction between every
     pair of clusters.
  5. Save boxplots per feature (faceted by cluster) and a text report
     with all test statistics -- this is the material that would feed a
     Results paragraph.

Run:
    pip install neo4j pandas scipy matplotlib --break-system-packages
    python dyad_lifecycle_characterize.py
"""

import os
import re
import json
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from neo4j import GraphDatabase

# ----------------------------------------------------------------------
# Must match the RUN_SUFFIX used in dyad_lifecycle_cluster.py for the run
# you want to characterize (e.g. "_min5" for the MIN_ACTIVE_YEARS=5
# robustness check, "" for the original MIN_ACTIVE_YEARS=8 run).
RUN_SUFFIX = "_min5_age15"

SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
ASSIGNMENTS_PATH = os.path.join(SCRIPT_DIR, f"dyad_cluster_assignments{RUN_SUFFIX}.csv")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

CURRENT_YEAR = 2025   # used to compute academic_age = CURRENT_YEAR - first_pub_year

OUT_FEATURES_CSV = os.path.join(SCRIPT_DIR, f"dyad_cluster_features{RUN_SUFFIX}.csv")
OUT_STATS_TXT    = os.path.join(SCRIPT_DIR, f"dyad_cluster_stats{RUN_SUFFIX}.txt")
OUT_BOXPLOT_DIR  = SCRIPT_DIR

ALPHA = 0.05


# ----------------------------------------------------------------------
# 1. Fetch node attributes from Neo4j
# ----------------------------------------------------------------------
def parse_works(raw):
    """Same defensive parser as the other scripts: `works` can come back
    as a list of dicts, a list of JSON-object strings, or (rarely) one
    big string -- handle all three."""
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


def first_pub_year(works):
    years = []
    for w in works:
        d = w.get("publication_date")
        if d:
            m = re.match(r"(\d{4})", d)
            if m:
                years.append(int(m.group(1)))
    return min(years) if years else None


def fetch_node_features(element_ids):
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    rows = []
    element_ids = list(element_ids)
    print(f"Fetching attributes for {len(element_ids):,} distinct researchers ...")

    # batch the lookup so the parameter list / query stays reasonably sized
    BATCH = 5_000
    with driver.session(database=NEO4J_DATABASE) as session:
        for i in range(0, len(element_ids), BATCH):
            batch_ids = element_ids[i:i + BATCH]
            result = session.run(
                """
                MATCH (n) WHERE elementId(n) IN $ids
                RETURN elementId(n) AS element_id,
                       n.h_index AS h_index,
                       n.total_publications AS total_publications,
                       n.total_citations AS total_citations,
                       n.cs_relevance AS cs_relevance,
                       n.depth AS depth,
                       n.works AS works
                """,
                ids=batch_ids,
            )
            for rec in result:
                works = parse_works(rec["works"])
                fpy = first_pub_year(works)
                academic_age = (CURRENT_YEAR - fpy) if fpy is not None else None
                rows.append({
                    "element_id": rec["element_id"],
                    "h_index": rec["h_index"],
                    "total_publications": rec["total_publications"],
                    "total_citations": rec["total_citations"],
                    "cs_relevance": rec["cs_relevance"],
                    "depth": rec["depth"],
                    "academic_age": academic_age,
                })
            print(f"  fetched {min(i + BATCH, len(element_ids)):,} / {len(element_ids):,}")

    driver.close()
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 2. Build per-dyad features (min / max / mean / gap for each metric)
# ----------------------------------------------------------------------
METRICS = ["h_index", "total_publications", "total_citations", "cs_relevance", "academic_age", "depth"]


def build_dyad_features(assignments, node_features):
    feat = node_features.set_index("element_id")

    records = []
    for _, row in assignments.iterrows():
        a, b = row["a_element_id"], row["b_element_id"]
        if a not in feat.index or b not in feat.index:
            continue
        fa, fb = feat.loc[a], feat.loc[b]
        rec = {"a_idx": row["a_idx"], "b_idx": row["b_idx"], "cluster": row["cluster"]}
        for m in METRICS:
            va, vb = fa.get(m), fb.get(m)
            if va is None or vb is None or pd.isna(va) or pd.isna(vb):
                rec[f"{m}_min"] = rec[f"{m}_max"] = rec[f"{m}_mean"] = rec[f"{m}_gap"] = np.nan
                continue
            rec[f"{m}_min"] = min(va, vb)
            rec[f"{m}_max"] = max(va, vb)
            rec[f"{m}_mean"] = (va + vb) / 2.0
            rec[f"{m}_gap"] = abs(va - vb)
        records.append(rec)

    return pd.DataFrame(records)


# ----------------------------------------------------------------------
# 3. Statistical testing: Kruskal-Wallis + pairwise Mann-Whitney/Bonferroni
# ----------------------------------------------------------------------
def rank_biserial(g1, g2, u_stat):
    """Effect size for Mann-Whitney U: ranges -1..1, |r|<0.1 negligible,
    ~0.3 medium, ~0.5+ large (Cohen-style rule of thumb adapted for r)."""
    n1, n2 = len(g1), len(g2)
    return 1.0 - (2.0 * u_stat) / (n1 * n2)


def eta_squared_kw(h_stat, n_total, n_groups):
    """Effect size for Kruskal-Wallis: ranges 0..1, ~0.01 small, ~0.06
    medium, ~0.14+ large (conventional epsilon-squared / eta-squared
    thresholds borrowed from ANOVA effect-size conventions)."""
    return (h_stat - n_groups + 1) / (n_total - n_groups)


def effect_size_label_r(abs_r):
    """Thresholds for rank-biserial correlation (same scale as Cohen's r)."""
    if abs_r < 0.10:
        return "negligible"
    if abs_r < 0.30:
        return "small"
    if abs_r < 0.50:
        return "medium"
    return "large"


def effect_size_label_eta_sq(eta_sq):
    """Conventional ANOVA-style thresholds for eta-squared / epsilon-squared
    (Kruskal-Wallis effect size) -- NOT the same scale as rank-biserial r."""
    if eta_sq < 0.01:
        return "negligible"
    if eta_sq < 0.06:
        return "small"
    if eta_sq < 0.14:
        return "medium"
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
        u_p_corrected = min(u_p * n_comparisons, 1.0)   # Bonferroni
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
    ax.set_title(feature_col)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path = os.path.join(OUT_BOXPLOT_DIR, f"boxplot_{feature_col}{RUN_SUFFIX}.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
def main():
    assignments = pd.read_csv(ASSIGNMENTS_PATH)
    if "a_element_id" not in assignments.columns:
        raise RuntimeError(
            f"{ASSIGNMENTS_PATH} has no element_id columns -- make sure "
            f"dyad_lifecycle_cluster.py found dyad_events/node_index.csv when it ran."
        )

    element_ids = pd.unique(
        pd.concat([assignments["a_element_id"], assignments["b_element_id"]])
    )
    node_features = fetch_node_features(element_ids)

    print("Building per-dyad features (min/max/mean/gap per metric) ...")
    dyad_features = build_dyad_features(assignments, node_features)
    dyad_features.to_csv(OUT_FEATURES_CSV, index=False)
    print(f"Saved {OUT_FEATURES_CSV}")

    print("Running Kruskal-Wallis + pairwise Mann-Whitney (Bonferroni) per feature ...")
    report_lines = [f"Dyad lifecycle cluster characterization (n={len(dyad_features):,} dyads)"]
    feature_cols = [c for c in dyad_features.columns if c not in ("a_idx", "b_idx", "cluster")]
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