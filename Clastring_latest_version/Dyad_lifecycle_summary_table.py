#!/usr/bin/env python3
"""
Builds the final Pooled/Gap summary table (for the paper) directly from
the already-computed dyad_cluster_features_temporal*.csv -- no Neo4j
queries, no re-clustering. Just reads existing per-dyad _mean/_gap
columns and reports, per metric:

  - "Pooled":  average across every individual researcher in the
               cluster's dyads (mathematically identical to averaging the
               per-dyad pairwise mean, since every dyad contributes
               exactly two researchers).
  - "Gap":     average of the within-dyad absolute difference between
               the two researchers.

along with the Kruskal-Wallis eta-squared effect size for each row.

Run:
    pip install pandas scipy --break-system-packages
    python dyad_lifecycle_summary_table.py
"""

import os
import argparse

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, required=True,
                    help="Must match the RUN_SUFFIX used by the upstream "
                         "pipeline scripts, e.g. '_min5_ageUncapped'.")
    return p.parse_args()


args = parse_args()
RUN_SUFFIX = args.run_suffix

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(SCRIPT_DIR, f"run{RUN_SUFFIX}")
FEATURES_CSV = os.path.join(
    RUN_DIR, "temporal_characterize",
    f"dyad_cluster_features_temporal{RUN_SUFFIX}.csv",
)
OUT_TABLE_CSV = os.path.join(
    RUN_DIR, "temporal_characterize",
    f"summary_table_pooled_gap{RUN_SUFFIX}.csv",
)

# Metric base names (without the _mean / _gap suffix) and how to label
# them in the final table.
METRICS = [
    ("total_publications_at_start", "Publications (at start)"),
    ("total_citations_at_start",    "Citations (at start)"),
    ("h_index_at_start",            "h-index (at start)"),
    ("i10_index_at_start",          "i10-index (at start)"),
    ("academic_age_at_start",       "Academic age, yrs (at start)"),
    ("depth",                       "BFS depth"),
]


def eta_squared_kw(h_stat, n_total, n_groups):
    return (h_stat - n_groups + 1) / (n_total - n_groups)


def effect_size_label_eta_sq(eta_sq):
    if eta_sq < 0.01: return "negligible"
    if eta_sq < 0.06: return "small"
    if eta_sq < 0.14: return "medium"
    return "large"


def summarize(df, col):
    clusters = sorted(df["cluster"].dropna().unique())
    groups = [df.loc[df["cluster"] == c, col].dropna() for c in clusters]
    groups = [g for g in groups if len(g) > 0]
    means = {c: g.mean() for c, g in zip(clusters, groups)}

    if len(groups) < 2:
        return means, np.nan, "n/a"

    stat, p = stats.kruskal(*groups)
    n_total = sum(len(g) for g in groups)
    eta_sq = eta_squared_kw(stat, n_total, len(groups))
    return means, eta_sq, effect_size_label_eta_sq(eta_sq)


def main():
    print(f"Loading {FEATURES_CSV} ...")
    df = pd.read_csv(FEATURES_CSV)
    clusters = sorted(df["cluster"].dropna().unique())

    rows = []
    for base, label in METRICS:
        for kind, suffix, sublabel in [("Pooled", "_mean", ""), ("Gap", "_gap", " (gap)")]:
            col = f"{base}{suffix}"
            if col not in df.columns:
                print(f"  (skipping missing column: {col})")
                continue
            means, eta_sq, eta_label = summarize(df, col)
            row = {"metric": label + sublabel, "type": kind}
            for c in clusters:
                row[f"cluster_{c}"] = round(means.get(c, np.nan), 3)
            row["eta_sq"] = round(eta_sq, 4) if not np.isnan(eta_sq) else np.nan
            row["eta_sq_label"] = eta_label
            rows.append(row)

    table = pd.DataFrame(rows)
    print("\n" + table.to_string(index=False))

    table.to_csv(OUT_TABLE_CSV, index=False)
    print(f"\nSaved clean summary table to {OUT_TABLE_CSV}")

    # Also print a LaTeX-ready version
    print("\n=== LaTeX rows (Metric & Cluster0 & Cluster1 & Cluster2 & eta^2) ===")
    for _, r in table.iterrows():
        vals = " & ".join(str(r.get(f"cluster_{c}", "")) for c in clusters)
        print(f"{r['metric']} & {vals} & {r['eta_sq']} ({r['eta_sq_label']}) \\\\")


if __name__ == "__main__":
    main()