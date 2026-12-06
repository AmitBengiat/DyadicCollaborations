#!/usr/bin/env python3
"""
Tests whether each cluster-characterization covariate carries explanatory
power INDEPENDENT of the dyad's initial collaboration intensity r_ij(0),
or whether it is largely a restatement of what r_ij(0) already encodes
mechanically via the Salton normalization (Eq. 2: r_ij = w_ij / sqrt(W_i*W_j)
-- a small W_i, e.g. from a short career so far, mechanically inflates
r_ij(0) even with no behavioral content).

Two complementary tests, per candidate covariate X:

  1. Residualization: regress log1p(X) on log1p(r_ij(0)) (pooled across
     all dyads), take the residuals, and test whether these residuals
     still differ across lifecycle clusters (Kruskal-Wallis + eta-squared).

  2. Multinomial logistic regression: compare a baseline model
     (cluster ~ log1p(r_ij(0))) to an extended model
     (cluster ~ log1p(r_ij(0)) + standardized X) via a likelihood-ratio
     test and the change in McFadden's pseudo-R^2.

CHANGES vs. the previous version:
  - --run-suffix is now OPTIONAL. With no arguments (e.g. pressing Run in
    PyCharm) the script processes _min5_age15, _min8_age15 and
    _min10_age15 one after the other.
  - 'first_year' (the year the dyad was formed) is added as a candidate
    covariate, to test whether cluster membership partly reflects the
    period in which the dyad was formed. Its "raw eta2" in Part 1 is
    simply the Kruskal-Wallis effect size of formation year across
    clusters.
  - The report now also includes a per-cluster summary of first_year.

NOTE: r_ij(0) is read from the series pickle, whose series are smoothed.
Because the smoothing is initialized at the first value
(smoothed[0] = series[0]), r_ij(0) is identical for the raw and the
smoothed series -- only the cluster labels differ between runs.

Requires no Neo4j queries.

Run:
    pip install pandas numpy scipy statsmodels --break-system-packages
    python dyad_lifecycle_control_r0.py                          # all three runs
    python dyad_lifecycle_control_r0.py --run-suffix _min5_age15 # one run
"""

import os
import pickle
import argparse

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

# ----------------------------------------------------------------------
DEFAULT_SUFFIXES = ["_min5_age15", "_min8_age15", "_min10_age15"]
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CANDIDATES = [
    "first_year",
    "academic_age_at_start_mean",
    "academic_age_at_start_gap",
    "total_publications_at_start_mean",
    "total_citations_at_start_mean",
    "h_index_at_start_mean",
    "i10_index_at_start_mean",
]

pd.set_option("display.width", 200)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, default=None,
                    help="e.g. '_min5_age15'. Omit to process all default runs.")
    return p.parse_args()


def eta_squared_kw(h_stat, n_total, n_groups):
    return (h_stat - n_groups + 1) / (n_total - n_groups)


def eta_label(eta_sq):
    if eta_sq < 0.01: return "negligible"
    if eta_sq < 0.06: return "small"
    if eta_sq < 0.14: return "medium"
    return "large"


def kw_eta(df, col):
    clusters = sorted(df["cluster"].dropna().unique())
    groups = [df.loc[df["cluster"] == c, col].dropna() for c in clusters]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) < 2:
        return np.nan, np.nan
    stat, p = stats.kruskal(*groups)
    n_total = sum(len(g) for g in groups)
    return eta_squared_kw(stat, n_total, len(groups)), p


def run(run_suffix):
    print("=" * 70)
    print(f"RUN {run_suffix}")
    print("=" * 70)

    run_dir = os.path.join(SCRIPT_DIR, f"run{run_suffix}")
    series_path = os.path.join(run_dir, f"dyad_r_series{run_suffix}.pkl")
    features_csv = os.path.join(
        run_dir, "temporal_characterize",
        f"dyad_cluster_features_temporal{run_suffix}.csv",
    )
    for p in (series_path, features_csv):
        if not os.path.exists(p):
            print(f"MISSING: {p}\n(skipping this run)\n")
            return

    out_dir = os.path.join(run_dir, "control_r0")
    os.makedirs(out_dir, exist_ok=True)
    out_report_txt = os.path.join(out_dir, f"control_r0_report{run_suffix}.txt")

    print(f"Loading series from {series_path} ...")
    with open(series_path, "rb") as fh:
        payload = pickle.load(fh)
    series_dict = payload["series"]
    r0 = {key: float(np.asarray(val)[0]) for key, val in series_dict.items()}

    print(f"Loading temporal features from {features_csv} ...")
    df = pd.read_csv(features_csv)
    df["r0"] = [r0.get((a, b), np.nan) for a, b in zip(df["a_idx"], df["b_idx"])]
    df = df.dropna(subset=["r0", "cluster"])
    df["log_r0"] = np.log1p(df["r0"].clip(lower=0))

    report = []
    report.append(f"RUN {run_suffix}")
    report.append(f"n dyads with r0 + features: {len(df):,}\n")

    # ------------------------------------------------------------------
    # Per-cluster summaries of r0 and formation year
    # ------------------------------------------------------------------
    report.append("=== r_ij(0) by cluster ===")
    report.append(df.groupby("cluster")["r0"].describe().round(4).to_string())
    report.append("\n=== Formation year (first_year) by cluster ===")
    report.append(df.groupby("cluster")["first_year"].describe().round(1).to_string())
    report.append("")

    # ------------------------------------------------------------------
    # Part 1: residualization
    # ------------------------------------------------------------------
    report.append("=== Part 1: eta-squared before vs after controlling for r_ij(0) ===")
    report.append(f"{'covariate':38s} {'raw eta2':>10s} {'resid eta2':>12s}  labels")
    for col in CANDIDATES:
        if col not in df.columns:
            report.append(f"{col:38s} (column missing -- skipped)")
            continue
        sub = df.dropna(subset=[col]).copy()
        sub["log_x"] = np.log1p(sub[col].clip(lower=0))

        raw_eta, raw_p = kw_eta(sub, col)

        ols = smf.ols("log_x ~ log_r0", data=sub).fit()
        sub["resid"] = ols.resid
        resid_eta, resid_p = kw_eta(sub, "resid")

        line = (f"{col:38s} {raw_eta:10.4f} {resid_eta:12.4f}  "
                f"raw={eta_label(raw_eta)}, resid={eta_label(resid_eta)}")
        report.append(line)
        print(line)

    # ------------------------------------------------------------------
    # Part 2: multinomial logistic regression, baseline vs extended
    # ------------------------------------------------------------------
    report.append("\n=== Part 2: multinomial logit -- does X improve on r_ij(0) alone? ===")
    y = df["cluster"].astype(int)
    X_base = sm.add_constant(df[["log_r0"]])
    base_model = sm.MNLogit(y, X_base).fit(disp=0)
    report.append(f"Baseline (log_r0 only), all dyads: pseudo-R2 = {base_model.prsquared:.4f}")
    report.append(f"{'covariate':38s} {'pR2 base':>9s} {'pR2 ext':>9s} {'LR chi2':>9s} {'p-value':>10s}")

    for col in CANDIDATES:
        if col not in df.columns:
            continue
        sub = df.dropna(subset=[col]).copy()
        y_sub = sub["cluster"].astype(int)

        x_std = (sub[col] - sub[col].mean()) / sub[col].std()
        X_ext = sm.add_constant(pd.DataFrame({"log_r0": sub["log_r0"], "x_std": x_std}))
        X_base_sub = sm.add_constant(sub[["log_r0"]])

        base_sub_model = sm.MNLogit(y_sub, X_base_sub).fit(disp=0)
        ext_model = sm.MNLogit(y_sub, X_ext).fit(disp=0)

        lr_stat = 2 * (ext_model.llf - base_sub_model.llf)
        df_diff = ext_model.df_model - base_sub_model.df_model
        p_val = stats.chi2.sf(lr_stat, df_diff)

        line = (f"{col:38s} {base_sub_model.prsquared:9.4f} {ext_model.prsquared:9.4f} "
                f"{lr_stat:9.1f} {p_val:10.3g}")
        report.append(line)
        print(line)

    report_text = "\n".join(report)
    with open(out_report_txt, "w", encoding="utf-8") as fh:
        fh.write(report_text + "\n")
    print("\n" + report_text)
    print(f"\nSaved report to {out_report_txt}\n")


def main():
    args = parse_args()
    suffixes = [args.run_suffix] if args.run_suffix else DEFAULT_SUFFIXES
    for s in suffixes:
        run(s)


if __name__ == "__main__":
    main()