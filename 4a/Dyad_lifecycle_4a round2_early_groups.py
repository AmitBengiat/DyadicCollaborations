#!/usr/bin/env python3
"""
Paper 4a -- Stage 2, round 2 (A3): validation of the early-intensity groups.

The career analysis (Dyad_lifecycle_rq1_outcomes_v3_Wcorr.py) assigns each
dyad to LS / MR / HD by the nearest cluster profile over ages 0-4 only.
This script checks how well that EARLY group agrees with the lifecycle
cluster of the dyad's FULL trajectory (the main tau = 5 clustering):

  0. Checks: the career sample is the one in the paper (36,305 dyads); the
     run's cluster shares are 80.8 / 16.8 / 2.4; and the early intensity of
     the v3 table (r0, slope over ages 0-4) equals that of the run's series
     for the same dyads (same corrected W, same smoothing).
  1. Coverage: which career-sample dyads are also in the tau = 5 run
     (>= 5 active years over their whole history). Only these can be compared.
  2. Early group (rows) vs full-trajectory cluster (columns): counts, row %
     (where each early group ends up) and column % (where each full cluster
     came from).
  3. Agreement: share with the same label in each early group, overall
     (unweighted, and weighted by the population shares of the early groups
     reported in the paper), ARI and NMI, and the number of LS <-> HD moves.
  4. Agreement by decade of formation.

Inputs (no Neo4j; all are found automatically in the project folder):
  rq1_outcomes_v3_Wcorr/rq1_outcomes_v3_long.csv
  run_min5_age15_Wcorr/dyad_cluster_assignments_min5_age15_Wcorr.csv
  run_min5_age15_Wcorr/per_age_stats_min5_age15_Wcorr.csv
      (clusters named LS / MR / HD by their mean at age 0, exactly as
       assign_groups() in the v3 script)
  run_min5_age15_Wcorr/dyad_r_series_min5_age15_Wcorr.pkl  (check 0 only)

Just press Run in PyCharm. Runs in a minute or two.
Output (in a new folder round2_4a_early_groups/ next to this script):
  round2_A3_report.txt   <- paste this into the chat
  *.csv                  the tables
"""

import os
import pickle
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
V3_DIR       = r""     # folder rq1_outcomes_v3_Wcorr; empty = search the project
RUN_DIR      = r""     # folder run_min5_age15_Wcorr;  empty = search the project
RUN_SUFFIX   = "_min5_age15_Wcorr"
OUT_DIR      = os.path.join(SCRIPT_DIR, "round2_4a_early_groups")

GROUPS = ["LS", "MR", "HD"]
PAIR   = ["a_idx", "b_idx"]
EXPOSURE_YEARS = 5
# Values reported in the paper, used as checks and for the weighted agreement
EXPECTED_DYADS      = 36_305
EXPECTED_RUN_SHARES = {"LS": 80.8, "MR": 16.8, "HD": 2.4}
EARLY_GROUP_SHARES  = {"LS": 73.6, "MR": 22.3, "HD": 4.0}   # among the 159,664 eligible dyads

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events", "node_events",
             "node_events_final", "node_events_corrected", "node_summary_corrected"}

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
REP = []


def log(line=""):
    print(line, flush=True)
    REP.append(str(line))


def log_table(df, name, digits=1):
    df.to_csv(os.path.join(OUT_DIR, f"{name}.csv"))
    log(f"[{name}]")
    log(df.round(digits).to_string())


def find_dir(name, configured=""):
    """configured path if set; else SCRIPT_DIR/name; else search the project folder."""
    if configured:
        if os.path.isdir(configured):
            return configured
        raise FileNotFoundError(f"{configured} (set at the top of this script) does not exist.")
    local = os.path.join(SCRIPT_DIR, name)
    if os.path.isdir(local):
        return local
    print(f"Searching {PROJECT_ROOT} for a folder named {name} ...")
    hits = []
    for dirpath, dirnames, _ in os.walk(PROJECT_ROOT):
        if os.path.basename(dirpath) == name:
            hits.append(dirpath)
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames
                       if d == name or (d not in SKIP_DIRS and not d.startswith("run_"))]
    if len(hits) == 1:
        print(f"  found: {hits[0]}")
        return hits[0]
    if not hits:
        raise FileNotFoundError(f"No folder named {name} under {PROJECT_ROOT}; set it at the top.")
    raise FileNotFoundError(f"Several folders named {name}; set the right one at the top:\n  "
                            + "\n  ".join(hits))


def agreement(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return {"same label %": (a == b).mean() * 100,
            "ARI": adjusted_rand_score(a, b),
            "NMI": normalized_mutual_info_score(a, b)}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    v3_dir = find_dir("rq1_outcomes_v3_Wcorr", V3_DIR)
    run_dir = find_dir(f"run{RUN_SUFFIX}", RUN_DIR)

    try:
        log("ROUND 2 (paper 4a) -- A3: early-intensity groups vs full-trajectory clusters")
        log(f"Career table: {os.path.join(v3_dir, 'rq1_outcomes_v3_long.csv')}")
        log(f"Run folder:   {run_dir}")
        log(f"Output:       {OUT_DIR}")

        # ---------------- career sample (one row per dyad) ----------------
        long = pd.read_csv(os.path.join(v3_dir, "rq1_outcomes_v3_long.csv"),
                           usecols=PAIR + ["group", "first_year", "r0", "slope"])
        dy = long.drop_duplicates(subset=PAIR).copy()
        for c in PAIR:
            dy[c] = dy[c].astype("int64")
        log(f"\nCareer-sample dyads: {len(dy):,} (paper: {EXPECTED_DYADS:,})  "
            + ", ".join(f"{g}={int((dy['group'] == g).sum()):,}" for g in GROUPS))

        # ---------------- full-trajectory clusters ----------------
        prof = pd.read_csv(os.path.join(run_dir, f"per_age_stats{RUN_SUFFIX}.csv"))
        order = prof[prof["age"] == 0].set_index("cluster")["mean"].sort_values().index.tolist()
        name_map = dict(zip(order, GROUPS))
        assign = pd.read_csv(os.path.join(run_dir, f"dyad_cluster_assignments{RUN_SUFFIX}.csv"),
                             usecols=PAIR + ["cluster"])
        for c in PAIR:
            assign[c] = assign[c].astype("int64")
        assign["full"] = assign["cluster"].map(name_map)
        shares = assign["full"].value_counts(normalize=True).reindex(GROUPS) * 100
        log("Run clusters named by mean intensity at age 0: "
            + ", ".join(f"cluster {c} = {n}" for c, n in name_map.items()))
        log("Run cluster shares (%): " + ", ".join(f"{g} {shares[g]:.1f}" for g in GROUPS)
            + "   [paper: " + ", ".join(f"{g} {v}" for g, v in EXPECTED_RUN_SHARES.items()) + "]")

        m = dy.merge(assign[PAIR + ["full"]], on=PAIR, how="left")

        # ---------------- 0. consistency of the early intensity ----------------
        log("\n=== 0. Same early intensity in the career table and in the run's series? ===")
        with open(os.path.join(run_dir, f"dyad_r_series{RUN_SUFFIX}.pkl"), "rb") as fh:
            series = pickle.load(fh)["series"]
        keys = list(series.keys())
        kd = pd.DataFrame(keys, columns=PAIR).astype("int64")
        first = np.array([float(np.ravel(series[k])[0]) for k in keys])
        last_exp = np.array([float(np.ravel(series[k])[EXPOSURE_YEARS - 1])
                             if len(np.ravel(series[k])) >= EXPOSURE_YEARS else np.nan for k in keys])
        kd["run_r0"] = first
        kd["run_slope"] = last_exp - first
        chk = m.merge(kd, on=PAIR, how="inner")
        for a, b, lab in [("r0", "run_r0", "r(0)"), ("slope", "run_slope", "change over ages 0-4")]:
            ok = chk[[a, b]].dropna()
            rel = (ok[a] - ok[b]).abs() / ok[b].abs().clip(lower=1e-12)
            log(f"  {lab}: n={len(ok):,}; identical (rel. diff < 1e-6): {(rel < 1e-6).mean() * 100:.1f}%; "
                f"median rel. diff = {rel.median():.2e}; correlation = {ok[a].corr(ok[b]):.4f}")

        # ---------------- 1. coverage ----------------
        log("\n=== 1. Career-sample dyads that are also in the tau = 5 run ===")
        cov = pd.DataFrame({
            "dyads": m.groupby("group").size(),
            "in tau=5 run": m.groupby("group")["full"].apply(lambda s: s.notna().sum()),
        }).reindex(GROUPS)
        cov["in run %"] = cov["in tau=5 run"] / cov["dyads"] * 100
        log_table(cov, "A3_coverage")
        c = m.dropna(subset=["full"])

        # ---------------- 2. cross-tabulation ----------------
        log("\n=== 2. Early group (rows) vs full-trajectory cluster (columns) ===")
        ct = pd.crosstab(c["group"], c["full"]).reindex(index=GROUPS, columns=GROUPS, fill_value=0)
        ct.index.name, ct.columns.name = "early group", "full cluster"
        log_table(ct, "A3_crosstab_counts", 0)
        log("Row % (where each early group ends up):")
        log_table(ct.div(ct.sum(axis=1), axis=0) * 100, "A3_crosstab_row_pct")
        log("Column % (which early group each full cluster came from; NOTE: depends on the sampling "
            "of 15,000 LS / 15,000 MR / all HD):")
        log_table(ct.div(ct.sum(axis=0), axis=1) * 100, "A3_crosstab_col_pct")

        # ---------------- 3. agreement ----------------
        log("\n=== 3. Agreement ===")
        per_group = {g: (c.loc[c["group"] == g, "full"] == g).mean() * 100 for g in GROUPS}
        log("Same label within each early group (%): "
            + ", ".join(f"{g} {v:.1f}" for g, v in per_group.items()))
        w = sum(EARLY_GROUP_SHARES[g] * per_group[g] for g in GROUPS) / sum(EARLY_GROUP_SHARES.values())
        ag = agreement(c["group"], c["full"])
        log(f"Overall same label: {ag['same label %']:.1f}% in the sample (HD over-sampled); "
            f"{w:.1f}% weighted by the population shares of the early groups "
            f"({', '.join(f'{g} {v}' for g, v in EARLY_GROUP_SHARES.items())}).")
        log(f"ARI = {ag['ARI']:.3f}, NMI = {ag['NMI']:.3f} (in the sample)")
        moves = int((((c["group"] == "LS") & (c["full"] == "HD")) |
                     ((c["group"] == "HD") & (c["full"] == "LS"))).sum())
        log(f"LS <-> HD moves: {moves:,}")

        # ---------------- 4. by decade ----------------
        log("\n=== 4. Same label % by decade of formation (decades with >= 100 dyads) ===")
        c = c.copy()
        c["decade"] = (c["first_year"] // 10 * 10).astype(int)
        rows = {}
        for d, s in c.groupby("decade"):
            if len(s) >= 100:
                rows[d] = {"n": len(s), **{f"{g} same %": (s.loc[s["group"] == g, "full"] == g).mean() * 100
                                           if (s["group"] == g).any() else np.nan for g in GROUPS}}
        log_table(pd.DataFrame(rows).T, "A3_by_decade")
    finally:
        with open(os.path.join(OUT_DIR, "round2_A3_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved report to {OUT_DIR}")


if __name__ == "__main__":
    main()