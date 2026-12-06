#!/usr/bin/env python3
"""
Paper 4a -- RQ3 checks (8.11.2026).

CHECK 1  PERSISTENCE BEYOND THE MEASURE
  The lifecycle trajectory is cumulative and smoothed and starts at r(0), so r(0) is
  built into every later point. Here intensity is recomputed in windows of dyad age that
  do not overlap year 0 (ages 1-4, 5-9, 10-14):
      r_win = w_ij(window) / sqrt(W_i(window) * W_j(window))
  and compared with the cumulative intensity at the end of the same window. Questions:
  does r(0) predict the later, non-overlapping intensity, and does it predict it better
  than the characteristics known before the collaboration?
  A dyad enters a window only if the window ends by its end year (data cutoff 2025, or
  the last year of a retired partner, retired = no output in 2023-2025).

CHECK 2  WHAT r(0) IS MADE OF
  Exact identity (N0 = joint works in year t0, cbar0 = w(t0) / N0, i.e. the mean
  weight 1/(n-1), which reflects the team size of the first-year joint works):
      log10 r(0) = log10 N0 + log10 cbar0 - 1/2 log10 W_sen(<=t0) - 1/2 log10 W_jun(<=t0)
  Cluster means of the four terms and their shares of the HD-LS, MR-LS and HD-MR
  differences; descriptives of the first year; composition of each cluster
  (P(profile | cluster)); CS orientation and team size.
  Then the prediction of the cluster (same split and selection rule as Table 1) with a
  "first-year layer": N0, cbar0 and each partner's output in year t0.

CHECK 3  WHY THE YEAR OF FORMATION ADDS SO MUCH
  McFadden increment of the year with the characteristics as cohort percentiles (as in
  Table 1) and with the same characteristics as raw (log) values.

Put this file in 4a\\Decision_Tree (next to the folder rq3_tree\\) and press Run.
Inputs, found automatically in the project (if a search fails, paste the full path in
the matching line under CONFIGURATION):
  rq3_tree\\rq3_features.csv
  dyad_events\\dyad_events      (a_idx, b_idx, year, contrib; one row per joint work)
  node_events_final             (node_idx, year, contrib; corrected output)
No Neo4j. Runs in about 15-40 minutes (reading the event tables, the multinomial
logistic regressions, and the gradient-boosting models of check 1).

Output (folder rq3_checks\\ next to this script):
  rq3_checks_report.txt        <- send this
  K1_persistence_bands.png     <- send this
  K2_r0_decomposition.png      <- send this
  K3_window_r2.png             <- send this
  K4_cluster_models.png        <- send this
  *.csv                        the tables behind the report and the figures
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2, spearmanr
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (balanced_accuracy_score, f1_score, recall_score, precision_score,
                             log_loss, r2_score)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ======================================================================
# CONFIGURATION
# ======================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations"
FEATURES_CSV = r""      # rq3_tree\rq3_features.csv; empty = search the project
DYAD_EVENTS_DIR = r""   # the folder dyad_events\dyad_events; empty = search the project
NODE_EVENTS_DIR = r""   # the folder node_events_final; empty = search the project
OUT_DIR = os.path.join(SCRIPT_DIR, "rq3_checks")

Y_MAX = 2025
RETIRE_GAP = 3                       # retired: no output in the last 3 years up to Y_MAX
WINDOWS = [(1, 4), (5, 9), (10, 14)] # dyad ages; none of them includes year 0
BANDS = (0.016, 0.106)               # the two thresholds of tree A
KEY = 10 ** 7
RANDOM_STATE = 42
DEPTHS = [2, 3, 4, 5]
LEAF_FRACS = [0.005, 0.01, 0.02]
TOL = 0.01
GROUPS = ["LS", "MR", "HD"]
COLORS = {"LS": "#1f77b4", "MR": "#ff7f0e", "HD": "#d62728"}
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules"}

# Feature lists in the same order as rq3_tree.py / rq3_models.py
PCT = ["sen_W_pct", "jun_W_pct", "sen_pubs_pct", "jun_pubs_pct", "sen_age_pct", "jun_age_pct",
       "sen_team_pct", "jun_team_pct"]
STATIC = ["sen_solo", "jun_solo", "sen_cs", "jun_cs", "sen_depth", "jun_depth"]
REL = ["log_W_ratio", "log_pub_ratio", "age_gap", "cs_gap", "newcomer", "both_newcomers"]
CH = PCT + STATIC + REL
P_SET = ["sen_W_pct", "jun_W_pct", "log_W_ratio", "newcomer", "both_newcomers"]
RAW_OF_PCT = {"sen_W_pct": "sen_W", "jun_W_pct": "jun_W", "sen_pubs_pct": "sen_pubs",
              "jun_pubs_pct": "jun_pubs", "sen_age_pct": "sen_age", "jun_age_pct": "jun_age",
              "sen_team_pct": "sen_team", "jun_team_pct": "jun_team"}

TERMS = ["T_N0", "T_c0", "T_sen", "T_jun"]
TERM_LABEL = {"T_N0": "joint works in t0\n(log10 N0)",
              "T_c0": "team size of joint works\n(log10 mean 1/(n-1))",
              "T_sen": "senior output to t0\n(-1/2 log10 W_sen)",
              "T_jun": "junior output to t0\n(-1/2 log10 W_jun)",
              "L": "log10 r(0)\n(total)"}
FY = ["logN0", "logc0", "log_Wsen_y0", "log_Wjun_y0"]

CLUSTER_SETS = {
    "CHY": CH + ["year"],
    "R0": ["log10_r0"],
    "R0_CHY": CH + ["year", "log10_r0"],
    "TERMS": TERMS,
    "FY": FY,
    "CHY_FY": CH + ["year"] + FY,
    "R0_CHY_FY": CH + ["year", "log10_r0"] + FY,
}
CLUSTER_DESC = {
    "CHY": "characteristics + year (Table 1, row 3)",
    "R0": "r(0) only (Table 1, row 4)",
    "R0_CHY": "r(0) + characteristics + year (Table 1, row 6)",
    "TERMS": "the four terms of log10 r(0), free weights",
    "FY": "first-year layer only (N0, cbar0, output in t0)",
    "CHY_FY": "characteristics + year + first-year layer",
    "R0_CHY_FY": "r(0) + characteristics + year + first-year layer",
}
# Table 1 values (tree, logistic, McFadden) for the reproduction check
REPORTED = {"CHY": (0.697, 0.747, 0.423), "R0": (0.851, 0.851, 0.620),
            "R0_CHY": (0.851, 0.860, 0.637)}
LR_PAIRS = [("CHY_FY", "CHY"), ("R0_CHY_FY", "R0_CHY"), ("TERMS", "R0")]
WINDOW_SETS = {
    "R0": ["log10_r0"],
    "P": P_SET,
    "CHY": CH + ["year"],
    "CHY_FY": CH + ["year"] + FY,
    "R0_CHY": CH + ["year", "log10_r0"],
}
WINDOW_DESC = {"R0": "r(0)", "P": "prior output", "CHY": "characteristics + year",
               "CHY_FY": "char. + year + first year", "R0_CHY": "r(0) + char. + year"}
COEF_FEATURES = ["sen_W_pct", "jun_W_pct", "sen_cs", "jun_cs", "sen_team_pct", "jun_team_pct",
                 "newcomer", "year"] + FY

pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)
REP = []


# ======================================================================
# Report helpers
# ======================================================================
def log(*lines):
    for line in lines:
        print(line, flush=True)
        REP.append(str(line))


def header(t):
    log("", "=" * 90, t, "=" * 90)


def log_table(df, name, digits=3):
    df.to_csv(os.path.join(OUT_DIR, f"{name}.csv"))
    log(f"[{name}]")
    log(df.round(digits).to_string())


def save_report():
    with open(os.path.join(OUT_DIR, "rq3_checks_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(REP) + "\n")


# ======================================================================
# Finding and reading the inputs
# ======================================================================
def project_root():
    if PROJECT_ROOT and os.path.isdir(PROJECT_ROOT):
        return PROJECT_ROOT
    return os.path.dirname(os.path.dirname(SCRIPT_DIR))


def walk_dirs(root):
    for d, subdirs, files in os.walk(root):
        subdirs[:] = [s for s in subdirs if s not in SKIP_DIRS and not s.startswith(".")]
        yield d, files


def find_file(name, preset):
    if preset:
        if not os.path.isfile(preset):
            raise SystemExit(f"not found: {preset}")
        return preset
    local = os.path.join(SCRIPT_DIR, "rq3_tree", name)
    if os.path.isfile(local):
        return local
    hits = [os.path.join(d, name) for d, files in walk_dirs(project_root()) if name in files]
    if not hits:
        raise SystemExit(f"{name} not found under {project_root()}. Paste its full path in "
                         f"FEATURES_CSV at the top of this file.")
    hits.sort(key=os.path.getmtime, reverse=True)
    if len(hits) > 1:
        log(f"several copies of {name}; using the most recent:", *[f"   {h}" for h in hits])
    return hits[0]


def table_files(d):
    names = sorted(os.listdir(d))
    pq = [os.path.join(d, f) for f in names if f.endswith(".parquet")]
    if pq:
        return "parquet", pq
    cs = [os.path.join(d, f) for f in names if f.endswith(".csv")]
    if cs:
        return "csv", cs
    return None, []


def columns_of(d):
    kind, files = table_files(d)
    if kind == "parquet":
        import pyarrow.parquet as pq
        return list(pq.read_schema(files[0]).names)
    if kind == "csv":
        return list(pd.read_csv(files[0], nrows=0).columns)
    return []


def read_table(d, cols):
    kind, files = table_files(d)
    if kind == "parquet":
        return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    return pd.concat([pd.read_csv(f, usecols=cols) for f in files], ignore_index=True)


def find_table_dir(name, required, preset, var):
    if preset:
        if not os.path.isdir(preset):
            raise SystemExit(f"not found: {preset}")
        return preset
    hits = []
    for d, _ in walk_dirs(project_root()):
        if os.path.basename(d) != name:
            continue
        kind, files = table_files(d)
        if kind is None:
            continue
        try:
            cols = columns_of(d)
        except Exception:
            continue
        if all(c in cols for c in required):
            hits.append((max(os.path.getmtime(f) for f in files), d))
    if not hits:
        raise SystemExit(f"no folder named '{name}' with columns {required} under "
                         f"{project_root()}. Paste its full path in {var} at the top of this file.")
    hits.sort(reverse=True)
    if len(hits) > 1:
        log(f"several folders named {name}; using the most recent:", *[f"   {h[1]}" for h in hits])
    return hits[0][1]


# ======================================================================
# Cumulative output per researcher
# ======================================================================
def cum_table(ne):
    agg = ne.groupby(["node_idx", "year"], as_index=False)["contrib"].sum()
    agg = agg.sort_values(["node_idx", "year"]).reset_index(drop=True)
    agg["cum"] = agg.groupby("node_idx")["contrib"].cumsum()
    return agg


def cum_at(agg, node, year):
    """Cumulative corrected output of each node up to and including the given year."""
    q = pd.DataFrame({"node_idx": np.asarray(node, dtype="int64"),
                      "year": np.asarray(year, dtype="int64"),
                      "qid": np.arange(len(node))})
    q = q.sort_values("year", kind="mergesort")
    r = agg[["node_idx", "year", "cum"]].sort_values("year", kind="mergesort")
    m = pd.merge_asof(q, r, on="year", by="node_idx", direction="backward")
    out = np.zeros(len(q))
    out[m["qid"].to_numpy()] = m["cum"].fillna(0.0).to_numpy()
    return out


# ======================================================================
# Models
# ======================================================================
def tree_model(depth, leaf):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight="balanced",
                                  random_state=RANDOM_STATE)


def logit_model(weighted):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1e6, max_iter=10000,
                                            class_weight="balanced" if weighted else None))


def select_tree(X, y, inner):
    """Grouped 5-fold CV on the training set; the shallowest tree within TOL of the best."""
    rows = []
    n = len(y)
    for d in DEPTHS:
        for lf in LEAF_FRACS:
            leaf = max(1, int(round(lf * n)))
            sc = []
            for a, b in inner:
                m = tree_model(d, leaf).fit(X[a], y[a])
                sc.append(balanced_accuracy_score(y[b], m.predict(X[b])))
            rows.append({"depth": d, "leaf_frac": lf, "leaf": leaf,
                         "cv_mean": np.mean(sc), "cv_sd": np.std(sc)})
    cv = pd.DataFrame(rows)
    best = cv["cv_mean"].max()
    cand = cv[cv["cv_mean"] >= best - TOL].sort_values(["depth", "cv_mean"], ascending=[True, False])
    return cand.iloc[0], cv


def class_metrics(ytrue, ypred):
    rec = recall_score(ytrue, ypred, labels=GROUPS, average=None, zero_division=0)
    prec = precision_score(ytrue, ypred, labels=GROUPS, average=None, zero_division=0)
    out = {"bal_acc": balanced_accuracy_score(ytrue, ypred),
           "macro_f1": f1_score(ytrue, ypred, labels=GROUPS, average="macro", zero_division=0)}
    for c, r, p in zip(GROUPS, rec, prec):
        out[f"recall_{c}"] = r
        out[f"precision_{c}"] = p
    return out


def null_ll(y):
    _, counts = np.unique(y, return_counts=True)
    return float(np.sum(counts * np.log(counts / counts.sum())))


def fit_ll(X, y):
    m = logit_model(False).fit(X, y)
    p = m.predict_proba(X)
    return -log_loss(y, p, labels=m.classes_, normalize=False), m


def contrasts(model, cols):
    lr = model[-1]
    cl = list(lr.classes_)
    C = lr.coef_
    return pd.DataFrame({"HD vs LS": C[cl.index("HD")] - C[cl.index("LS")],
                         "MR vs LS": C[cl.index("MR")] - C[cl.index("LS")]}, index=cols)


def group_folds(groups, k=5):
    u = np.unique(groups)
    perm = np.random.default_rng(RANDOM_STATE).permutation(len(u))
    fold_of = pd.Series(np.arange(len(u)) % k, index=u[perm])
    return pd.Series(groups).map(fold_of).to_numpy()


def band_r0(r):
    lo, hi = BANDS
    return np.where(r <= lo, f"<= {lo}", np.where(r <= hi, f"{lo}-{hi}", f"> {hi}"))


def band_win(r):
    return np.where(r <= 0, "no joint work", band_r0(r))


R0_BANDS = [f"<= {BANDS[0]}", f"{BANDS[0]}-{BANDS[1]}", f"> {BANDS[1]}"]
WIN_BANDS = ["no joint work"] + R0_BANDS


def rho(a, b):
    return float(spearmanr(a, b)[0])


# ======================================================================
# Main
# ======================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()

    # ------------------------------------------------------------------
    header("0. INPUTS")
    fpath = find_file("rq3_features.csv", FEATURES_CSV)
    log(f"features: {fpath}")
    F = pd.read_csv(fpath)
    need = ["cluster", "sen_node", "jun_node", "year", "log10_r0"] + CH
    missing = [c for c in need if c not in F.columns]
    if missing:
        raise SystemExit(f"missing columns in rq3_features.csv: {missing}")
    F["cluster"] = F["cluster"].astype(str)
    y = F["cluster"].to_numpy()
    g = F["sen_node"].to_numpy()
    n = len(F)
    log(f"dyads: {n:,}; cluster shares (%): " +
        ", ".join(f"{c} {np.mean(y == c) * 100:.2f}" for c in GROUPS))
    pct_scale = 100.0 if F[PCT].max().max() <= 1.0001 else 1.0
    log(f"percentile columns are on a 0-{100 if pct_scale == 1 else 1} scale")

    dyad_dir = find_table_dir("dyad_events", ["a_idx", "b_idx", "year", "contrib"],
                              DYAD_EVENTS_DIR, "DYAD_EVENTS_DIR")
    node_dir = find_table_dir("node_events_final", ["node_idx", "year", "contrib"],
                              NODE_EVENTS_DIR, "NODE_EVENTS_DIR")
    log(f"dyad events: {dyad_dir}", f"node events: {node_dir}")

    sen = F["sen_node"].to_numpy(dtype="int64")
    jun = F["jun_node"].to_numpy(dtype="int64")
    t0 = F["year"].to_numpy(dtype="int64")
    F["kk"] = np.minimum(sen, jun) * KEY + np.maximum(sen, jun)
    if F["kk"].duplicated().any():
        log(f"WARNING: {int(F['kk'].duplicated().sum())} duplicated dyads in the features file")

    ecols = columns_of(dyad_dir)
    use_work = "work_id" in ecols
    print("Loading dyad events ...", flush=True)
    ev = read_table(dyad_dir, ["a_idx", "b_idx", "year", "contrib"] + (["work_id"] if use_work else []))
    n_ev_all = len(ev)
    a = ev["a_idx"].to_numpy(dtype="int64")
    b = ev["b_idx"].to_numpy(dtype="int64")
    ev["kk"] = np.minimum(a, b) * KEY + np.maximum(a, b)
    ev = ev.loc[ev["kk"].isin(F["kk"].to_numpy()),
                ["kk", "year", "contrib"] + (["work_id"] if use_work else [])].copy()
    del a, b
    ev["year"] = ev["year"].astype("int64")
    ev["t0"] = ev["kk"].map(F.drop_duplicates("kk").set_index("kk")["year"]).astype("int64")
    ev["age"] = ev["year"] - ev["t0"]
    log(f"dyad event rows: {n_ev_all:,} in total, {len(ev):,} for the sample dyads")
    over1 = float((ev["contrib"] > 1 + 1e-9).mean())
    per_work = over1 == 0
    log(f"rows with weight > 1: {over1 * 100:.2f}% -> "
        + ("one row per joint work (N0 = rows in t0)" if per_work else
           "WARNING: rows look aggregated; N0 and the team size of check 2 are then not "
           "meaningful (the identity still holds, with cbar0 = w0 / rows)"))
    if use_work:
        log("a work_id column exists: N0 = distinct joint works in t0")
    first = ev.groupby("kk")["year"].min()
    log(f"year of formation in the features = first joint year in the events: "
        f"{np.mean(F['kk'].map(first).to_numpy() == t0) * 100:.2f}% of dyads; "
        f"event rows before the year of formation: {int((ev['age'] < 0).sum()):,}")

    print("Loading node events ...", flush=True)
    nodes = np.unique(np.concatenate([sen, jun]))
    ne = read_table(node_dir, ["node_idx", "year", "contrib"])
    ne["node_idx"] = ne["node_idx"].astype("int64")
    ne["year"] = ne["year"].astype("int64")
    ne = ne[ne["node_idx"].isin(nodes) & (ne["contrib"] > 0) & (ne["year"] <= Y_MAX)]
    agg = cum_table(ne)
    del ne
    log(f"researchers in the sample: {len(nodes):,}; with output rows: {agg['node_idx'].nunique():,}")
    last = agg.groupby("node_idx")["year"].max()
    l_s = pd.Series(sen).map(last).to_numpy(dtype=float)
    l_j = pd.Series(jun).map(last).to_numpy(dtype=float)
    end = np.full(n, float(Y_MAX))
    ret_s = l_s <= Y_MAX - RETIRE_GAP
    ret_j = l_j <= Y_MAX - RETIRE_GAP
    end = np.where(ret_s, np.minimum(end, l_s), end)
    end = np.where(ret_j, np.minimum(end, l_j), end)
    F["end_year"] = end.astype("int64")
    log(f"dyads ending with a partner's retirement: {np.mean(ret_s | ret_j) * 100:.1f}%; "
        f"median observed length (end - t0 + 1): {np.median(end - t0 + 1):.0f} years")
    save_report()

    # ------------------------------------------------------------------
    header("1. CHECK 2a: r(0) RECOMPUTED, FIRST-YEAR COMPONENTS AND DECOMPOSITION")
    y0 = ev[ev["age"] == 0]
    w0 = F["kk"].map(y0.groupby("kk")["contrib"].sum()).fillna(0.0).to_numpy()
    if use_work:
        N0 = F["kk"].map(y0.groupby("kk")["work_id"].nunique()).fillna(0).to_numpy(dtype=float)
    else:
        N0 = F["kk"].map(y0.groupby("kk").size()).fillna(0).to_numpy(dtype=float)
    team = 1.0 + 1.0 / y0["contrib"]
    F["mean_n0"] = F["kk"].map(team.groupby(y0["kk"]).mean()).to_numpy()
    F["share_two0"] = F["kk"].map((y0["contrib"] >= 0.999).groupby(y0["kk"]).mean()).to_numpy()
    Ws_t0 = cum_at(agg, sen, t0)
    Wj_t0 = cum_at(agg, jun, t0)
    Ws_p = cum_at(agg, sen, t0 - 1)
    Wj_p = cum_at(agg, jun, t0 - 1)
    valid = (w0 > 0) & (N0 > 0) & (Ws_t0 > 0) & (Wj_t0 > 0)
    log(f"dyads with a valid first year (w0, N0, W_sen, W_jun > 0): {valid.sum():,} of {n:,}")
    r0_re = np.where(valid, w0 / np.sqrt(np.where(valid, Ws_t0 * Wj_t0, 1.0)), np.nan)
    r0_st = 10.0 ** F["log10_r0"].to_numpy()
    rel = np.abs(r0_re - r0_st) / r0_st
    log(f"r(0) recomputed vs stored: identical (rel. diff < 1e-6) for "
        f"{np.nanmean(rel < 1e-6) * 100:.2f}% of dyads; median rel. diff {np.nanmedian(rel):.1e}")
    if "sen_W" in F.columns:
        d_s = np.abs(Ws_p - F["sen_W"].to_numpy()) / np.maximum(F["sen_W"].to_numpy(), 1e-9)
        log(f"prior output W(<t0) vs sen_W in the features: identical (rel. diff < 1e-6) for "
            f"{np.mean((d_s < 1e-6) | ((Ws_p == 0) & (F['sen_W'].to_numpy() == 0))) * 100:.2f}% of dyads")

    with np.errstate(divide="ignore", invalid="ignore"):
        F["T_N0"] = np.where(valid, np.log10(N0), np.nan)
        F["T_c0"] = np.where(valid, np.log10(w0 / np.where(N0 > 0, N0, 1.0)), np.nan)
        F["T_sen"] = np.where(valid, -0.5 * np.log10(Ws_t0), np.nan)
        F["T_jun"] = np.where(valid, -0.5 * np.log10(Wj_t0), np.nan)
    F["L"] = F[TERMS].sum(axis=1, min_count=4)
    log(f"identity check: max |sum of terms - log10 r(0) recomputed| = "
        f"{np.nanmax(np.abs(F['L'].to_numpy() - np.log10(r0_re))):.1e}; "
        f"vs stored: {np.nanmax(np.abs(F['L'].to_numpy() - F['log10_r0'].to_numpy())):.1e}")
    F["logN0"] = F["T_N0"]
    F["logc0"] = F["T_c0"]
    F["log_Wsen_y0"] = np.log10(1.0 + np.maximum(Ws_t0 - Ws_p, 0.0))
    F["log_Wjun_y0"] = np.log10(1.0 + np.maximum(Wj_t0 - Wj_p, 0.0))
    F["N0"] = N0
    F["Wsen_prior"], F["Wsen_y0"] = Ws_p, Ws_t0 - Ws_p
    F["Wjun_prior"], F["Wjun_y0"] = Wj_p, Wj_t0 - Wj_p
    F["r0"] = r0_st

    D = F[valid]
    desc = pd.DataFrame({c: {
        "dyads": int((D["cluster"] == c).sum()),
        "median r(0)": D.loc[D["cluster"] == c, "r0"].median(),
        "median joint works in t0 (N0)": D.loc[D["cluster"] == c, "N0"].median(),
        "share with N0 >= 2 (%)": (D.loc[D["cluster"] == c, "N0"] >= 2).mean() * 100,
        "median mean team size in t0": D.loc[D["cluster"] == c, "mean_n0"].median(),
        "mean share of two-author joint works in t0 (%)":
            D.loc[D["cluster"] == c, "share_two0"].mean() * 100,
        "median senior output before t0": D.loc[D["cluster"] == c, "Wsen_prior"].median(),
        "median senior output in t0": D.loc[D["cluster"] == c, "Wsen_y0"].median(),
        "median junior output before t0": D.loc[D["cluster"] == c, "Wjun_prior"].median(),
        "median junior output in t0": D.loc[D["cluster"] == c, "Wjun_y0"].median(),
        "median share of junior W(<=t0) from t0 (%)":
            (D.loc[D["cluster"] == c, "Wjun_y0"] /
             (D.loc[D["cluster"] == c, "Wjun_prior"] + D.loc[D["cluster"] == c, "Wjun_y0"])).median() * 100,
    } for c in GROUPS})
    log("")
    log_table(desc, "first_year_by_cluster", 3)

    means = D.groupby("cluster")[TERMS + ["L"]].mean().reindex(GROUPS)
    top = D[D["r0"] > BANDS[1]]
    mtop = top.groupby("cluster")[TERMS + ["L"]].mean()
    comps = {"HD - LS": means.loc["HD"] - means.loc["LS"],
             "MR - LS": means.loc["MR"] - means.loc["LS"],
             "HD - MR": means.loc["HD"] - means.loc["MR"]}
    if {"HD", "MR"} <= set(mtop.index):
        comps[f"HD - MR, r(0) > {BANDS[1]}"] = mtop.loc["HD"] - mtop.loc["MR"]
    diff = pd.DataFrame(comps).T
    share = diff[TERMS].div(diff["L"], axis=0) * 100
    log("")
    log("Mean of each term by cluster (log10 units; the four terms sum to log10 r(0)):")
    log_table(means, "decomposition_means", 3)
    log("")
    log("Differences between clusters (log10 units), and each term's share of the difference (%):")
    log_table(diff, "decomposition_differences", 3)
    log_table(share, "decomposition_shares", 1)
    vs = pd.DataFrame({
        "all dyads": [np.cov(D[t], D["L"])[0, 1] / D["L"].var() * 100 for t in TERMS],
        f"r(0) > {BANDS[1]}": [np.cov(top[t], top["L"])[0, 1] / top["L"].var() * 100 for t in TERMS],
    }, index=TERMS)
    log("")
    log("Share of the variance of log10 r(0) carried by each term, cov(term, total) / var(total) (%):")
    log_table(vs, "decomposition_variance_shares", 1)

    comp = pd.DataFrame({c: {
        "dyads": int((F["cluster"] == c).sum()),
        "junior newcomer (%)": F.loc[F["cluster"] == c, "newcomer"].mean() * 100,
        "both newcomers (%)": F.loc[F["cluster"] == c, "both_newcomers"].mean() * 100,
        "junior in bottom cohort decile (%)":
            (F.loc[F["cluster"] == c, "jun_W_pct"] * pct_scale < 10).mean() * 100,
        "senior below cohort median (%)":
            (F.loc[F["cluster"] == c, "sen_W_pct"] * pct_scale < 50).mean() * 100,
        "senior in bottom cohort quartile (%)":
            (F.loc[F["cluster"] == c, "sen_W_pct"] * pct_scale < 25).mean() * 100,
        "both below cohort median (%)":
            ((F.loc[F["cluster"] == c, "sen_W_pct"] * pct_scale < 50) &
             (F.loc[F["cluster"] == c, "jun_W_pct"] * pct_scale < 50)).mean() * 100,
    } for c in GROUPS})
    log("")
    log("Composition of each cluster, P(profile | cluster) (the heatmap shows P(cluster | profile)):")
    log_table(comp, "composition_by_cluster", 1)

    D = D.copy()
    D["cs_mean"] = (D["sen_cs"] + D["jun_cs"]) / 2
    D["cs_q"] = pd.qcut(D["cs_mean"].rank(method="first"), 4, labels=["Q1 (least CS)", "Q2", "Q3", "Q4 (most CS)"])
    cs_tab = D.groupby("cs_q", observed=True).agg(
        dyads=("cluster", "size"),
        cs_mean=("cs_mean", "mean"),
        median_team_t0=("mean_n0", "median"),
        two_author_share=("share_two0", "mean"),
        HD_pct=("cluster", lambda s: (s == "HD").mean() * 100),
        MR_pct=("cluster", lambda s: (s == "MR").mean() * 100))
    log("")
    log("CS orientation (quartiles of the partners' mean CS-relevance score) and team size in t0:")
    log_table(cs_tab, "cs_and_team", 2)
    D["team_bin"] = np.where(D["mean_n0"] <= 3, "team <= 3", "team > 3")
    hd_ct = (D.assign(HD=(D["cluster"] == "HD") * 100.0)
             .pivot_table(index="cs_q", columns="team_bin", values="HD", aggfunc="mean", observed=True))
    n_ct = D.pivot_table(index="cs_q", columns="team_bin", values="r0", aggfunc="size", observed=True)
    log("HD share (%) by CS quartile and mean team size of the first-year joint works:")
    log_table(hd_ct, "hd_share_cs_by_team", 2)
    log_table(n_ct, "dyads_cs_by_team", 0)
    save_report()

    # ------------------------------------------------------------------
    header("2. CHECK 2b: PREDICTING THE CLUSTER WITH A FIRST-YEAR LAYER (same split as Table 1)")
    tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
                  .split(np.zeros(n), y, g))
    inner = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
                 .split(np.zeros(len(tr)), y[tr], g[tr]))
    log(f"train {len(tr):,}, test {len(te):,}; seniors in both: {len(set(g[tr]) & set(g[te]))}")
    all_cols = sorted({c for cols in CLUSTER_SETS.values() for c in cols})
    na = F[all_cols].isna().sum()
    na = na[na > 0]
    if len(na):
        log("missing values (trees: kept as missing; logistic: filled with the median): " +
            ", ".join(f"{k} {v:,}" for k, v in na.items()))
    FL = F[all_cols].fillna(F[all_cols].median())
    LL0 = null_ll(y)
    res, fitted, test_pred = [], {}, {}
    for name, cols in CLUSTER_SETS.items():
        t1 = time.time()
        X = F[cols].to_numpy(dtype=float)
        XL = FL[cols].to_numpy(dtype=float)
        best, _ = select_tree(X[tr], y[tr], inner)
        tree = tree_model(int(best["depth"]), int(best["leaf"])).fit(X[tr], y[tr])
        mt = class_metrics(y[te], tree.predict(X[te]))
        lw = logit_model(True).fit(XL[tr], y[tr])
        ml = class_metrics(y[te], lw.predict(XL[te]))
        ll, lu = fit_ll(XL, y)
        fitted[name] = (tree, lu, ll)
        test_pred[name] = tree.predict(X[te])
        row = {"set": name, "predictors": len(cols), "tree_depth": int(best["depth"]),
               "tree_leaves": tree.get_n_leaves(), "tree_cv": best["cv_mean"],
               "tree_bal_acc": mt["bal_acc"], "tree_macro_f1": mt["macro_f1"],
               "logit_bal_acc": ml["bal_acc"], "logit_macro_f1": ml["macro_f1"],
               "McFadden": 1 - ll / LL0, "LL": ll}
        for c in GROUPS:
            row[f"logit_recall_{c}"] = ml[f"recall_{c}"]
        for c in GROUPS:
            row[f"tree_precision_{c}"] = mt[f"precision_{c}"]
        res.append(row)
        print(f"  {name}: tree {mt['bal_acc']:.3f}, logistic {ml['bal_acc']:.3f}, "
              f"McFadden {1 - ll / LL0:.3f} ({time.time() - t1:.0f}s)", flush=True)
    R = pd.DataFrame(res).set_index("set")
    log("")
    for k, v in CLUSTER_DESC.items():
        log(f"  {k:10s} {v}")
    log_table(R.drop(columns=["LL"]), "cluster_models", 3)

    log("")
    log("Reproduction of Table 1 (tree / logistic / McFadden; tolerance 0.005):")
    for k, (rt, rl, rm) in REPORTED.items():
        got = (R.loc[k, "tree_bal_acc"], R.loc[k, "logit_bal_acc"], R.loc[k, "McFadden"])
        ok = all(abs(x - z) <= 0.005 for x, z in zip(got, (rt, rl, rm)))
        log(f"  {k:7s} reported {rt:.3f} / {rl:.3f} / {rm:.3f}; now {got[0]:.3f} / {got[1]:.3f} / "
            f"{got[2]:.3f}  -> {'OK' if ok else 'DIFFERS: check the settings against rq3_models.py'}")

    log("")
    log("Tree A (R0) on the test set, per cluster: recall and precision")
    log("  " + ", ".join(f"{c}: recall {recall_score(y[te], test_pred['R0'], labels=[c], average=None)[0]:.3f}, "
                         f"precision {R.loc['R0', f'tree_precision_{c}']:.3f}" for c in GROUPS) +
        f"; macro-F1 {R.loc['R0', 'tree_macro_f1']:.3f}")

    lr_rows = []
    for big, small in LR_PAIRS:
        stat = 2 * (R.loc[big, "LL"] - R.loc[small, "LL"])
        df = (len(CLUSTER_SETS[big]) - len(CLUSTER_SETS[small])) * (len(GROUPS) - 1)
        lr_rows.append({"model": big, "vs": small, "chi2": stat, "df": df, "p": chi2.sf(stat, df),
                        "delta_McFadden": R.loc[big, "McFadden"] - R.loc[small, "McFadden"]})
    log("")
    log("Likelihood-ratio tests (unweighted, full sample; p-values optimistic, shared partners):")
    log_table(pd.DataFrame(lr_rows), "cluster_lr_tests", 4)

    imp = permutation_importance(fitted["CHY_FY"][0], F[CLUSTER_SETS["CHY_FY"]].to_numpy(dtype=float)[te],
                                 y[te], scoring="balanced_accuracy", n_repeats=5,
                                 random_state=RANDOM_STATE)
    imp_df = (pd.DataFrame({"importance": imp.importances_mean, "sd": imp.importances_std},
                           index=CLUSTER_SETS["CHY_FY"])
              .sort_values("importance", ascending=False).head(12))
    log("")
    log("Permutation importance in the CHY_FY tree (test set, balanced accuracy, top 12):")
    log_table(imp_df, "importance_CHY_FY", 3)

    coef = pd.concat({k: contrasts(fitted[k][1], CLUSTER_SETS[k]).reindex(COEF_FEATURES)
                      for k in ["CHY", "CHY_FY"]}, axis=1)
    log("")
    log("Standardized coefficients of the unweighted logistic regressions (log-odds per SD, "
        "relative to LS): does the effect of CS shrink once team size in t0 is known?")
    log_table(coef, "coefficients_CHY_vs_CHY_FY", 3)
    save_report()

    # ------------------------------------------------------------------
    header("3. CHECK 3: THE YEAR OF FORMATION WITH PERCENTILES AND WITH RAW VALUES")
    raw_cols = [RAW_OF_PCT[c] for c in PCT]
    if all(c in F.columns for c in raw_cols):
        RAW = pd.DataFrame({f"log_{c}": np.log10(1.0 + F[c].astype(float).clip(lower=0))
                            for c in raw_cols})
        CH_RAW = list(RAW.columns) + STATIC + REL
        G = pd.concat([RAW, F[STATIC + REL + ["year"]]], axis=1)
        G = G.fillna(G.median())
        ll_ch, _ = fit_ll(FL[CH].to_numpy(dtype=float), y)
        ll_chy = R.loc["CHY", "LL"]
        ll_raw, _ = fit_ll(G[CH_RAW].to_numpy(dtype=float), y)
        ll_rawy, _ = fit_ll(G[CH_RAW + ["year"]].to_numpy(dtype=float), y)
        yr = pd.DataFrame({
            "without year": [1 - ll_ch / LL0, 1 - ll_raw / LL0],
            "with year": [1 - ll_chy / LL0, 1 - ll_rawy / LL0],
        }, index=["percentiles within cohort (Table 1)", "raw values (log10(1 + x))"])
        yr["year adds"] = yr["with year"] - yr["without year"]
        yr["LR chi2 of the year (df 2)"] = [2 * (ll_chy - ll_ch), 2 * (ll_rawy - ll_raw)]
        log("McFadden pseudo-R2, unweighted multinomial logistic regressions on all dyads:")
        log_table(yr, "year_check", 3)
    else:
        log(f"raw columns missing ({[c for c in raw_cols if c not in F.columns]}); check 3 skipped")
    save_report()

    # ------------------------------------------------------------------
    header("4. CHECK 1: PERSISTENCE BEYOND THE MEASURE (windows that do not include year 0)")
    log("r_win = joint weight in the window / sqrt(senior output in the window x junior output in")
    log("the window); r_cum = the cumulative intensity at the end of the window (as in the")
    log("trajectory). Dyads enter a window only if it ends by their end year. Predictive R2: target")
    log("= rank of r_win (ties averaged), 5-fold CV grouped by the senior partner, out of sample.")
    folds_all = group_folds(g)
    summ, trans_all, r2_rows, keep = [], {}, [], []
    for a1, a2 in WINDOWS:
        wname = f"ages {a1}-{a2}"
        el = (t0 + a2) <= F["end_year"].to_numpy()
        idx = np.where(el & valid)[0]
        Dw = F.iloc[idx].copy()
        evw = ev[(ev["age"] >= a1) & (ev["age"] <= a2)]
        evc = ev[ev["age"] <= a2]
        w_win = Dw["kk"].map(evw.groupby("kk")["contrib"].sum()).fillna(0.0).to_numpy()
        w_cum = Dw["kk"].map(evc.groupby("kk")["contrib"].sum()).fillna(0.0).to_numpy()
        s_n = Dw["sen_node"].to_numpy(dtype="int64")
        j_n = Dw["jun_node"].to_numpy(dtype="int64")
        tt = Dw["year"].to_numpy(dtype="int64")
        Cs_hi, Cs_lo = cum_at(agg, s_n, tt + a2), cum_at(agg, s_n, tt + a1 - 1)
        Cj_hi, Cj_lo = cum_at(agg, j_n, tt + a2), cum_at(agg, j_n, tt + a1 - 1)
        Ws_w, Wj_w = Cs_hi - Cs_lo, Cj_hi - Cj_lo
        ok = (Ws_w > 1e-9) & (Wj_w > 1e-9)
        n_noout = int((~ok).sum())
        r_win = np.where(ok, w_win / np.sqrt(np.where(ok, Ws_w * Wj_w, 1.0)), np.nan)
        n_over = int(np.nansum(r_win > 1))
        r_win = np.clip(r_win, 0, 1)
        r_cum = w_cum / np.sqrt(Cs_hi * Cj_hi)
        Dw["r_win"], Dw["r_cum"] = r_win, r_cum
        Dw = Dw[ok].copy()
        if len(Dw) < 200:
            log(f"{wname}: only {len(Dw)} dyads; skipped")
            continue
        keep.append(Dw[["kk", "cluster", "r0", "r_win", "r_cum"]].assign(window=wname))
        lr0 = np.log10(Dw["r0"].to_numpy())
        row = {"window": wname, "dyads": len(Dw),
               "excluded: a partner without output in the window": n_noout,
               "r_win capped at 1": n_over,
               "no joint work in the window (%)": (Dw["r_win"] <= 0).mean() * 100,
               "rho(r(0), r_win)": rho(lr0, Dw["r_win"]),
               "rho(r(0), r_cum)": rho(lr0, Dw["r_cum"])}
        for c in GROUPS:
            m = (Dw["cluster"] == c).to_numpy()
            row[f"rho within {c}"] = rho(lr0[m], Dw["r_win"].to_numpy()[m]) if m.sum() > 30 else np.nan
        for c in GROUPS:
            row[f"median r_win {c}"] = Dw.loc[Dw["cluster"] == c, "r_win"].median()
        summ.append(row)
        tb = pd.crosstab(band_r0(Dw["r0"].to_numpy()), band_win(Dw["r_win"].to_numpy()),
                         rownames=["r(0)"], colnames=[f"window {a1}-{a2}"], normalize="index").reindex(index=R0_BANDS, columns=WIN_BANDS).fillna(0) * 100
        tb["dyads"] = pd.Series(band_r0(Dw["r0"].to_numpy())).value_counts().reindex(R0_BANDS).to_numpy()
        trans_all[wname] = tb
        log("")
        log(f"--- {wname} ---")
        log(f"r(0) band (rows) -> band of r_win (columns), row %:")
        log_table(tb, f"transition_{a1}_{a2}", 1)
        tc = pd.crosstab(Dw["cluster"], band_win(Dw["r_win"].to_numpy()),
                         rownames=["cluster"], colnames=[f"window {a1}-{a2}"], normalize="index").reindex(index=GROUPS, columns=WIN_BANDS).fillna(0) * 100
        log("cluster (rows) -> band of r_win (columns), row %:")
        log_table(tc, f"transition_cluster_{a1}_{a2}", 1)

        target = Dw["r_win"].rank(method="average").to_numpy() / len(Dw)
        folds = folds_all[idx][ok]
        wcols = sorted({c for cols in WINDOW_SETS.values() for c in cols})
        WL = Dw[wcols].fillna(Dw[wcols].median())
        for sname, cols in WINDOW_SETS.items():
            t1 = time.time()
            for mname in ["OLS", "boosting"]:
                sc = []
                for k in range(5):
                    trn, tst = folds != k, folds == k
                    if mname == "OLS":
                        X = WL[cols].to_numpy(dtype=float)
                        m = make_pipeline(StandardScaler(), LinearRegression()).fit(X[trn], target[trn])
                    else:
                        X = Dw[cols].to_numpy(dtype=float)
                        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1,
                                                          min_samples_leaf=100, early_stopping=True,
                                                          validation_fraction=0.1, n_iter_no_change=20,
                                                          random_state=RANDOM_STATE).fit(X[trn], target[trn])
                    sc.append(r2_score(target[tst], m.predict(X[tst])))
                r2_rows.append({"window": wname, "set": sname, "model": mname,
                                "R2": np.mean(sc), "sd": np.std(sc)})
            print(f"  {wname} {sname}: {time.time() - t1:.0f}s", flush=True)
        save_report()

    S = pd.DataFrame(summ).set_index("window")
    log("")
    log("Summary of the windows:")
    log_table(S.T, "window_summary", 3)
    R2 = pd.DataFrame(r2_rows)
    R2w = R2.pivot_table(index=["set"], columns=["window", "model"], values="R2").reindex(list(WINDOW_SETS))
    R2w = R2w.reindex(columns=pd.MultiIndex.from_product(
        [list(dict.fromkeys(R2["window"])), ["OLS", "boosting"]], names=["window", "model"]))
    log("")
    for k, v in WINDOW_DESC.items():
        log(f"  {k:7s} {v}")
    log("Out-of-sample R2 for the rank of r_win:")
    log_table(R2w, "window_r2", 3)
    R2.to_csv(os.path.join(OUT_DIR, "window_r2_long.csv"), index=False)
    if keep:
        pd.concat(keep).to_csv(os.path.join(OUT_DIR, "window_intensity_per_dyad.csv"), index=False)
    save_report()

    # ------------------------------------------------------------------
    header("5. FIGURES")
    # K1: transitions
    if trans_all:
        fig, axes = plt.subplots(1, len(trans_all), figsize=(5.4 * len(trans_all), 3.9), squeeze=False)
        for ax, (wname, tb) in zip(axes[0], trans_all.items()):
            M = tb[WIN_BANDS].to_numpy()
            ax.imshow(M, cmap="Reds", vmin=0, vmax=100, aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=9,
                            color="white" if M[i, j] > 60 else "black")
            ax.set_xticks(range(len(WIN_BANDS)))
            ax.set_xticklabels(["none"] + R0_BANDS, fontsize=8)
            ax.set_yticks(range(len(R0_BANDS)))
            ax.set_yticklabels([f"{b}\n(n={int(v):,})" for b, v in zip(R0_BANDS, tb["dyads"])], fontsize=8)
            ax.set_xlabel(f"intensity at {wname} (window, not cumulative)", fontsize=9)
            ax.set_title(f"{wname}: rho = {S.loc[wname, 'rho(r(0), r_win)']:.2f} "
                         f"(cumulative {S.loc[wname, 'rho(r(0), r_cum)']:.2f})", fontsize=10)
        axes[0][0].set_ylabel("intensity in the first year, r(0)", fontsize=9)
        fig.suptitle("Persistence beyond the measure: band of r(0) -> band of the later window intensity "
                     "(row %)", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "K1_persistence_bands.png"), dpi=200)
        plt.close(fig)

    # K2: decomposition
    fig, ax = plt.subplots(figsize=(10, 4.6))
    labels = TERMS + ["L"]
    xs = np.arange(len(labels))
    rows = list(diff.index)
    wbar = 0.8 / len(rows)
    pal = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b"]
    for i, rname in enumerate(rows):
        vals = diff.loc[rname, labels].to_numpy()
        bars = ax.bar(xs + (i - (len(rows) - 1) / 2) * wbar, vals, wbar, label=rname, color=pal[i % len(pal)])
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, v + (0.02 if v >= 0 else -0.02), f"{v:.2f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([TERM_LABEL[t] for t in labels], fontsize=8)
    ax.set_ylabel("difference in mean (log10 units)")
    ax.set_title("What separates the clusters at formation: the four terms of log10 r(0)", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "K2_r0_decomposition.png"), dpi=200)
    plt.close(fig)

    # K3: window R2
    if len(R2):
        wins = list(dict.fromkeys(R2["window"]))
        fig, axes = plt.subplots(1, len(wins), figsize=(5 * len(wins), 3.8), squeeze=False, sharey=True)
        for ax, wname in zip(axes[0], wins):
            sub = R2[R2["window"] == wname]
            xs = np.arange(len(WINDOW_SETS))
            for k, (mname, col) in enumerate([("OLS", "#9ecae1"), ("boosting", "#08519c")]):
                s = sub[sub["model"] == mname].set_index("set").reindex(list(WINDOW_SETS))
                ax.bar(xs + (k - 0.5) * 0.38, s["R2"], 0.38, yerr=s["sd"], color=col, label=mname,
                       capsize=2)
                for xx, v, e in zip(xs + (k - 0.5) * 0.38, s["R2"], s["sd"]):
                    ax.text(xx, max(v, 0) + e + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(xs)
            ax.set_xticklabels([WINDOW_DESC[s] for s in WINDOW_SETS], rotation=30, ha="right", fontsize=8)
            ax.set_title(f"{wname} (n={int(S.loc[wname, 'dyads']):,})", fontsize=10)
            ax.set_ylim(0, 1)
        axes[0][0].set_ylabel("out-of-sample R2 (rank of window intensity)")
        axes[0][0].legend(fontsize=8, frameon=False)
        fig.suptitle("How well each set predicts the later, non-overlapping intensity", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "K3_window_r2.png"), dpi=200)
        plt.close(fig)

    # K4: cluster models
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    order = list(CLUSTER_SETS)
    xs = np.arange(len(order))
    for k, (col, lab, c) in enumerate([("tree_bal_acc", "tree", "#a6bddb"),
                                       ("logit_bal_acc", "logistic", "#2b8cbe")]):
        vals = R.loc[order, col].to_numpy()
        axes[0].bar(xs + (k - 0.5) * 0.38, vals, 0.38, color=c, label=lab)
        for xx, v in zip(xs + (k - 0.5) * 0.38, vals):
            axes[0].text(xx, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    axes[0].axhline(1 / 3, color="gray", ls="--", lw=0.8)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("balanced accuracy (test set)")
    axes[0].legend(fontsize=8, frameon=False)
    vals = R.loc[order, "McFadden"].to_numpy()
    axes[1].bar(xs, vals, 0.6, color="#636363")
    for xx, v in zip(xs, vals):
        axes[1].text(xx, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("McFadden pseudo-R2 (all dyads)")
    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
    fig.suptitle("Predicting the cluster with a first-year layer (CHY, R0, R0_CHY reproduce Table 1)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "K4_cluster_models.png"), dpi=200)
    plt.close(fig)
    log("K1_persistence_bands.png, K2_r0_decomposition.png, K3_window_r2.png, K4_cluster_models.png")

    # ------------------------------------------------------------------
    header("6. KEY NUMBERS")
    if "HD - LS" in diff.index:
        log("HD - LS at formation (log10 units): total {:.2f} = N0 {:.2f} + team {:.2f} + senior {:.2f} "
            "+ junior {:.2f}; shares (%): N0 {:.0f}, team {:.0f}, senior {:.0f}, junior {:.0f}".format(
                diff.loc["HD - LS", "L"], *diff.loc["HD - LS", TERMS], *share.loc["HD - LS", TERMS]))
    log("Cluster, logistic balanced accuracy / McFadden: " + "; ".join(
        f"{k} {R.loc[k, 'logit_bal_acc']:.3f} / {R.loc[k, 'McFadden']:.3f}" for k in CLUSTER_SETS))
    for wname in S.index:
        line = (f"{wname}: n={int(S.loc[wname, 'dyads']):,}; rho(r(0), window) "
                f"{S.loc[wname, 'rho(r(0), r_win)']:.2f} vs rho(r(0), cumulative) "
                f"{S.loc[wname, 'rho(r(0), r_cum)']:.2f}")
        if len(R2):
            sub = R2[(R2["window"] == wname) & (R2["model"] == "boosting")].set_index("set")["R2"]
            line += "; R2 (boosting) " + ", ".join(f"{k} {sub.get(k, np.nan):.2f}" for k in WINDOW_SETS)
        if wname in trans_all:
            tb = trans_all[wname]
            line += (f"; r(0) > {BANDS[1]} still > {BANDS[1]}: {tb.loc[R0_BANDS[2], R0_BANDS[2]]:.1f}%"
                     f", no joint work: {tb.loc[R0_BANDS[2], 'no joint work']:.1f}%")
        log(line)
    log("", f"Done in {(time.time() - t_start) / 60:.1f} minutes. Send rq3_checks_report.txt and the "
            f"four K*.png figures.")
    save_report()


if __name__ == "__main__":
    main()