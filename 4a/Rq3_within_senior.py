#!/usr/bin/env python3
"""
Paper 4a -- RQ3, two additional analyses.

PART A. WITHIN THE SAME SENIOR PARTNER (rq3_features.csv of the main sample, no Neo4j)
  Many senior partners have several dyads in the sample. Comparing the dyads of the
  same senior removes everything that is constant for that senior (field, institution,
  working style, the static CS-relevance score and BFS depth), and asks: among the
  partners of one researcher, which ones does he/she form an intensive collaboration
  with? "Senior" is per dyad (the partner with the larger output before t0), so the
  groups are the dyads in which a researcher is the senior partner.
  Outcomes: high (MR or HD vs LS), HD (vs MR or LS), and the ordinal score
  (LS = 0, MR = 1, HD = 2).
  Predictor sets as in Table 1 of the paper (rq3_models.py): P, CH, CHY, R0, R0_CH, R0_CHY.
  1. Feasibility: seniors with >= 2 dyads, seniors with variation in the outcome,
     HD dyads whose senior also has an LS dyad.
  2. Share of the variance of each outcome that lies between seniors.
  3. Linear probability models with senior fixed effects (within transformation) vs
     pooled OLS on the same sample: R2 (pooled) and within-R2 for every set.
  4. Coefficients of CHY (per SD of the full sample), pooled vs within the senior,
     with standard errors clustered by the senior partner.
  5. Logistic check (high vs LS): Mundlak's correlated-random-effects logit, i.e., a
     logistic regression on the within-senior deviations and the senior means;
     the coefficients of the deviations are the within-senior effects (clustered SEs).
  Characteristics that do not vary within a senior (sen_cs, sen_depth) drop out.

PART B. RQ3 ON ALL DYADS, INCLUDING THE IDENTIFIED ADVISOR-ADVISEE PAIRS (item viii)
  Runs rq3_tree.py and then rq3_models.py on the clustering of all dyads
  (dyad_cluster_assignments_min5_age15_Wcorr.csv, expected 188,099 dyads), with the
  same features, split and selection rules. If the cluster labels of that file are
  not LS / MR / HD, they are named by the mean r(0) of each cluster (low -> LS,
  middle -> MR, high -> HD), which the report shows.
  Neo4j must be running: the records of the added researchers are fetched once
  (about 5-10 minutes) and cached in rq3_alldyads\\rq3_tree\\records_by_year.parquet.
  rq3_tree.py and rq3_models.py are searched in the project (or set their paths below).

Put this file in 4a\\Decision_Tree and press Run. Part A takes about a minute; Part B
about 20-40 minutes. Set RUN_ALL_DYADS = False to run Part A only.

Output:
  rq3_within_senior\\rq3_within_senior_report.txt   <- send this
  rq3_within_senior\\W1_within_coefficients.png      <- send this
  rq3_alldyads\\rq3_tree\\rq3_tree_report.txt         <- send this
  rq3_alldyads\\rq3_models\\rq3_models_report.txt     <- send this
"""

import os
import sys
import importlib.util
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "rq3_within_senior")
ALL_DIR = os.path.join(SCRIPT_DIR, "rq3_alldyads")

FEATURES_CSV  = r""   # rq3_tree\rq3_features.csv of the main sample; empty = search the project
RQ3_TREE_PY   = r""   # rq3_tree.py; empty = search the project (case-insensitive)
RQ3_MODELS_PY = r""   # rq3_models.py; empty = search the project
RUN_WITHIN_SENIOR = True
RUN_ALL_DYADS = True

GROUPS = ["LS", "MR", "HD"]
PCT = ["sen_W_pct", "jun_W_pct", "sen_pubs_pct", "jun_pubs_pct", "sen_age_pct", "jun_age_pct",
       "sen_team_pct", "jun_team_pct"]
STATIC = ["sen_solo", "jun_solo", "sen_cs", "jun_cs", "sen_depth", "jun_depth"]
REL = ["log_W_ratio", "log_pub_ratio", "age_gap", "cs_gap", "newcomer", "both_newcomers"]
CH = PCT + STATIC + REL
SETS = {
    "P":      ["sen_W_pct", "jun_W_pct", "log_W_ratio", "newcomer", "both_newcomers"],
    "CH":     CH,
    "CHY":    CH + ["year"],
    "R0":     ["log10_r0"],
    "R0_CH":  CH + ["log10_r0"],
    "R0_CHY": CH + ["year", "log10_r0"],
}
LABELS = {"sen_W_pct": "Senior output (pct)", "jun_W_pct": "Junior output (pct)",
          "sen_pubs_pct": "Senior publications (pct)", "jun_pubs_pct": "Junior publications (pct)",
          "sen_age_pct": "Senior academic age (pct)", "jun_age_pct": "Junior academic age (pct)",
          "sen_team_pct": "Senior team size (pct)", "jun_team_pct": "Junior team size (pct)",
          "sen_solo": "Senior solo share", "jun_solo": "Junior solo share",
          "sen_cs": "Senior CS score", "jun_cs": "Junior CS score",
          "sen_depth": "Senior BFS depth", "jun_depth": "Junior BFS depth",
          "log_W_ratio": "Log output ratio", "log_pub_ratio": "Log publication ratio",
          "age_gap": "Academic age gap", "cs_gap": "CS score gap", "newcomer": "Junior is a newcomer",
          "both_newcomers": "Both newcomers", "year": "Formation year", "log10_r0": "log10 r(0)"}
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules", "dyad_events",
             "node_events", "node_events_final", "node_events_corrected", "node_summary_corrected"}
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)
REP = []


def log(*lines):
    for line in lines:
        print(line, flush=True)
        REP.append(str(line))


def header(t):
    log("", "=" * 90, t, "=" * 90)


def log_table(df, name, digits=4):
    df.to_csv(os.path.join(OUT_DIR, f"{name}.csv"))
    log(f"[{name}]")
    log(df.round(digits).to_string())


def _project_root(start):
    d = start
    while True:
        if any(os.path.isdir(os.path.join(d, m)) for m in ("Analysis_results", ".venv", "Clastring_latest_version")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return os.path.dirname(start)
        d = parent


PROJECT_ROOT = _project_root(SCRIPT_DIR)


def find_file(name, exclude=("rq3_alldyads",)):
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and d not in exclude]
        for fn in filenames:
            if fn.lower() == name.lower():
                hits.append(os.path.join(dirpath, fn))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {PROJECT_ROOT}; set its path at the top.")
    hits = sorted(hits, key=os.path.getmtime, reverse=True)
    for h in hits[1:]:
        print(f"  (also found, not used: {h})")
    return hits[0]


# ======================================================================
# PART A helpers
# ======================================================================
def demean(M, codes):
    """Subtract the group mean of every column (M: 2-D array; codes: 0..G-1)."""
    G = codes.max() + 1
    cnt = np.bincount(codes, minlength=G).astype(float)
    out = np.empty_like(M, dtype=float)
    for j in range(M.shape[1]):
        mean = np.bincount(codes, weights=M[:, j], minlength=G) / cnt
        out[:, j] = M[:, j] - mean[codes]
    return out


def group_means(M, codes):
    G = codes.max() + 1
    cnt = np.bincount(codes, minlength=G).astype(float)
    out = np.empty_like(M, dtype=float)
    for j in range(M.shape[1]):
        out[:, j] = (np.bincount(codes, weights=M[:, j], minlength=G) / cnt)[codes]
    return out


def ols_clustered(X, y, codes, n_absorbed=0):
    """OLS with standard errors clustered by group (CR1). X must already contain any intercept."""
    N, K = X.shape
    XtX = X.T @ X
    bread = np.linalg.pinv(XtX)
    beta = bread @ (X.T @ y)
    e = y - X @ beta
    G = codes.max() + 1
    S = np.zeros((G, K))
    np.add.at(S, codes, X * e[:, None])
    c = G / (G - 1) * (N - 1) / max(N - K - n_absorbed, 1)
    V = c * bread @ (S.T @ S) @ bread
    return beta, np.sqrt(np.clip(np.diag(V), 0, None)), e


def r2(y, e):
    return 1 - float(e @ e) / float(((y - y.mean()) ** 2).sum())


def logit_newton(X, y, codes, iters=100):
    """Logistic regression by Newton-Raphson, with cluster-robust standard errors."""
    K = X.shape[1]
    b = np.zeros(K)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -35, 35)))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H + 1e-9 * np.eye(K), X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = 1 / (1 + np.exp(-np.clip(X @ b, -35, 35)))
    H = X.T @ (X * (p * (1 - p))[:, None])
    Hi = np.linalg.pinv(H)
    G = codes.max() + 1
    S = np.zeros((G, K))
    np.add.at(S, codes, X * (y - p)[:, None])
    V = G / (G - 1) * Hi @ (S.T @ S) @ Hi
    ll = float(np.sum(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1))))
    return b, np.sqrt(np.clip(np.diag(V), 0, None)), ll


def stars(b, se):
    z = abs(b / se) if se > 0 else 0
    return "***" if z > 3.29 else "**" if z > 2.58 else "*" if z > 1.96 else ""


# ======================================================================
# PART A
# ======================================================================
def part_a():
    header("A1. SAMPLE")
    fpath = FEATURES_CSV or find_file("rq3_features.csv")
    log(f"features: {fpath}")
    F = pd.read_csv(fpath)
    log(f"dyads: {len(F):,}; cluster shares (%): " +
        ", ".join(f"{c} {np.mean(F['cluster'] == c) * 100:.2f}" for c in GROUPS))
    for c in ["sen_depth", "jun_depth"]:
        n_na = int(F[c].isna().sum())
        if n_na:
            log(f"{c}: {n_na:,} missing values, filled with the median")
            F[c] = F[c].fillna(F[c].median())

    cl = F["cluster"].astype(str).to_numpy()
    F["y_high"] = np.isin(cl, ["MR", "HD"]).astype(float)
    F["y_hd"] = (cl == "HD").astype(float)
    F["y_ord"] = pd.Series(cl).map({"LS": 0, "MR": 1, "HD": 2}).to_numpy(dtype=float)
    OUT = {"y_high": "high (MR or HD vs LS)", "y_hd": "HD (vs MR or LS)", "y_ord": "ordinal (LS 0, MR 1, HD 2)"}

    # standardize every predictor by its SD on the full sample (coefficients per SD)
    allcols = sorted(set(c for cols in SETS.values() for c in cols), key=lambda c: list(LABELS).index(c))
    const = [c for c in allcols if F[c].astype(float).std() == 0]
    if const:
        log(f"constant on the whole sample, left out: {', '.join(const)}")
        allcols = [c for c in allcols if c not in const]
        for k in SETS:
            SETS[k] = [c for c in SETS[k] if c not in const]
    Z = F[allcols].astype(float)
    Z = (Z - Z.mean()) / Z.std(ddof=0)

    # ---------- feasibility ----------
    n_sen = F.groupby("sen_node").size()
    multi = n_sen[n_sen >= 2].index
    S = F["sen_node"].isin(multi).to_numpy()
    log(f"senior partners: {len(n_sen):,}; with >= 2 dyads: {len(multi):,} "
        f"({len(multi) / len(n_sen) * 100:.1f}%), holding {S.sum():,} dyads ({S.mean() * 100:.1f}%)")
    q = n_sen[n_sen >= 2]
    log(f"dyads per senior (seniors with >= 2): median {q.median():.0f}, mean {q.mean():.1f}, "
        f"90th percentile {q.quantile(0.9):.0f}, max {q.max():,}")
    Fs = F[S]
    var_high = Fs.groupby("sen_node")["y_high"].agg(lambda s: 0 < s.mean() < 1)
    var_hd = Fs.groupby("sen_node")["y_hd"].agg(lambda s: 0 < s.mean() < 1)
    in_var_high = Fs["sen_node"].isin(var_high[var_high].index)
    log(f"seniors whose dyads differ in high vs LS: {int(var_high.sum()):,}, holding "
        f"{int(in_var_high.sum()):,} dyads ({int(Fs.loc[in_var_high, 'y_high'].sum()):,} MR or HD)")
    log(f"seniors whose dyads differ in HD vs not: {int(var_hd.sum()):,}")
    has_ls = Fs.groupby("sen_node")["cluster"].agg(lambda s: (s == "LS").any())
    hd_all = int((F["cluster"] == "HD").sum())
    hd_s = Fs[Fs["cluster"] == "HD"]
    hd_with_ls = int(hd_s["sen_node"].map(has_ls).sum())
    log(f"HD dyads: {hd_all:,}; with a senior who has >= 2 dyads: {len(hd_s):,}; "
        f"whose senior also has an LS dyad: {hd_with_ls:,} ({hd_with_ls / hd_all * 100:.1f}% of all HD)")

    codes = pd.factorize(Fs["sen_node"])[0]
    Zs = Z[S].to_numpy()
    colpos = {c: i for i, c in enumerate(allcols)}
    Zw_all = demean(Zs, codes)
    within_sd = Zw_all.std(axis=0)
    no_within = [c for c in allcols if within_sd[colpos[c]] < 1e-9]
    log(f"predictors without variation within a senior (dropped from the within models): "
        + (", ".join(no_within) if no_within else "none"))
    log("within-senior SD of each predictor, relative to its total SD on this sample: " +
        ", ".join(f"{c} {within_sd[colpos[c]] / max(Zs[:, colpos[c]].std(), 1e-12):.2f}" for c in allcols))

    # ---------- between-senior share of the outcomes ----------
    header("A2. HOW MUCH OF THE OUTCOME LIES BETWEEN SENIOR PARTNERS (seniors with >= 2 dyads)")
    rows = []
    for o, desc in OUT.items():
        yv = Fs[o].to_numpy()
        yw = demean(yv[:, None], codes)[:, 0]
        rows.append({"outcome": desc, "mean": yv.mean(), "total var": yv.var(),
                     "within var": yw.var(), "between share (%)": (1 - yw.var() / yv.var()) * 100})
    log("between share = 1 - within-senior variance / total variance (the R2 of senior fixed effects alone)")
    log_table(pd.DataFrame(rows).set_index("outcome"), "between_share", 4)

    # ---------- R2 by set: pooled vs within ----------
    header("A3. LINEAR PROBABILITY MODELS: POOLED vs SENIOR FIXED EFFECTS (seniors with >= 2 dyads)")
    rows = []
    for o, desc in OUT.items():
        yv = Fs[o].to_numpy()
        yw = demean(yv[:, None], codes)[:, 0]
        for name, cols in SETS.items():
            idx = [colpos[c] for c in cols]
            Xp = np.column_stack([np.ones(len(yv)), Zs[:, idx]])
            _, _, ep = ols_clustered(Xp, yv, codes)
            keep = [colpos[c] for c in cols if c not in no_within]
            _, _, ew = ols_clustered(Zw_all[:, keep], yw, codes, n_absorbed=codes.max() + 1)
            rows.append({"outcome": desc, "set": name, "k": len(cols), "k within": len(keep),
                         "pooled R2": r2(yv, ep), "within R2": r2(yw, ew)})
    T = pd.DataFrame(rows).set_index(["outcome", "set"])
    log("pooled R2: OLS with an intercept; within R2: share of the within-senior variance explained")
    log_table(T, "r2_by_set", 4)

    # ---------- coefficients of CHY ----------
    header("A4. COEFFICIENTS OF CHY (per SD), POOLED vs WITHIN THE SENIOR; SEs CLUSTERED BY THE SENIOR")
    cols = SETS["CHY"]
    coef_tables = {}
    for o in ["y_high", "y_hd"]:
        yv = Fs[o].to_numpy()
        yw = demean(yv[:, None], codes)[:, 0]
        idx = [colpos[c] for c in cols]
        bp, sp, _ = ols_clustered(np.column_stack([np.ones(len(yv)), Zs[:, idx]]), yv, codes)
        keep = [c for c in cols if c not in no_within]
        bw, sw, _ = ols_clustered(Zw_all[:, [colpos[c] for c in keep]], yw, codes, n_absorbed=codes.max() + 1)
        bw_map = dict(zip(keep, bw))
        sw_map = dict(zip(keep, sw))
        rows = []
        for j, c in enumerate(cols):
            r = {"predictor": c, "pooled": bp[j + 1], "pooled SE": sp[j + 1], "pooled sig": stars(bp[j + 1], sp[j + 1])}
            if c in bw_map:
                r.update({"within": bw_map[c], "within SE": sw_map[c], "within sig": stars(bw_map[c], sw_map[c]),
                          "within / pooled": bw_map[c] / bp[j + 1] if abs(bp[j + 1]) > 1e-12 else np.nan})
            else:
                r.update({"within": np.nan, "within SE": np.nan, "within sig": "absorbed", "within / pooled": np.nan})
            rows.append(r)
        C = pd.DataFrame(rows).set_index("predictor")
        C = C.reindex(C["pooled"].abs().sort_values(ascending=False).index)
        log(f"\noutcome: {OUT[o]} (mean {yv.mean():.4f}); change in probability per SD; "
            "* p<0.05, ** p<0.01, *** p<0.001 (two-sided, clustered)")
        log_table(C, f"coefficients_CHY_{o}", 4)
        coef_tables[o] = C

    # ---------- Mundlak logit ----------
    header("A5. LOGISTIC CHECK: MUNDLAK (CORRELATED RANDOM EFFECTS) LOGIT, high vs LS, CHY")
    keep = [c for c in cols if c not in no_within]
    kidx = [colpos[c] for c in keep]
    Xw = Zw_all[:, kidx]
    Xm = group_means(Zs[:, kidx], codes)
    yv = Fs["y_high"].to_numpy()
    Xmund = np.column_stack([np.ones(len(yv)), Xw, Xm] +
                            [Zs[:, [colpos[c]]] for c in cols if c in no_within])
    b, se, ll = logit_newton(Xmund, yv, codes)
    Xpool = np.column_stack([np.ones(len(yv)), Zs[:, [colpos[c] for c in cols]]])
    bp, sep, llp = logit_newton(Xpool, yv, codes)
    pool_map = dict(zip(cols, zip(bp[1:], sep[1:])))
    rows = []
    for j, c in enumerate(keep):
        rows.append({"predictor": c, "pooled logit": pool_map[c][0], "pooled sig": stars(*pool_map[c]),
                     "within logit": b[1 + j], "within SE": se[1 + j], "within sig": stars(b[1 + j], se[1 + j]),
                     "same sign": np.sign(b[1 + j]) == np.sign(pool_map[c][0])})
    M = pd.DataFrame(rows).set_index("predictor")
    M = M.reindex(M["pooled logit"].abs().sort_values(ascending=False).index)
    log(f"log-likelihood: pooled {llp:,.1f}, Mundlak {ll:,.1f}; log-odds per SD of the full sample")
    log_table(M, "mundlak_logit_high", 4)

    # ---------- blocks: junior, senior at t0, relation ----------
    header("A6. WITHIN-SENIOR R2 BY BLOCK OF PREDICTORS (linear probability, seniors with >= 2 dyads)")
    JUN = [c for c in ["jun_W_pct", "jun_pubs_pct", "jun_age_pct", "jun_team_pct", "jun_solo", "jun_cs",
                       "jun_depth", "newcomer", "both_newcomers"] if c in colpos]
    SEN = [c for c in ["sen_W_pct", "sen_pubs_pct", "sen_age_pct", "sen_team_pct", "sen_solo", "year"]
           if c in colpos and c not in no_within]
    RELB = [c for c in ["log_W_ratio", "log_pub_ratio", "age_gap", "cs_gap"] if c in colpos]
    blocks = {"junior": JUN, "senior at t0 + year": SEN, "relation": RELB}
    log("junior: " + ", ".join(JUN), "senior at t0 + year: " + ", ".join(SEN), "relation: " + ", ".join(RELB))
    log("within a senior, the senior's characteristics vary only with the year in which each collaboration "
        "began; correlations of the within-senior deviations:")
    for c in ["sen_W_pct", "sen_pubs_pct", "sen_age_pct", "sen_team_pct"]:
        if c in colpos and "year" in colpos:
            log(f"  corr({c}, year) within senior = "
                f"{np.corrcoef(Zw_all[:, colpos[c]], Zw_all[:, colpos['year']])[0, 1]:.3f}")
    rows = []
    for o in ["y_high", "y_hd", "y_ord"]:
        yv = Fs[o].to_numpy()
        yw = demean(yv[:, None], codes)[:, 0]

        def wr2(cl):
            _, _, e = ols_clustered(Zw_all[:, [colpos[c] for c in cl]], yw, codes, n_absorbed=codes.max() + 1)
            return r2(yw, e)
        full = JUN + SEN + RELB
        r_full = wr2(full)
        row = {"outcome": OUT[o], "all three": r_full}
        for bn, bl in blocks.items():
            row[f"{bn} alone"] = wr2(bl)
            row[f"{bn} unique"] = r_full - wr2([c for c in full if c not in bl])
        if "log10_r0" in colpos:
            r0r = wr2(["log10_r0"])
            row["r(0) alone"] = r0r
            row["all three + r(0)"] = wr2(full + ["log10_r0"])
        rows.append(row)
    log("alone: within-R2 of the block by itself; unique: drop in within-R2 when the block is removed from all three")
    log_table(pd.DataFrame(rows).set_index("outcome").T, "within_r2_blocks", 4)

    # ---------- core set: fewer, less collinear predictors ----------
    header("A7. CORE SET (less collinear): POOLED vs WITHIN THE SENIOR, LINEAR AND MUNDLAK LOGIT")
    CORE = [c for c in ["sen_W_pct", "jun_W_pct", "newcomer", "sen_team_pct", "jun_team_pct", "jun_cs",
                        "sen_cs", "year"] if c in colpos]
    log("core set: " + ", ".join(CORE) + " (the output-based characteristics are strongly correlated with "
        "the numbers of publications, academic ages and ratios, so their separate coefficients in CHY "
        "are not stable)")
    ck = [c for c in CORE if c not in no_within]
    core_tables = {}
    for o in ["y_high", "y_hd"]:
        yv = Fs[o].to_numpy()
        yw = demean(yv[:, None], codes)[:, 0]
        bp, sp, _ = ols_clustered(np.column_stack([np.ones(len(yv)), Zs[:, [colpos[c] for c in CORE]]]), yv, codes)
        bw, sw, _ = ols_clustered(Zw_all[:, [colpos[c] for c in ck]], yw, codes, n_absorbed=codes.max() + 1)
        wm = dict(zip(ck, zip(bw, sw)))
        rows = []
        for j, c in enumerate(CORE):
            r = {"predictor": c, "pooled": bp[j + 1], "pooled SE": sp[j + 1], "pooled sig": stars(bp[j + 1], sp[j + 1])}
            if c in wm:
                r.update({"within": wm[c][0], "within SE": wm[c][1], "within sig": stars(*wm[c])})
            else:
                r.update({"within": np.nan, "within SE": np.nan, "within sig": "absorbed"})
            rows.append(r)
        C = pd.DataFrame(rows).set_index("predictor")
        log(f"\nlinear probability, outcome: {OUT[o]} (mean {yv.mean():.4f}); change per SD")
        log_table(C, f"core_linear_{o}", 4)
        core_tables[o] = C
    yv = Fs["y_high"].to_numpy()
    Xm2 = np.column_stack([np.ones(len(yv)), Zw_all[:, [colpos[c] for c in ck]],
                           group_means(Zs[:, [colpos[c] for c in ck]], codes)]
                          + [Zs[:, [colpos[c]]] for c in CORE if c in no_within])
    b2, s2, _ = logit_newton(Xm2, yv, codes)
    bp2, sp2, _ = logit_newton(np.column_stack([np.ones(len(yv)), Zs[:, [colpos[c] for c in CORE]]]), yv, codes)
    pm = dict(zip(CORE, zip(bp2[1:], sp2[1:])))
    rows = [{"predictor": c, "pooled logit": pm[c][0], "pooled sig": stars(*pm[c]),
             "within logit": b2[1 + j], "within SE": s2[1 + j], "within sig": stars(b2[1 + j], s2[1 + j])}
            for j, c in enumerate(ck)]
    log("\nMundlak logit, outcome: high (MR or HD vs LS); log-odds per SD")
    log_table(pd.DataFrame(rows).set_index("predictor"), "core_mundlak_high", 4)

    # ---------- figure: core set ----------
    C = core_tables["y_high"]
    C = C[C["within sig"] != "absorbed"]
    C = C.reindex(C["pooled"].abs().sort_values().index)
    yy = np.arange(len(C))
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(C) + 1.3))
    ax.errorbar(C["pooled"], yy + 0.15, xerr=1.96 * C["pooled SE"], fmt="o", color="0.55", ms=4,
                capsize=2, label="all dyads (pooled)")
    ax.errorbar(C["within"], yy - 0.15, xerr=1.96 * C["within SE"], fmt="o", color="tab:red", ms=4,
                capsize=2, label="within the same senior partner")
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(yy)
    ax.set_yticklabels([LABELS.get(c, c) for c in C.index], fontsize=9)
    ax.set_xlabel("change in the probability of MR or HD per SD (95% CI)", fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "W1_within_coefficients.png"), dpi=300)
    plt.close(fig)
    log("\nfigure: W1_within_coefficients.png (core set, outcome high; the senior CS score is absorbed)")


# ======================================================================
# PART B
# ======================================================================
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def relabel_assignments(tree_mod, out_tree):
    """Write a copy of the all-dyads assignments with cluster_name LS / MR / HD."""
    rpath = tree_mod.find_file("dyad_cluster_assignments_min5_age15_Wcorr.csv")
    A = pd.read_csv(rpath)
    log(f"all-dyads assignments: {rpath}")
    log(f"rows: {len(A):,}; columns: {list(A.columns)}")
    col = next((c for c in ["cluster_name", "cluster", "label"] if c in A.columns), None)
    if col is None:
        raise SystemExit("no cluster column (cluster_name / cluster / label) -- send this output")
    labels = A[col].astype(str)
    if set(labels) <= set(GROUPS):
        log(f"cluster labels already LS / MR / HD (column {col})")
        A["cluster_name"] = labels
    else:
        spath = tree_mod.find_file("dyad_r_series_min5_age15_Wcorr.pkl")
        with open(spath, "rb") as fh:
            series = pickle.load(fh)["series"]
        r0 = {tree_mod.key(*k): float(np.ravel(v)[0]) for k, v in series.items()}
        del series
        A["_r0"] = [r0.get(tree_mod.key(a, b), np.nan) for a, b in zip(A.a_idx, A.b_idx)]
        m = A.groupby(labels)["_r0"].mean().sort_values()
        if len(m) != 3:
            raise SystemExit(f"expected 3 clusters, found {len(m)}: {list(m.index)} -- send this output")
        names = dict(zip(m.index, GROUPS))
        log("cluster labels named by the mean r(0) of each cluster: " +
            ", ".join(f"{k} -> {names[k]} (mean r(0) {m[k]:.4f}, n {int((labels == k).sum()):,})" for k in m.index))
        A["cluster_name"] = labels.map(names)
        A = A.drop(columns="_r0")
    log("shares (%): " + ", ".join(f"{g} {np.mean(A['cluster_name'] == g) * 100:.2f}" for g in GROUPS)
        + "  (Appendix of the paper, all dyads: 80.8 / 16.8 / 2.4)")
    out = os.path.join(out_tree, "dyad_cluster_assignments_alldyads.csv")
    keep = [c for c in ["a_idx", "b_idx", "cluster_name"] if c in A.columns]
    A[keep].to_csv(out, index=False)
    return out


def part_b():
    header("B. RQ3 ON ALL DYADS, INCLUDING THE IDENTIFIED ADVISOR-ADVISEE PAIRS")
    tpath = RQ3_TREE_PY or find_file("rq3_tree.py")
    mpath = RQ3_MODELS_PY or find_file("rq3_models.py")
    log(f"rq3_tree.py:   {tpath}", f"rq3_models.py: {mpath}")
    out_tree = os.path.join(ALL_DIR, "rq3_tree")
    out_models = os.path.join(ALL_DIR, "rq3_models")
    os.makedirs(out_tree, exist_ok=True)
    os.makedirs(out_models, exist_ok=True)

    tree = load_module("rq3_tree_all", tpath)
    asg = relabel_assignments(tree, out_tree)
    tree.ASSIGN_CSV = asg
    tree.OUT_DIR = out_tree
    tree.CACHE = os.path.join(out_tree, "records_by_year.parquet")
    tree.REP = []
    argv = sys.argv
    sys.argv = [argv[0]]
    try:
        log(f"running rq3_tree.py on all dyads -> {out_tree} (Neo4j needed on the first run)")
        tree.main()
    finally:
        sys.argv = argv
    fpath = os.path.join(out_tree, "rq3_features.csv")
    if not os.path.exists(fpath):
        raise SystemExit("rq3_tree.py did not write rq3_features.csv -- send its report")

    models = load_module("rq3_models_all", mpath)
    models.FEATURES_CSV = fpath
    models.SUMMARY_CSV = os.path.join(out_tree, "summary.csv")
    models.OUT_DIR = out_models
    models.REP = []
    log(f"running rq3_models.py on all dyads -> {out_models}")
    models.main()
    log(f"done: send {os.path.join(out_tree, 'rq3_tree_report.txt')} and "
        f"{os.path.join(out_models, 'rq3_models_report.txt')}")


# ======================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    try:
        if RUN_WITHIN_SENIOR:
            part_a()
    finally:
        with open(os.path.join(OUT_DIR, "rq3_within_senior_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nPart A saved to {OUT_DIR}")
    if RUN_ALL_DYADS:
        try:
            part_b()
        finally:
            with open(os.path.join(OUT_DIR, "rq3_within_senior_report.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(REP) + "\n")


if __name__ == "__main__":
    main()