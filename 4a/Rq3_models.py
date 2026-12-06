#!/usr/bin/env python3
"""
Paper 4a -- RQ3, main models (Section 3.5.3 of the paper): how well do the partners'
characteristics before the collaboration predict the lifecycle cluster (LS / MR / HD),
compared with their prior output alone and with the intensity at formation r(0)?

Reads rq3_features.csv (written by rq3_tree.py; searched in the whole project).
Same sample (145,573 dyads), same train / test split (80 / 20, StratifiedGroupKFold
grouped by the senior partner, seed 42) and same tree-selection rule as rq3_tree.py.

PREDICTOR SETS
  P       prior output only: sen_W_pct, jun_W_pct, log_W_ratio, newcomer, both_newcomers
  CH      all characteristics (tree B of rq3_tree.py without the year)
  CHY     CH + year of formation              (= tree B of rq3_tree.py)
  R0      log10 r(0)                          (= tree A)
  R0_CH   CH + log10 r(0)
  R0_CHY  CH + year + log10 r(0)              (= tree C)
MODELS, for each set:
  tree      CART, class_weight balanced; depth 2-5 and min leaf 0.5 / 1 / 2% of the training
            set chosen by grouped 5-fold CV on the training set (shallowest within 0.01)
  logistic  multinomial logistic regression, standardized predictors, class_weight balanced
            (BFS depth: missing values filled with the median)
  Test set: balanced accuracy, macro F1, macro one-vs-rest AUC, recall of each cluster.
  Training set: mean and SD of the balanced accuracy over the 5 grouped CV folds.
STATISTICS on the full sample: likelihood-ratio tests between nested UNWEIGHTED
  multinomial logistic models and McFadden's pseudo-R2 (p-values are optimistic: dyads
  that share a partner are not independent).
CHECK: the trees of CHY, R0 and R0_CHY must reproduce trees B, A and C (summary.csv).

No Neo4j. Runs in about 10-20 minutes. Put this file anywhere in the project and press Run.

Output (folder rq3_models/ next to this script):
  rq3_models_report.txt        <- send this
  M1_model_comparison.png      <- send this
  test_scores.csv, lr_tests.csv, cv_grid_trees.csv
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (balanced_accuracy_score, f1_score, recall_score, roc_auc_score,
                             log_loss)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "rq3_models")
FEATURES_CSV = r""   # rq3_tree\rq3_features.csv; empty = search the project
SUMMARY_CSV  = r""   # rq3_tree\summary.csv (for the check); empty = next to the features file

RANDOM_STATE = 42
DEPTHS = [2, 3, 4, 5]
LEAF_FRACS = [0.005, 0.01, 0.02]
TOL = 0.01
GROUPS = ["LS", "MR", "HD"]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules", "dyad_events",
             "node_events", "node_events_final", "node_events_corrected", "node_summary_corrected"}

# Feature lists in the same order as rq3_tree.py (the order matters for reproducing its trees)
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
DESC = {"P": "prior output", "CH": "all characteristics", "CHY": "characteristics + year",
        "R0": "r(0)", "R0_CH": "r(0) + characteristics", "R0_CHY": "r(0) + char. + year"}
CHECK = {"CHY": "B", "R0": "A", "R0_CHY": "C"}
LR_PAIRS = [("P", "null"), ("CH", "P"), ("CHY", "CH"), ("R0", "null"),
            ("R0_CH", "R0"), ("R0_CHY", "R0_CH"), ("R0_CH", "CH")]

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
        if any(os.path.isdir(os.path.join(d, m)) for m in ("Analysis_results", ".venv")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return os.path.dirname(start)
        d = parent


PROJECT_ROOT = _project_root(SCRIPT_DIR)


def find_file(name):
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if name in filenames:
            hits.append(os.path.join(dirpath, name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {PROJECT_ROOT}; set its path at the top.")
    hits = sorted(hits, key=os.path.getmtime, reverse=True)
    for h in hits[1:]:
        print(f"  (also found, not used: {h})")
    return hits[0]


# ----------------------------------------------------------------------
def tree_cv(X, y, g, splits):
    rows = []
    for d in DEPTHS:
        for fr in LEAF_FRACS:
            leaf = max(1, int(fr * len(y)))
            s = []
            for tr, va in splits:
                m = DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, class_weight="balanced",
                                           random_state=RANDOM_STATE).fit(X[tr], y[tr])
                s.append(balanced_accuracy_score(y[va], m.predict(X[va])))
            rows.append({"max_depth": d, "min_leaf_frac": fr, "min_leaf": leaf,
                         "cv_bal_acc": float(np.mean(s)), "cv_bal_acc_sd": float(np.std(s))})
    G = pd.DataFrame(rows)
    best = G["cv_bal_acc"].max()
    ok = G[G["cv_bal_acc"] >= best - TOL].sort_values(["max_depth", "min_leaf_frac"], ascending=[True, False])
    return G, ok.iloc[0]


def logit(weighted):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1e6, max_iter=5000, class_weight="balanced" if weighted else None))


def scores(y, pred, proba, classes):
    return {"bal_acc": balanced_accuracy_score(y, pred),
            "macro_F1": f1_score(y, pred, average="macro"),
            "macro_AUC": roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes),
            **{f"recall_{c}": r for c, r in zip(GROUPS, recall_score(y, pred, labels=GROUPS, average=None))}}


def fig_models(T):
    names = list(SETS)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for off, (meth, col) in zip([-0.18, 0.18], [("tree", "0.15"), ("logistic", "0.6")]):
        s = T.xs(meth, level="method").reindex(names)
        b = ax.bar(x + off, s["bal_acc"], 0.34, color=col, label=meth,
                   yerr=s["cv_bal_acc_sd"], capsize=3)
        for rect, v in zip(b, s["bal_acc"]):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=8)
    ax.axhline(1 / 3, color="0.5", ls="--", lw=1, label="majority class")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n{DESC[n]}" for n in names], fontsize=8.5)
    ax.set_ylabel("Test balanced accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "M1_model_comparison.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)
    try:
        header("1. SAMPLE AND SPLIT")
        fpath = FEATURES_CSV or find_file("rq3_features.csv")
        log(f"features: {fpath}")
        F = pd.read_csv(fpath)
        y = F["cluster"].astype(str).to_numpy()
        g = F["sen_node"].to_numpy()
        log(f"dyads: {len(F):,}; cluster shares (%): " +
            ", ".join(f"{c} {np.mean(y == c) * 100:.2f}" for c in GROUPS))
        tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
                      .split(np.zeros(len(F)), y, g))
        log(f"train {len(tr):,}, test {len(te):,}; seniors in both: {len(set(g[tr]) & set(g[te]))}")
        inner = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
                     .split(np.zeros(len(tr)), y[tr], g[tr]))
        FL = F.copy()
        for c in ["sen_depth", "jun_depth"]:
            n_na = int(FL[c].isna().sum())
            if n_na:
                log(f"{c}: {n_na:,} missing values, filled with the median for the logistic models")
                FL[c] = FL[c].fillna(FL[c].median())

        header("2. TREES AND LOGISTIC REGRESSIONS (test set; SD over the 5 CV folds of the training set)")
        rows, grids = [], []
        for name, cols in SETS.items():
            X = F[cols].to_numpy(dtype=float)
            G, ch = tree_cv(X[tr], y[tr], g[tr], inner)
            grids.append(G.assign(set=name))
            m = DecisionTreeClassifier(max_depth=int(ch.max_depth), min_samples_leaf=int(ch.min_leaf),
                                       class_weight="balanced", random_state=RANDOM_STATE).fit(X[tr], y[tr])
            rows.append({"set": name, "method": "tree", "n_predictors": len(cols),
                         "depth": int(m.get_depth()), "leaves": int(m.get_n_leaves()),
                         "cv_bal_acc": ch.cv_bal_acc, "cv_bal_acc_sd": ch.cv_bal_acc_sd,
                         **scores(y[te], m.predict(X[te]), m.predict_proba(X[te]), m.classes_)})
            XL = FL[cols].to_numpy(dtype=float)
            cv = []
            for itr, iva in inner:
                lm = logit(True).fit(XL[tr][itr], y[tr][itr])
                cv.append(balanced_accuracy_score(y[tr][iva], lm.predict(XL[tr][iva])))
            lm = logit(True).fit(XL[tr], y[tr])
            rows.append({"set": name, "method": "logistic", "n_predictors": len(cols),
                         "depth": np.nan, "leaves": np.nan,
                         "cv_bal_acc": float(np.mean(cv)), "cv_bal_acc_sd": float(np.std(cv)),
                         **scores(y[te], lm.predict(XL[te]), lm.predict_proba(XL[te]), lm.classes_)})
            log(f"  {name} done")
        T = pd.DataFrame(rows).set_index(["set", "method"])
        log("majority-class baseline: balanced accuracy 0.333")
        log_table(T, "test_scores")
        pd.concat(grids).to_csv(os.path.join(OUT_DIR, "cv_grid_trees.csv"), index=False)
        fig_models(T)

        spath = SUMMARY_CSV or os.path.join(os.path.dirname(fpath), "summary.csv")
        if os.path.exists(spath):
            S = pd.read_csv(spath, index_col=0)
            log("\ncheck against rq3_tree.py (summary.csv):")
            for name, tag in CHECK.items():
                a, b = T.loc[(name, "tree"), "bal_acc"], S.loc[tag, "test_bal_acc"]
                log(f"  tree {name} = tree {tag}: {a:.4f} vs {b:.4f} -> "
                    + ("OK" if abs(a - b) < 1e-9 else "MISMATCH, send this output"))
        else:
            log(f"\n(summary.csv not found at {spath}; check skipped)")

        header("3. LIKELIHOOD-RATIO TESTS (unweighted multinomial logistic, full sample)")
        classes = np.array(sorted(GROUPS))
        cnt = np.array([np.sum(y == c) for c in classes])
        ll = {"null": float(np.sum(cnt * np.log(cnt / cnt.sum())))}
        npar = {"null": 0}
        for name, cols in SETS.items():
            X = FL[cols].to_numpy(dtype=float)
            m = logit(False).fit(X, y)
            ll[name] = -log_loss(y, m.predict_proba(X), labels=m.classes_, normalize=False)
            npar[name] = len(cols) * (len(classes) - 1)
            log(f"  {name}: log-likelihood {ll[name]:,.1f}")
        L = []
        for a, b in LR_PAIRS:
            stat = 2 * (ll[a] - ll[b])
            df = npar[a] - npar[b]
            L.append({"model": a, "vs": b, "LR chi2": stat, "df": df, "p": chi2.sf(stat, df),
                      "McFadden R2 (model)": 1 - ll[a] / ll["null"],
                      "McFadden R2 (vs)": 1 - ll[b] / ll["null"]})
        log("p-values are optimistic (dyads that share a partner are not independent)")
        log_table(pd.DataFrame(L).set_index(["model", "vs"]), "lr_tests")
    finally:
        with open(os.path.join(OUT_DIR, "rq3_models_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()