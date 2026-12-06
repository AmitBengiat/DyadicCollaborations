#!/usr/bin/env python3
"""
Paper 4a -- RQ3, option 2: within the top band of the intensity at formation
(r(0) above the upper threshold of tree A, about 0.106), what separates the dyads
that follow HD from those that follow MR?  Both start at about the same level, so
any separation here is about the course of the collaboration, not its level.

SAMPLE: the dyads of rq3_features.csv with log10 r(0) above the upper threshold of
tree A (recomputed exactly as in rq3_tree.py), in MR or HD (the few LS are dropped).

MODELS (binary, HD = 1):
  R0      log10 r(0) only (how much the starting level still separates within the band)
  CH      partners' characteristics (B_noyear: percentiles, solo, CS, depth, relative)
  CHY     CH + year of formation
  R0_CH   log10 r(0) + CH            <- the key comparison: R0_CH vs R0
  R0_CHY  log10 r(0) + CH + year
  Each model as a CART tree (class_weight balanced; depth 1-4 and min leaf 2% / 5%
  chosen by an inner grouped 5-fold CV, shallowest within 0.01 of the best) and as a
  logistic regression (standardized; BFS depth left out, it has missing values).
  Evaluation: nested, repeated grouped CV (5 outer folds x 5 repeats, grouped by the
  senior partner): balanced accuracy and ROC AUC; paired differences on the same folds.
  Likelihood-ratio tests and McFadden's pseudo-R2 on the full band (logistic; the
  p-values ignore that a senior can appear in several dyads, so they are optimistic).

ALSO: medians by group with Mann-Whitney and rank-biserial r (HD vs MR); HD share by
quintiles of the main features; final trees fitted on the whole band.

Needs rq3_figures.py in the same folder (uses its tree drawing and helpers) and the
outputs of rq3_tree.py in rq3_tree/.  No Neo4j.  Runs in a few minutes.
Put this file in 4a\\Decision_Tree and press Run.

Output (folder rq3_option2/ next to this script):
  rq3_option2_report.txt          <- send this
  G1_cv_scores.png                CV balanced accuracy and AUC by model
  G2_tree_R0.png, G2_tree_CH.png, G2_tree_R0_CH.png   final trees on the band
  G3_hd_share_by_feature.png      HD share by quintile of the main features
  *.csv                           the tables behind the figures
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, chi2
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, log_loss

import importlib.util

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_rq3_figures():
    """Load rq3_figures.py from this folder by path, whatever the case of its name
    (a plain import can pick up the output folder rq3_figures/ instead)."""
    hits = [f for f in os.listdir(SCRIPT_DIR) if f.lower() == "rq3_figures.py"]
    if not hits:
        raise SystemExit(f"rq3_figures.py not found in {SCRIPT_DIR}; put it next to this script.")
    spec = importlib.util.spec_from_file_location("rq3_figures_mod", os.path.join(SCRIPT_DIR, hits[0]))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rf = _load_rq3_figures()
IN_DIR = os.path.join(SCRIPT_DIR, "rq3_tree")
OUT_DIR = os.path.join(SCRIPT_DIR, "rq3_option2")
rf.OUT_DIR = OUT_DIR

RANDOM_STATE = 42
REPEATS = 5
DEPTHS = [1, 2, 3, 4]
LEAF_FRACS = [0.02, 0.05]
TOL = 0.01

CH = list(rf.B_NOYEAR)
CH_LOGIT = [c for c in CH if c not in ("sen_depth", "jun_depth")]
MODELS = {"R0": ["log10_r0"], "CH": CH, "CHY": CH + ["year"],
          "R0_CH": ["log10_r0"] + CH, "R0_CHY": ["log10_r0"] + CH + ["year"]}
MODELS_LOGIT = {"R0": ["log10_r0"], "CH": CH_LOGIT, "CHY": CH_LOGIT + ["year"],
                "R0_CH": ["log10_r0"] + CH_LOGIT, "R0_CHY": ["log10_r0"] + CH_LOGIT + ["year"]}
PAIRS = [("R0_CH", "R0"), ("R0_CHY", "R0"), ("R0_CHY", "R0_CH"), ("CH", "R0"), ("CHY", "CH")]
DESCR = ["log10_r0", "year", "sen_W_pct", "jun_W_pct", "sen_cs", "log_W_ratio"]
CHAR = ["log10_r0", "year", "sen_W", "jun_W", "sen_W_pct", "jun_W_pct", "sen_pubs", "jun_pubs",
        "sen_age", "jun_age", "sen_team", "jun_team", "sen_solo", "jun_solo", "sen_cs", "jun_cs",
        "log_W_ratio", "age_gap", "cs_gap"]
FLAGS = ["newcomer", "both_newcomers"]

pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)
REP = []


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


# ----------------------------------------------------------------------
def tree_model(d, leaf):
    return DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, class_weight="balanced",
                                  random_state=RANDOM_STATE)


def logit_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=10000))


def select_tree(X, y, g, seed):
    """Inner grouped 5-fold CV; shallowest (then largest leaf) within TOL of the best."""
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(sg.split(X, y, g))
    grid = []
    for d in DEPTHS:
        for fr in LEAF_FRACS:
            leaf = max(1, int(fr * len(y)))
            s = [balanced_accuracy_score(y[va], tree_model(d, leaf).fit(X[tr], y[tr]).predict(X[va]))
                 for tr, va in splits]
            grid.append((d, fr, leaf, float(np.mean(s))))
    best = max(r[3] for r in grid)
    ok = sorted([r for r in grid if r[3] >= best - TOL], key=lambda r: (r[0], -r[1]))
    return ok[0][0], ok[0][2], ok[0][3]


def nested_cv(F, y, g):
    rows = []
    for rep in range(REPEATS):
        seed = RANDOM_STATE + rep
        outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                     .split(np.zeros(len(y)), y, g))
        for name in MODELS:
            X = F[MODELS[name]].to_numpy(dtype=float)
            XL = F[MODELS_LOGIT[name]].to_numpy(dtype=float)
            for k, (tr, te) in enumerate(outer):
                d, leaf, _ = select_tree(X[tr], y[tr], g[tr], seed)
                m = tree_model(d, leaf).fit(X[tr], y[tr])
                rows.append({"method": "tree", "model": name, "rep": rep, "fold": k,
                             "bal_acc": balanced_accuracy_score(y[te], m.predict(X[te])),
                             "auc": roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]),
                             "depth": d, "min_leaf": leaf})
                lm = logit_model().fit(XL[tr], y[tr])
                rows.append({"method": "logistic", "model": name, "rep": rep, "fold": k,
                             "bal_acc": balanced_accuracy_score(y[te], lm.predict(XL[te])),
                             "auc": roc_auc_score(y[te], lm.predict_proba(XL[te])[:, 1]),
                             "depth": np.nan, "min_leaf": np.nan})
            print(f"  repeat {rep + 1}/{REPEATS}, model {name} done", flush=True)
    return pd.DataFrame(rows)


def loglik(cols, F, y):
    X = F[cols].to_numpy(dtype=float)
    m = logit_model().fit(X, y)
    return -log_loss(y, m.predict_proba(X)[:, 1], normalize=False), m


# ----------------------------------------------------------------------
def fig_cv(S):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = list(MODELS)
    x = np.arange(len(names))
    for ax, metric, lab in zip(axes, ["bal_acc", "auc"], ["Balanced accuracy", "ROC AUC"]):
        for off, (meth, col, mk) in zip([-0.12, 0.12], [("tree", "black", "o"), ("logistic", "tab:gray", "s")]):
            s = S.loc[meth].reindex(names)
            ax.errorbar(x + off, s[f"{metric}_mean"], yerr=s[f"{metric}_sd"], fmt=mk, color=col,
                        capsize=3, label=meth)
        ax.axhline(0.5, color="0.6", ls="--", lw=1, label="chance")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel(lab)
        ax.set_ylim(0.4, 1.0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "G1_cv_scores.png"), dpi=200)
    plt.close(fig)


def fig_descr(F, yb):
    base = yb.mean() * 100
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    rows = []
    for ax, f in zip(axes.ravel(), DESCR):
        q = pd.qcut(F[f], 5, duplicates="drop")
        d = pd.DataFrame({"q": q, "x": F[f], "hd": yb}).groupby("q", observed=True).agg(
            x=("x", "median"), share=("hd", "mean"), n=("hd", "size"))
        d["share"] *= 100
        d["ci"] = 1.96 * np.sqrt(d["share"] * (100 - d["share"]) / d["n"])
        ax.errorbar(d["x"], d["share"], yerr=d["ci"], color=rf.COLORS["HD"], marker="o", capsize=3)
        ax.axhline(base, color="0.6", ls="--", lw=1)
        ax.set_xlabel(rf.NICE.get(f, f) + " (quintile median)")
        ax.set_ylabel("HD share (%)")
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
        rows.append(d.assign(feature=f).reset_index(drop=True))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "G3_hd_share_by_feature.png"), dpi=200)
    plt.close(fig)
    return pd.concat(rows)


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        header("1. THE TOP BAND OF r(0)")
        F_all = pd.read_csv(os.path.join(IN_DIR, "rq3_features.csv"))
        G_all = pd.read_csv(os.path.join(IN_DIR, "cv_grid.csv"))
        y3 = F_all["cluster"].astype(str).to_numpy()
        g3 = F_all["sen_node"].to_numpy()
        tr, _ = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
                     .split(np.zeros(len(F_all)), y3, g3))
        mA = rf.fit(F_all, ["log10_r0"], rf.choose(G_all[G_all["tree"] == "A"]), y3, tr)
        thr = float(mA.tree_.threshold[mA.tree_.children_left != -1].max())
        band = F_all["log10_r0"].to_numpy() > thr
        log(f"upper threshold of tree A: log10 r(0) = {thr:.5f} (r(0) = {10 ** thr:.4f})")
        log(f"dyads above it: {band.sum():,}; by cluster: " +
            ", ".join(f"{c} {int(np.sum(y3[band] == c)):,}" for c in rf.GROUPS))
        F = F_all[band & np.isin(y3, ["MR", "HD"])].reset_index(drop=True)
        ys = F["cluster"].astype(str).to_numpy()
        yb = (ys == "HD").astype(int)
        g = F["sen_node"].to_numpy()
        log(f"band sample (MR and HD): {len(F):,}; HD {yb.sum():,} ({yb.mean() * 100:.1f}%); "
            f"distinct seniors {len(np.unique(g)):,}")
        na = F[[c for c in set(sum(MODELS_LOGIT.values(), []))]].isna().sum()
        if na.any():
            log("missing values in logistic features (filled with the median): " + na[na > 0].to_string())
            for c in na[na > 0].index:
                F[c] = F[c].fillna(F[c].median())

        header("2. CHARACTERIZATION: HD vs MR WITHIN THE BAND")
        rows = {}
        for f in CHAR:
            a, b = F.loc[yb == 1, f].to_numpy(dtype=float), F.loc[yb == 0, f].to_numpy(dtype=float)
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            U, p = mannwhitneyu(a, b, alternative="two-sided")
            rows[f] = {"median MR": np.median(b), "median HD": np.median(a),
                       "r (HD vs MR)": 2 * U / (len(a) * len(b)) - 1, "p": p}
        for f in FLAGS:
            rows[f + " %"] = {"median MR": F.loc[yb == 0, f].mean() * 100,
                              "median HD": F.loc[yb == 1, f].mean() * 100, "r (HD vs MR)": np.nan, "p": np.nan}
        K = pd.DataFrame(rows).T
        K["abs r"] = K["r (HD vs MR)"].abs()
        K = K.sort_values("abs r", ascending=False).drop(columns="abs r")
        log("r = rank-biserial (positive: HD higher); small >= 0.1, medium >= 0.3, large >= 0.5; "
            "flags: % of dyads in the median columns")
        log_table(K, "characterization", 4)
        D = fig_descr(F, yb)
        D.to_csv(os.path.join(OUT_DIR, "hd_share_by_feature.csv"), index=False)

        header(f"3. NESTED GROUPED CV ({REPEATS} repeats x 5 folds)")
        CV = nested_cv(F, yb, g)
        CV.to_csv(os.path.join(OUT_DIR, "cv_folds.csv"), index=False)
        S = CV.groupby(["method", "model"]).agg(bal_acc_mean=("bal_acc", "mean"), bal_acc_sd=("bal_acc", "std"),
                                                auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
                                                median_depth=("depth", "median"))
        log_table(S, "cv_summary", 4)
        fig_cv(S)
        P = []
        for meth in ["tree", "logistic"]:
            for a, b in PAIRS:
                da = CV[(CV.method == meth) & (CV.model == a)].sort_values(["rep", "fold"])
                db = CV[(CV.method == meth) & (CV.model == b)].sort_values(["rep", "fold"])
                for met in ["bal_acc", "auc"]:
                    diff = da[met].to_numpy() - db[met].to_numpy()
                    P.append({"method": meth, "comparison": f"{a} - {b}", "metric": met, "mean diff": diff.mean(),
                              "sd": diff.std(ddof=1), "folds better (%)": np.mean(diff > 0) * 100})
        log("paired differences on the same folds:")
        log_table(pd.DataFrame(P).set_index(["method", "comparison", "metric"]), "paired_differences", 4)

        header("4. LIKELIHOOD-RATIO TESTS (logistic, full band)")
        p0 = yb.mean()
        ll0 = len(yb) * (p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
        ll, fits = {"null": ll0}, {}
        for name, cols in MODELS_LOGIT.items():
            ll[name], fits[name] = loglik(cols, F, yb)
        npar = {"null": 0, **{k: len(v) for k, v in MODELS_LOGIT.items()}}
        T = []
        for a, b in [("R0", "null"), ("CH", "null"), ("CHY", "CH"), ("R0_CH", "R0"),
                     ("R0_CHY", "R0_CH"), ("R0_CHY", "R0")]:
            stat = 2 * (ll[a] - ll[b])
            df = npar[a] - npar[b]
            T.append({"model": a, "vs": b, "LR chi2": stat, "df": df, "p": chi2.sf(stat, df),
                      "McFadden R2 (model)": 1 - ll[a] / ll0})
        log_table(pd.DataFrame(T).set_index(["model", "vs"]), "lr_tests", 4)
        lm = fits["R0_CHY"].named_steps["logisticregression"]
        C = pd.DataFrame({"coef (per SD)": lm.coef_[0], "odds ratio per SD": np.exp(lm.coef_[0])},
                         index=MODELS_LOGIT["R0_CHY"]).sort_values("coef (per SD)", key=np.abs, ascending=False)
        log("standardized coefficients of R0_CHY (positive: more likely HD):")
        log_table(C, "coefficients_R0_CHY", 3)

        header("5. FINAL TREES ON THE WHOLE BAND")
        for name in ["R0", "CH", "R0_CH"]:
            cols = MODELS[name]
            X = F[cols].to_numpy(dtype=float)
            d, leaf, cvs = select_tree(X, yb, g, RANDOM_STATE)
            m = tree_model(d, leaf).fit(X, ys)
            nd = rf.draw_tree(m, F, cols, ys, f"G2_tree_{name}.png")
            log(f"--- {name}: depth {d}, min leaf {leaf}, CV balanced accuracy {cvs:.4f}, "
                f"{m.get_n_leaves()} leaves ({nd} displayed) ---")
            log(export_text(m, feature_names=list(cols), decimals=3, show_weights=False))
            log_table(rf.leaves_table(m, F, cols, ys).drop(columns=["LS %", "share_of_all_LS_%"]),
                      f"leaves_{name}", 1)
    finally:
        with open(os.path.join(OUT_DIR, "rq3_option2_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()