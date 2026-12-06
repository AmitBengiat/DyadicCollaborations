#!/usr/bin/env python3
"""
Paper 4a -- RQ3, option 1: does anything known at formation predict the level-free
SHAPE of the lifecycle trajectory (S1 decline after an early peak, S2 rise then
decline, S3 sustained rise)?  The shapes cut across the level clusters (ARI 0.017),
so this asks about the course of the collaboration, not its level.

SAMPLE: the complete trajectories (observed at every age 0-15) with a shape label in
round1_4a_noadvisor/A1_shape_labels.csv, matched to rq3_tree/rq3_features.csv by the
dyad key (min, max) (dyads formed before 1950 are not in the features file).

MODELS (three classes S1 / S2 / S3), as in option 2:
  R0      log10 r(0) only
  CH      partners' characteristics (B_noyear)
  CHY     CH + year of formation
  R0_CH   log10 r(0) + CH            <- key comparison: R0_CH vs R0
  R0_CHY  log10 r(0) + CH + year
  CART (class_weight balanced; depth 1-4, min leaf 2% / 5% by inner grouped CV) and
  multinomial logistic regression (standardized; BFS depth left out).
  Nested grouped CV by the senior partner (5 outer folds x REPEATS), balanced accuracy
  and macro one-vs-rest ROC AUC, paired differences on the same folds.
  Likelihood-ratio tests and McFadden's pseudo-R2 on the full sample (p optimistic:
  a senior can appear in several dyads).
WITHIN CLUSTERS: R0 vs R0_CH and R0_CHY within LS and within MR separately (the level
  is then held roughly fixed); HD is too small for this and is only described.
ALSO: shape by cluster (check against the paper: S1 = 21% of LS, 58% of HD),
  Kruskal-Wallis eta2 of the features across shapes, shape shares by quintile.

Needs rq3_figures.py (feature lists and names), rq3_tree/rq3_features.csv from
rq3_tree.py, and A1_shape_labels.csv from round1_4a_noadvisor.py; all three are
searched in the whole project (or set their paths at the top). No Neo4j. Runs in about 15-30 minutes (nested CV on ~58,000 dyads).
Put this file anywhere in the project (e.g. 4a or 4a\\Decision_Tree) and press Run.

Output (folder rq3_option1/ next to this script):
  rq3_option1_report.txt          <- send this
  H1_cv_scores.png                CV balanced accuracy and AUC by model (all, LS, MR)
  H2_shape_by_feature.png         shape shares by quintile of the main features
  *.csv                           the tables behind them
"""

import os
import importlib.util

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from scipy.stats import kruskal, chi2
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, log_loss

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "rq3_option1")
SHAPE_CSV    = r""   # A1_shape_labels.csv; empty = search the project
FEATURES_CSV = r""   # rq3_tree\rq3_features.csv; empty = search the project
FIGURES_PY   = r""   # rq3_figures.py; empty = search the project
REPLOT_ONLY  = True  # True: redraw H1 and H2 from the saved cv_summary.csv (seconds); False: full run

RANDOM_STATE = 42
REPEATS = 3
REPEATS_WITHIN = 2
DEPTHS = [1, 2, 3, 4]
LEAF_FRACS = [0.02, 0.05]
TOL = 0.01
SHAPES = ["S1", "S2", "S3"]
SHAPE_DESC = {"S1": "decline after an early peak", "S2": "rise then decline", "S3": "sustained rise"}
SHAPE_COLORS = {"S1": "tab:purple", "S2": "tab:gray", "S3": "tab:olive"}
CLUSTERS = ["LS", "MR", "HD"]
EXPECTED_S1 = {"LS": 21, "HD": 58}
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules", "dyad_events",
             "node_events", "node_events_final", "node_events_corrected", "node_summary_corrected"}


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


def _walk_find(name, case_insensitive=False):
    """All files called `name` under the project root, newest first (this script's folder first)."""
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            if f == name or (case_insensitive and f.lower() == name.lower()):
                hits.append(os.path.join(dirpath, f))
    return sorted(hits, key=lambda h: (os.path.dirname(h) != SCRIPT_DIR, -os.path.getmtime(h)))


def _load_rq3_figures():
    path = FIGURES_PY
    if not path:
        hits = _walk_find("rq3_figures.py", case_insensitive=True)
        if not hits:
            raise SystemExit(f"rq3_figures.py not found under {PROJECT_ROOT}; set FIGURES_PY at the top.")
        path = hits[0]
    print(f"rq3_figures.py: {path}", flush=True)
    spec = importlib.util.spec_from_file_location("rq3_figures_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rf = _load_rq3_figures()

CH = list(rf.B_NOYEAR)
CH_LOGIT = [c for c in CH if c not in ("sen_depth", "jun_depth")]
MODELS = {"R0": ["log10_r0"], "CH": CH, "CHY": CH + ["year"],
          "R0_CH": ["log10_r0"] + CH, "R0_CHY": ["log10_r0"] + CH + ["year"]}
MODELS_LOGIT = {"R0": ["log10_r0"], "CH": CH_LOGIT, "CHY": CH_LOGIT + ["year"],
                "R0_CH": ["log10_r0"] + CH_LOGIT, "R0_CHY": ["log10_r0"] + CH_LOGIT + ["year"]}
WITHIN_MODELS = ["R0", "R0_CH", "R0_CHY"]
PAIRS = [("R0_CH", "R0"), ("R0_CHY", "R0"), ("R0_CHY", "R0_CH"), ("CH", "R0"), ("CHY", "CH")]
DESCR = ["log10_r0", "year", "sen_W_pct", "jun_W_pct", "sen_cs", "log_W_ratio"]
KW_FEATS = ["log10_r0", "year", "sen_W", "jun_W", "sen_W_pct", "jun_W_pct", "sen_pubs", "jun_pubs",
            "sen_age", "jun_age", "sen_team", "jun_team", "sen_solo", "jun_solo", "sen_cs", "jun_cs",
            "log_W_ratio", "age_gap", "cs_gap", "newcomer", "both_newcomers"]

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


def find_file(name):
    hits = _walk_find(name)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {PROJECT_ROOT}; set its path at the top.")
    for h in hits[1:]:
        print(f"  (also found, not used: {h})")
    return hits[0]


# ----------------------------------------------------------------------
def tree_model(d, leaf):
    return DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, class_weight="balanced",
                                  random_state=RANDOM_STATE)


def logit_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=10000))


def auc(y, proba, classes):
    return roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes)


def select_tree(X, y, g, seed):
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


def nested_cv(F, y, g, models, repeats, tag):
    rows = []
    for rep in range(repeats):
        seed = RANDOM_STATE + rep
        outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                     .split(np.zeros(len(y)), y, g))
        for name in models:
            X = F[MODELS[name]].to_numpy(dtype=float)
            XL = F[MODELS_LOGIT[name]].to_numpy(dtype=float)
            for k, (tr, te) in enumerate(outer):
                d, leaf, _ = select_tree(X[tr], y[tr], g[tr], seed)
                m = tree_model(d, leaf).fit(X[tr], y[tr])
                rows.append({"sample": tag, "method": "tree", "model": name, "rep": rep, "fold": k,
                             "bal_acc": balanced_accuracy_score(y[te], m.predict(X[te])),
                             "auc": auc(y[te], m.predict_proba(X[te]), m.classes_), "depth": d})
                lm = logit_model().fit(XL[tr], y[tr])
                rows.append({"sample": tag, "method": "logistic", "model": name, "rep": rep, "fold": k,
                             "bal_acc": balanced_accuracy_score(y[te], lm.predict(XL[te])),
                             "auc": auc(y[te], lm.predict_proba(XL[te]), lm.classes_), "depth": np.nan})
            print(f"  [{tag}] repeat {rep + 1}/{repeats}, model {name} done", flush=True)
    return pd.DataFrame(rows)


def summarize(CV):
    return CV.groupby(["sample", "method", "model"]).agg(
        bal_acc_mean=("bal_acc", "mean"), bal_acc_sd=("bal_acc", "std"),
        auc_mean=("auc", "mean"), auc_sd=("auc", "std"), median_depth=("depth", "median"))


def paired(CV, pairs):
    P = []
    for (smp, meth), d in CV.groupby(["sample", "method"]):
        for a, b in pairs:
            da = d[d.model == a].sort_values(["rep", "fold"])
            db = d[d.model == b].sort_values(["rep", "fold"])
            if da.empty or db.empty:
                continue
            for met in ["bal_acc", "auc"]:
                diff = da[met].to_numpy() - db[met].to_numpy()
                P.append({"sample": smp, "method": meth, "comparison": f"{a} - {b}", "metric": met,
                          "mean diff": diff.mean(), "sd": diff.std(ddof=1),
                          "folds better (%)": np.mean(diff > 0) * 100})
    return pd.DataFrame(P).set_index(["sample", "method", "comparison", "metric"])


def leaves_text(m, F, cols, y):
    leaf = m.apply(F[cols].to_numpy(dtype=float))
    rows = []
    for lf in np.unique(leaf):
        msk = leaf == lf
        rows.append({"leaf": lf, "n": int(msk.sum()), "share_%": msk.mean() * 100,
                     **{f"{s} %": np.mean(y[msk] == s) * 100 for s in SHAPES},
                     "predicted": m.classes_[np.argmax(m.tree_.value[lf][0])]})
    return pd.DataFrame(rows).set_index("leaf")


# ----------------------------------------------------------------------
def fig_cv(S):
    samples = [s for s in ["all", "LS", "MR"] if s in S.index.get_level_values(0)]
    fig, axes = plt.subplots(2, len(samples), figsize=(5 * len(samples), 7), squeeze=False)
    for j, smp in enumerate(samples):
        for i, (metric, lab) in enumerate([("bal_acc", "Balanced accuracy"), ("auc", "Macro ROC AUC")]):
            ax = axes[i, j]
            sub = S.loc[smp]
            names = [m for m in MODELS if m in sub.index.get_level_values(1)]
            x = np.arange(len(names))
            for off, (meth, col, mk) in zip([-0.12, 0.12], [("tree", "black", "o"), ("logistic", "tab:gray", "s")]):
                s = sub.loc[meth].reindex(names)
                ax.errorbar(x + off, s[f"{metric}_mean"], yerr=s[f"{metric}_sd"], fmt=mk, color=col,
                            capsize=3, label=meth)
            ax.axhline(1 / 3 if metric == "bal_acc" else 0.5, color="0.6", ls="--", lw=1, label="chance")
            ax.set_xticks(x)
            ax.set_xticklabels(names, fontsize=8)
            ax.set_ylabel(lab)
            ax.set_ylim(0.25, 0.95)
            ax.set_title(f"{'All dyads' if smp == 'all' else smp + ' only'}", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "H1_cv_scores.png"), dpi=200)
    plt.close(fig)


def fig_descr(F, y):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    rows = []
    for ax, f in zip(axes.ravel(), DESCR):
        q = pd.qcut(F[f], 5, duplicates="drop")
        d = pd.DataFrame({"q": q, "x": F[f], "y": y})
        agg = d.groupby("q", observed=True).agg(x=("x", "median"), n=("y", "size"))
        for s in SHAPES:
            agg[f"{s} %"] = d.assign(v=(d["y"] == s)).groupby("q", observed=True)["v"].mean() * 100
            ax.plot(agg["x"], agg[f"{s} %"], marker="o", color=SHAPE_COLORS[s], label=f"{s}: {SHAPE_DESC[s]}")
        ax.set_xlabel(rf.NICE.get(f, f) + " (quintile median)")
        ax.set_ylabel("Share of dyads (%)")
        ax.set_ylim(0, 80)
        if f == "year":
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
        ax.spines[["top", "right"]].set_visible(False)
        rows.append(agg.assign(feature=f).reset_index(drop=True))
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "H2_shape_by_feature.png"), dpi=200)
    plt.close(fig)
    return pd.concat(rows)


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        header("1. SAMPLE")
        spath = SHAPE_CSV or find_file("A1_shape_labels.csv")
        log(f"shape labels: {spath}")
        L = pd.read_csv(spath)
        L["lo"] = L[["a_idx", "b_idx"]].min(axis=1).astype("int64")
        L["hi"] = L[["a_idx", "b_idx"]].max(axis=1).astype("int64")
        fpath = FEATURES_CSV or find_file("rq3_features.csv")
        log(f"features: {fpath}")
        F = pd.read_csv(fpath)
        F["lo"] = F[["sen_node", "jun_node"]].min(axis=1).astype("int64")
        F["hi"] = F[["sen_node", "jun_node"]].max(axis=1).astype("int64")
        log(f"shape labels: {len(L):,} dyads; features: {len(F):,} dyads")
        F = F.merge(L[["lo", "hi", "cluster", "shape_dtw"]].rename(columns={"cluster": "cluster_shape_file"}),
                    on=["lo", "hi"], how="inner").reset_index(drop=True)
        log(f"matched: {len(F):,} (labels without features, e.g. formed before 1950: {len(L) - len(F):,})")
        agree = np.mean(F["cluster"].astype(str) == F["cluster_shape_file"].astype(str)) * 100
        log(f"cluster label agreement between the two files: {agree:.2f}%"
            + ("" if agree == 100 else "  <-- NOT 100%, send this output"))
        y = F["shape_dtw"].astype(str).to_numpy()
        g = F["sen_node"].to_numpy()
        cl = F["cluster"].astype(str).to_numpy()
        log("shape shares (%): " + ", ".join(f"{s} ({SHAPE_DESC[s]}) {np.mean(y == s) * 100:.1f}" for s in SHAPES))
        ct = pd.crosstab(pd.Series(cl, name="cluster"), pd.Series(y, name="shape")).reindex(
            index=CLUSTERS, columns=SHAPES, fill_value=0)
        log_table(ct, "shape_by_cluster_n", 0)
        pct = ct.div(ct.sum(axis=1), axis=0) * 100
        log_table(pct, "shape_by_cluster_pct", 1)
        ok = all(abs(pct.loc[c, "S1"] - v) < 1.0 for c, v in EXPECTED_S1.items())
        log("check against the paper (S1 = 21% of LS, 58% of HD): " + ("OK" if ok else "MISMATCH"))
        na = F[[c for c in set(sum(MODELS_LOGIT.values(), []))]].isna().sum()
        if na.any():
            log("missing values in logistic features (filled with the median): " + na[na > 0].to_string())
            for c in na[na > 0].index:
                F[c] = F[c].fillna(F[c].median())

        if REPLOT_ONLY:
            header("REPLOT ONLY: H1 from the saved cv_summary.csv, H2 recomputed")
            fig_descr(F, y)
            fig_cv(pd.read_csv(os.path.join(OUT_DIR, "cv_summary.csv"), index_col=[0, 1, 2]))
            log("H1_cv_scores.png and H2_shape_by_feature.png redrawn")
            return

        header("2. CHARACTERIZATION: FEATURES ACROSS SHAPES")
        rows = {}
        for f in KW_FEATS:
            x = F[f].to_numpy(dtype=float)
            okx = ~np.isnan(x)
            H, p = kruskal(*[x[okx & (y == s)] for s in SHAPES])
            n = okx.sum()
            rows[f] = {**{f"median {s}": np.median(x[okx & (y == s)]) for s in SHAPES},
                       "eta2": (H - len(SHAPES) + 1) / (n - len(SHAPES)), "p": p}
        K = pd.DataFrame(rows).T.sort_values("eta2", ascending=False)
        log("eta2: small >= 0.01, medium >= 0.06, large >= 0.14 (newcomer flags: medians are 0/1)")
        log_table(K, "kw_by_shape", 4)
        D = fig_descr(F, y)
        D.to_csv(os.path.join(OUT_DIR, "shape_by_feature.csv"), index=False)

        header(f"3. NESTED GROUPED CV, ALL DYADS ({REPEATS} repeats x 5 folds)")
        CV = [nested_cv(F, y, g, list(MODELS), REPEATS, "all")]
        header(f"4. NESTED GROUPED CV WITHIN LS AND MR ({REPEATS_WITHIN} repeats x 5 folds)")
        for c in ["LS", "MR"]:
            msk = cl == c
            Fc = F[msk].reset_index(drop=True)
            log(f"{c}: {msk.sum():,} dyads; shape shares (%): " +
                ", ".join(f"{s} {np.mean(y[msk] == s) * 100:.1f}" for s in SHAPES))
            CV.append(nested_cv(Fc, y[msk], g[msk], WITHIN_MODELS, REPEATS_WITHIN, c))
        CV = pd.concat(CV)
        CV.to_csv(os.path.join(OUT_DIR, "cv_folds.csv"), index=False)
        S = summarize(CV)
        log_table(S, "cv_summary", 4)
        log("paired differences on the same folds:")
        log_table(paired(CV, PAIRS), "paired_differences", 4)
        fig_cv(S)

        header("5. LIKELIHOOD-RATIO TESTS (multinomial logistic, all dyads)")
        classes = np.array(SHAPES)
        cnt = np.array([np.sum(y == s) for s in SHAPES])
        ll0 = float(np.sum(cnt * np.log(cnt / cnt.sum())))
        ll, npar = {"null": ll0}, {"null": 0}
        fits = {}
        for name, cols in MODELS_LOGIT.items():
            X = F[cols].to_numpy(dtype=float)
            m = logit_model().fit(X, y)
            fits[name] = m
            ll[name] = -log_loss(y, m.predict_proba(X), labels=m.classes_, normalize=False)
            npar[name] = len(cols) * (len(classes) - 1)
        T = []
        for a, b in [("R0", "null"), ("CH", "null"), ("CHY", "CH"), ("R0_CH", "R0"),
                     ("R0_CHY", "R0_CH"), ("R0_CHY", "R0")]:
            stat = 2 * (ll[a] - ll[b])
            df = npar[a] - npar[b]
            T.append({"model": a, "vs": b, "LR chi2": stat, "df": df, "p": chi2.sf(stat, df),
                      "McFadden R2 (model)": 1 - ll[a] / ll0})
        log_table(pd.DataFrame(T).set_index(["model", "vs"]), "lr_tests", 4)
        lm = fits["R0_CHY"].named_steps["logisticregression"]
        C = pd.DataFrame(lm.coef_.T, index=MODELS_LOGIT["R0_CHY"], columns=[f"coef {c}" for c in lm.classes_])
        C["max |coef|"] = C.abs().max(axis=1)
        log("standardized coefficients of R0_CHY (per SD; multinomial, one column per shape):")
        log_table(C.sort_values("max |coef|", ascending=False), "coefficients_R0_CHY", 3)

        header("6. FINAL TREES ON ALL DYADS (text)")
        for name in ["R0", "R0_CH"]:
            cols = MODELS[name]
            X = F[cols].to_numpy(dtype=float)
            d, leaf, cvs = select_tree(X, y, g, RANDOM_STATE)
            m = tree_model(d, leaf).fit(X, y)
            log(f"--- {name}: depth {d}, min leaf {leaf:,}, CV balanced accuracy {cvs:.4f}, "
                f"{m.get_n_leaves()} leaves ---")
            log(export_text(m, feature_names=list(cols), decimals=3, show_weights=False))
            log_table(leaves_text(m, F, cols, y), f"leaves_{name}", 1)
    finally:
        rname = "rq3_option1_report_replot.txt" if REPLOT_ONLY else "rq3_option1_report.txt"
        with open(os.path.join(OUT_DIR, rname), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()