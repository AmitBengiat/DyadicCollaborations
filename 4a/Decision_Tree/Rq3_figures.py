#!/usr/bin/env python3
"""
Paper 4a -- RQ3, part 2: figures for deciding on the RQ3 analysis (for the advisor).

Reads the outputs of rq3_tree.py (folder rq3_tree/ next to this script):
  rq3_features.csv, cv_grid.csv, summary.csv, importance_B.csv, importance_D.csv
reproduces the same train / test split (StratifiedGroupKFold by senior, seed 42) and the
same trees (A, B, C, B_raw, D; same CV-selection rule), checks them against summary.csv,
and adds three variants that the advisor may mean by "a run without r(0)":
  B_noyear       B without the year of formation (own grouped CV, same selection rule)
  B_d3           B at depth 3 (best minimum leaf at depth 3 in the CV grid of B)
  B_noyear_d3    B_noyear at depth 3
No Neo4j. Runs in about a minute.

Put this file in 4a\\Decision_Tree and press Run.

Output (folder rq3_figures/ next to this script):
  rq3_figures_report.txt         <- send this
  F1_model_comparison.png        balanced accuracy and per-class recall of every tree
  F2_depth_curve.png             accuracy vs depth, B and B_noyear (CV and test)
  F3_shares_by_r0.png            cluster shares by r(0), with the thresholds of tree A
  F4_tree_A.png, F4_tree_B_d3.png, F4_tree_B_noyear_d3.png   clean trees
  F5_confusion.png               row-normalized confusion matrices
  F6_shares_by_W_pct.png         HD and MR shares by senior x junior output percentile
  F7_importance.png              permutation importance, B / D / B_noyear
  *.csv                          the tables behind the figures
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.inspection import permutation_importance

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IN_DIR = os.path.join(SCRIPT_DIR, "rq3_tree")
OUT_DIR = os.path.join(SCRIPT_DIR, "rq3_figures")

RANDOM_STATE = 42
DEPTHS = [2, 3, 4, 5]
LEAF_FRACS = [0.005, 0.01, 0.02]
TOL = 0.01
GROUPS = ["LS", "MR", "HD"]
COLORS = {"LS": "tab:blue", "MR": "tab:orange", "HD": "tab:red"}
MIN_CELL = 50          # F6: cells with fewer dyads are left blank
MIN_BIN = 30           # F3: r(0) bins with fewer dyads are dropped

PCT = ["sen_W_pct", "jun_W_pct", "sen_pubs_pct", "jun_pubs_pct", "sen_age_pct", "jun_age_pct",
       "sen_team_pct", "jun_team_pct"]
RAW = ["sen_W", "jun_W", "sen_pubs", "jun_pubs", "sen_age", "jun_age", "sen_team", "jun_team"]
STATIC = ["sen_solo", "jun_solo", "sen_cs", "jun_cs", "sen_depth", "jun_depth"]
REL = ["log_W_ratio", "log_pub_ratio", "age_gap", "cs_gap", "newcomer", "both_newcomers"]
B = PCT + STATIC + REL + ["year"]
W_BASED = {"sen_W_pct", "jun_W_pct", "log_W_ratio", "newcomer", "both_newcomers"}
SETS = {"A": ["log10_r0"], "B": B, "C": B + ["log10_r0"],
        "B_raw": RAW + STATIC + REL + ["year"], "D": [c for c in B if c not in W_BASED]}
B_NOYEAR = [c for c in B if c != "year"]

NICE = {
    "sen_W_pct": "Senior output (pct)", "jun_W_pct": "Junior output (pct)",
    "sen_pubs_pct": "Senior publications (pct)", "jun_pubs_pct": "Junior publications (pct)",
    "sen_age_pct": "Senior academic age (pct)", "jun_age_pct": "Junior academic age (pct)",
    "sen_team_pct": "Senior team size (pct)", "jun_team_pct": "Junior team size (pct)",
    "sen_W": "Senior output", "jun_W": "Junior output", "sen_pubs": "Senior publications",
    "jun_pubs": "Junior publications", "sen_age": "Senior academic age", "jun_age": "Junior academic age",
    "sen_team": "Senior team size", "jun_team": "Junior team size",
    "sen_solo": "Senior solo share", "jun_solo": "Junior solo share",
    "sen_cs": "Senior CS score", "jun_cs": "Junior CS score",
    "sen_depth": "Senior BFS depth", "jun_depth": "Junior BFS depth",
    "log_W_ratio": "log output ratio (sen/jun)", "log_pub_ratio": "log publication ratio (sen/jun)",
    "age_gap": "Age gap (sen - jun)", "cs_gap": "CS-score gap (sen - jun)",
    "newcomer": "Junior is a newcomer", "both_newcomers": "Both are newcomers",
    "year": "Formation year", "log10_r0": "log10 r(0)",
}
DESC = {"A": "A\nr(0) only", "C": "C\nB + r(0)", "B_raw": "B_raw\nraw counts", "B": "B\npercentiles (main)",
        "D": "D\nB without W", "B_noyear": "B_noyear\nB without year", "B_d3": "B_d3\nB at depth 3",
        "B_noyear_d3": "B_noyear_d3\nno year, depth 3"}
ORDER = ["A", "C", "B_raw", "B", "D", "B_noyear", "B_d3", "B_noyear_d3"]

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
# Trees (same rules as rq3_tree.py)
# ----------------------------------------------------------------------
def grouped_cv(X, y, groups, depth, leaf):
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    ba, f1 = [], []
    for tr, va in sg.split(X, y, groups):
        m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight="balanced",
                                   random_state=RANDOM_STATE).fit(X[tr], y[tr])
        p = m.predict(X[va])
        ba.append(balanced_accuracy_score(y[va], p))
        f1.append(f1_score(y[va], p, average="macro"))
    return float(np.mean(ba)), float(np.std(ba)), float(np.mean(f1))


def run_grid(tag, cols, F, y, groups, tr):
    X = F[cols].to_numpy(dtype=float)
    rows = []
    for d in DEPTHS:
        for fr in LEAF_FRACS:
            leaf = max(1, int(fr * len(tr)))
            ba, sd, f1 = grouped_cv(X[tr], y[tr], groups[tr], d, leaf)
            rows.append({"tree": tag, "max_depth": d, "min_leaf_frac": fr, "min_leaf": leaf,
                         "cv_bal_acc": ba, "cv_bal_acc_sd": sd, "cv_macro_f1": f1})
    return pd.DataFrame(rows)


def choose(G):
    best = G["cv_bal_acc"].max()
    ok = G[G["cv_bal_acc"] >= best - TOL].sort_values(["max_depth", "min_leaf_frac"], ascending=[True, False])
    return ok.iloc[0]


def best_at_depth(G, d):
    g = G[G["max_depth"] == d]
    return g.sort_values(["cv_bal_acc", "min_leaf_frac"], ascending=[False, False]).iloc[0]


def fit(F, cols, row, y, tr):
    X = F[cols].to_numpy(dtype=float)
    return DecisionTreeClassifier(max_depth=int(row["max_depth"]), min_samples_leaf=int(row["min_leaf"]),
                                  class_weight="balanced", random_state=RANDOM_STATE).fit(X[tr], y[tr])


def evaluate(tag, m, F, cols, row, y, te):
    p = m.predict(F[cols].to_numpy(dtype=float)[te])
    return {"tree": tag, "n_features": len(cols), "depth": int(m.get_depth()), "leaves": int(m.get_n_leaves()),
            "min_leaf": int(row["min_leaf"]), "cv_bal_acc": float(row["cv_bal_acc"]),
            "test_bal_acc": balanced_accuracy_score(y[te], p),
            "test_macro_f1": f1_score(y[te], p, average="macro"),
            **{f"recall_{g}": r for g, r in zip(GROUPS, recall_score(y[te], p, labels=GROUPS, average=None))}}


def leaf_rules(tree, names):
    t = tree.tree_
    rules = {}

    def walk(node, bounds):
        if t.children_left[node] == -1:
            parts = []
            for f, (lo, hi) in bounds.items():
                if lo is not None and hi is not None:
                    parts.append(f"{lo:.5g} < {f} <= {hi:.5g}")
                elif lo is not None:
                    parts.append(f"{f} > {lo:.5g}")
                else:
                    parts.append(f"{f} <= {hi:.5g}")
            rules[node] = " AND ".join(parts) if parts else "(all)"
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        lo, hi = bounds.get(f, (None, None))
        b = dict(bounds)
        b[f] = (lo, thr if hi is None else min(hi, thr))
        walk(t.children_left[node], b)
        b = dict(bounds)
        b[f] = (thr if lo is None else max(lo, thr), hi)
        walk(t.children_right[node], b)

    walk(0, {})
    return rules


def leaves_table(m, F, cols, y):
    rules = leaf_rules(m, cols)
    leaf = m.apply(F[cols].to_numpy(dtype=float))
    rows = []
    for lf, rule in rules.items():
        msk = leaf == lf
        if not msk.any():
            continue
        yy = y[msk]
        rows.append({"leaf": lf, "n": int(msk.sum()), "share_of_dyads_%": msk.mean() * 100,
                     **{f"{g} %": np.mean(yy == g) * 100 for g in GROUPS},
                     **{f"share_of_all_{g}_%": (yy == g).sum() / max((y == g).sum(), 1) * 100 for g in GROUPS},
                     "predicted": m.classes_[np.argmax(m.tree_.value[lf][0])], "rule": rule})
    return pd.DataFrame(rows).sort_values("HD %", ascending=False).set_index("leaf")


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def node_label(f, thr):
    name = NICE.get(f, f)
    if f == "log10_r0":
        return f"r(0) \u2264 {10 ** thr:.3f}"
    if f in ("newcomer", "both_newcomers"):
        return f"{name}?"
    if f == "year":
        return f"{name}\n\u2264 {int(np.floor(thr))}"
    if f.endswith("_pct"):
        return f"{name}\n\u2264 {thr:.1f}"
    return f"{name}\n\u2264 {thr:.3g}"


def draw_tree(m, F, cols, y, fname):
    """Clean tree. Sibling leaves with the same predicted pattern are merged for display
    (the split does not change the prediction); returns the number of displayed leaves."""
    t = m.tree_
    X = F[cols].to_numpy(dtype=float)
    path = m.decision_path(X).tocsc()
    pred = {n: m.classes_[np.argmax(t.value[n][0])] for n in range(t.node_count)}
    disp = set()

    def collapse(n):
        if t.children_left[n] == -1:
            disp.add(n)
            return True
        l, r = t.children_left[n], t.children_right[n]
        a, b = collapse(l), collapse(r)
        if a and b and pred[l] == pred[r]:
            disp.discard(l)
            disp.discard(r)
            disp.add(n)
            return True
        return False

    collapse(0)
    pos, dep, order = {}, {}, []

    def dfs(n, d):
        dep[n] = d
        if n in disp:
            pos[n] = float(len(order))
            order.append(n)
            return pos[n]
        a = dfs(t.children_left[n], d + 1)
        b = dfs(t.children_right[n], d + 1)
        pos[n] = (a + b) / 2
        return pos[n]

    dfs(0, 0)
    n_all = len(y)
    n_hd = max((y == "HD").sum(), 1)
    base_hd = np.mean(y == "HD") * 100
    nl, md = len(order), max(dep.values())
    fig, ax = plt.subplots(figsize=(max(7.0, 2.5 * nl), 1.9 * (md + 1)))

    for n in pos:
        if n in disp:
            continue
        f = cols[t.feature[n]]
        binary = f in ("newcomer", "both_newcomers")
        for c, lab in [(t.children_left[n], "no" if binary else "yes"),
                       (t.children_right[n], "yes" if binary else "no")]:
            ax.plot([pos[n], pos[c]], [-dep[n], -dep[c]], color="0.6", lw=1, zorder=1)
            ax.text((pos[n] + pos[c]) / 2, (-dep[n] - dep[c]) / 2, lab, fontsize=7.5, color="0.35",
                    ha="center", va="center", zorder=2,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
        ax.text(pos[n], -dep[n], node_label(f, t.threshold[n]), fontsize=8.5, ha="center", va="center",
                zorder=3, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.4"))

    for n in order:
        msk = path[:, n].toarray().ravel() > 0
        yy = y[msk]
        sh = {g: np.mean(yy == g) * 100 if msk.any() else 0.0 for g in GROUPS}
        txt = (f"n = {msk.sum():,} ({msk.sum() / n_all * 100:.1f}%)\n"
               f"LS {sh['LS']:.1f} | MR {sh['MR']:.1f} | HD {sh['HD']:.1f} %\n"
               f"HD \u00d7{sh['HD'] / base_hd:.1f} of base; {(yy == 'HD').sum() / n_hd * 100:.1f}% of all HD")
        x, yv = pos[n], -dep[n]
        ax.text(x, yv + 0.05, txt, fontsize=7.5, ha="center", va="center", zorder=3,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=COLORS[pred[n]], lw=2))
        left = x - 0.42
        for g in GROUPS:
            w = 0.84 * sh[g] / 100
            ax.add_patch(Rectangle((left, yv - 0.2), w, 0.07, color=COLORS[g], zorder=3))
            left += w

    ax.legend(handles=[Patch(color=COLORS[g], label=g) for g in GROUPS], loc="upper right", fontsize=8,
              frameon=False, title="Pattern (box edge = predicted)", title_fontsize=8)
    ax.set_xlim(-0.6, nl - 0.4)
    ax.set_ylim(-md - 0.4, 0.45)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=200)
    plt.close(fig)
    return nl


def fig_models(R):
    R = R.reindex([t for t in ORDER if t in R.index])
    x = np.arange(len(R))
    fig, ax = plt.subplots(figsize=(14, 5.2))
    bars = [("test_bal_acc", "Balanced accuracy", "0.3")] + [(f"recall_{g}", f"Recall {g}", COLORS[g]) for g in GROUPS]
    for i, (c, lab, col) in enumerate(bars):
        b = ax.bar(x + (i - 1.5) * 0.2, R[c], 0.2, color=col, label=lab)
        if c == "test_bal_acc":
            for rect, v in zip(b, R[c]):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center",
                        va="bottom", fontsize=8)
    ax.axhline(1 / 3, color="0.5", ls="--", lw=1, label="Majority-class baseline")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{DESC[t]}\n{int(R.loc[t, 'leaves'])} leaves" for t in R.index], fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test score")
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "F1_model_comparison.png"), dpi=200)
    plt.close(fig)


def fig_depth(DC, R):
    a_test = R.loc["A", "test_bal_acc"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for tag, col in [("B", "black"), ("B_noyear", "tab:gray")]:
        d = DC[DC["tree"] == tag]
        ax.errorbar(d["depth"], d["cv_bal_acc"], yerr=d["cv_bal_acc_sd"], color=col, marker="o",
                    capsize=3, label=f"{tag}, CV")
        ax.plot(d["depth"], d["test_bal_acc"], color=col, marker="s", ls="--", label=f"{tag}, test")
        ax.plot(R.loc[tag, "depth"], R.loc[tag, "test_bal_acc"], color=col, marker="*", ms=15, ls="none",
                label=f"{tag}, selected tree (test)")
    ax.axhline(a_test, color="tab:purple", ls=":", lw=1.5, label="A (r(0) only), test")
    ax.axhline(1 / 3, color="0.6", ls="--", lw=1, label="Majority-class baseline")
    ax.set_xticks(DEPTHS)
    ax.set_xlabel("Maximum depth")
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0.3, 0.9)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.06))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "F2_depth_curve.png"), dpi=200)
    plt.close(fig)


def fig_r0(F, y, thresholds):
    lr = F["log10_r0"].to_numpy()
    lo = np.floor(np.quantile(lr, 0.001) * 10) / 10
    hi = np.ceil(np.quantile(lr, 0.999) * 10) / 10
    edges = np.arange(lo, hi + 0.1001, 0.1)
    b = pd.cut(lr, edges, include_lowest=True, labels=False)
    df = pd.DataFrame({"bin": b, "cl": y}).dropna()
    T = df.groupby("bin")["cl"].value_counts().unstack(fill_value=0).reindex(columns=GROUPS, fill_value=0)
    T["n"] = T[GROUPS].sum(axis=1)
    T = T[T["n"] >= MIN_BIN]
    T["log10_r0_mid"] = edges[T.index.astype(int)] + 0.05
    for g in GROUPS:
        T[f"{g} %"] = T[g] / T["n"] * 100
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.stackplot(T["log10_r0_mid"], *[T[f"{g} %"] for g in GROUPS], colors=[COLORS[g] for g in GROUPS],
                 labels=GROUPS, alpha=0.85)
    a2.bar(T["log10_r0_mid"], T["n"], width=0.09, color="0.5")
    a2.set_yscale("log")
    for th in thresholds:
        for ax in (a1, a2):
            ax.axvline(th, color="black", ls="--", lw=1)
        a1.text(th, 102, f"r(0) = {10 ** th:.3f}", ha="center", va="bottom", fontsize=8)
    a1.set_ylim(0, 100)
    a1.set_ylabel("Share of dyads (%)")
    a1.legend(loc="center left", fontsize=8, frameon=False)
    a2.set_ylabel("Dyads")
    a2.set_xlabel("log10 r(0)")
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "F3_shares_by_r0.png"), dpi=200)
    plt.close(fig)
    return T


def fig_confusion(cms):
    fig, axes = plt.subplots(1, len(cms), figsize=(4 * len(cms), 4))
    for ax, (tag, cm) in zip(axes, cms.items()):
        rn = cm / cm.sum(axis=1, keepdims=True) * 100
        ax.imshow(rn, cmap="Greys", vmin=0, vmax=100)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{rn[i, j]:.1f}%\n({cm[i, j]:,})", ha="center", va="center", fontsize=8,
                        color="white" if rn[i, j] > 55 else "black")
        ax.set_xticks(range(3))
        ax.set_xticklabels(GROUPS)
        ax.set_yticks(range(3))
        ax.set_yticklabels(GROUPS)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(DESC[tag].replace("\n", ": "), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "F5_confusion.png"), dpi=200)
    plt.close(fig)


def fig_wpct(F, y):
    edges = np.arange(0, 101, 10)
    sb = pd.cut(F["sen_W_pct"], edges, include_lowest=True, labels=False)
    jb = pd.cut(F["jun_W_pct"], edges, include_lowest=True, labels=False)
    df = pd.DataFrame({"s": sb, "j": jb, "HD": y == "HD", "MR": y == "MR"})
    n = df.pivot_table(index="s", columns="j", values="HD", aggfunc="size").reindex(
        index=range(10), columns=range(10)).fillna(0)
    out = {"n": n}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, g, cmap in zip(axes, ["HD", "MR"], ["Reds", "Oranges"]):
        sh = df.pivot_table(index="s", columns="j", values=g, aggfunc="mean").reindex(
            index=range(10), columns=range(10)) * 100
        sh = sh.where(n >= MIN_CELL)
        out[g] = sh
        im = ax.imshow(sh.to_numpy(), origin="lower", cmap=cmap, vmin=0)
        for i in range(10):
            for j in range(10):
                v = sh.iloc[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                            color="white" if v > np.nanmax(sh.to_numpy()) * 0.6 else "black")
        labs = [f"{e}-{e + 10}" for e in edges[:-1]]
        ax.set_xticks(range(10))
        ax.set_xticklabels(labs, rotation=45, fontsize=7)
        ax.set_yticks(range(10))
        ax.set_yticklabels(labs, fontsize=7)
        ax.set_xlabel("Junior output percentile (cohort)")
        ax.set_ylabel("Senior output percentile (cohort)")
        ax.set_title(f"{g} share (%)", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "F6_shares_by_W_pct.png"), dpi=200)
    plt.close(fig)
    return out


def fig_importance(imps):
    fig, axes = plt.subplots(1, len(imps), figsize=(5.2 * len(imps), 4.8))
    for ax, (tag, I) in zip(axes, imps.items()):
        I = I.sort_values("importance", ascending=False).head(10).iloc[::-1]
        ax.barh([NICE.get(f, f) for f in I.index], I["importance"], xerr=I["sd"], color="0.45", capsize=2)
        ax.set_xlabel("Drop in test balanced accuracy")
        ax.set_title(DESC[tag].replace("\n", ": "), fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "F7_importance.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        header("1. INPUTS AND SPLIT")
        F = pd.read_csv(os.path.join(IN_DIR, "rq3_features.csv"))
        G_all = pd.read_csv(os.path.join(IN_DIR, "cv_grid.csv"))
        S = pd.read_csv(os.path.join(IN_DIR, "summary.csv"), index_col=0)
        y = F["cluster"].astype(str).to_numpy()
        groups = F["sen_node"].to_numpy()
        sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        tr, te = next(sg.split(np.zeros(len(F)), y, groups))
        log(f"dyads {len(F):,}; train {len(tr):,}, test {len(te):,}; "
            f"seniors in both: {len(set(groups[tr]) & set(groups[te]))}")
        log("cluster shares (%): " + ", ".join(f"{g} {np.mean(y == g) * 100:.2f}" for g in GROUPS))

        header("2. REPRODUCING THE TREES OF rq3_tree.py")
        models, results = {}, []
        for tag, cols in SETS.items():
            row = choose(G_all[G_all["tree"] == tag])
            m = fit(F, cols, row, y, tr)
            r = evaluate(tag, m, F, cols, row, y, te)
            models[tag] = (m, cols)
            results.append(r)
            diff = abs(r["test_bal_acc"] - S.loc[tag, "test_bal_acc"])
            log(f"{tag:<6} depth {r['depth']}, leaves {r['leaves']}, test bal. acc. {r['test_bal_acc']:.4f} "
                f"(summary.csv {S.loc[tag, 'test_bal_acc']:.4f}; {'OK' if diff < 1e-9 else 'MISMATCH'})")

        header("3. NEW VARIANTS")
        G_ny = run_grid("B_noyear", B_NOYEAR, F, y, groups, tr)
        G_ny.to_csv(os.path.join(OUT_DIR, "cv_grid_B_noyear.csv"), index=False)
        log("[CV grid, B_noyear]")
        log(G_ny.drop(columns="tree").round(4).to_string(index=False))
        G_B = G_all[G_all["tree"] == "B"]
        variants = {"B_noyear": (B_NOYEAR, choose(G_ny)),
                    "B_d3": (B, best_at_depth(G_B, 3)),
                    "B_noyear_d3": (B_NOYEAR, best_at_depth(G_ny, 3))}
        for tag, (cols, row) in variants.items():
            m = fit(F, cols, row, y, tr)
            r = evaluate(tag, m, F, cols, row, y, te)
            models[tag] = (m, cols)
            results.append(r)
            log(f"{tag}: depth {r['depth']}, min leaf {r['min_leaf']:,}, leaves {r['leaves']}, "
                f"CV {r['cv_bal_acc']:.4f}, test {r['test_bal_acc']:.4f}")
        R = pd.DataFrame(results).set_index("tree").reindex(ORDER)
        log_table(R, "summary_all", 4)
        fig_models(R)

        header("4. ACCURACY BY DEPTH (best minimum leaf at each depth)")
        dc = []
        for tag, cols, G in [("B", B, G_B), ("B_noyear", B_NOYEAR, G_ny)]:
            for d in DEPTHS:
                row = best_at_depth(G, d)
                m = fit(F, cols, row, y, tr)
                p = m.predict(F[cols].to_numpy(dtype=float)[te])
                dc.append({"tree": tag, "depth": d, "min_leaf": int(row["min_leaf"]), "leaves": m.get_n_leaves(),
                           "cv_bal_acc": row["cv_bal_acc"], "cv_bal_acc_sd": row["cv_bal_acc_sd"],
                           "test_bal_acc": balanced_accuracy_score(y[te], p),
                           "test_recall_HD": recall_score(y[te], p, labels=["HD"], average=None)[0]})
        DC = pd.DataFrame(dc)
        log_table(DC.set_index(["tree", "depth"]), "depth_curve", 4)
        fig_depth(DC, R)

        header("5. CLUSTER SHARES BY r(0) AND THE THRESHOLDS OF TREE A")
        mA = models["A"][0]
        thr = sorted(mA.tree_.threshold[mA.tree_.children_left != -1])
        log("tree A thresholds: " + ", ".join(f"log10 r(0) = {t:.4f} (r(0) = {10 ** t:.4f})" for t in thr))
        T = fig_r0(F, y, thr)
        T.to_csv(os.path.join(OUT_DIR, "shares_by_r0.csv"))
        log(f"bins of 0.1 in log10 r(0) with >= {MIN_BIN} dyads: {len(T)} (table: shares_by_r0.csv)")

        header("6. CLEAN TREES (leaf shares on all dyads, unweighted)")
        for tag in ["A", "B_d3", "B_noyear_d3"]:
            m, cols = models[tag]
            nd = draw_tree(m, F, cols, y, f"F4_tree_{tag}.png")
            log(f"--- {tag} --- ({nd} leaves displayed; sibling leaves with the same prediction merged)")
            log(export_text(m, feature_names=list(cols), decimals=3, show_weights=False))
            log_table(leaves_table(m, F, cols, y), f"leaves_{tag}", 1)

        header("7. CONFUSION MATRICES (test set)")
        cms = {}
        for tag in ["A", "B", "B_d3", "B_noyear"]:
            m, cols = models[tag]
            p = m.predict(F[cols].to_numpy(dtype=float)[te])
            cms[tag] = confusion_matrix(y[te], p, labels=GROUPS)
            log_table(pd.DataFrame(cms[tag], index=[f"true {g}" for g in GROUPS],
                                   columns=[f"pred {g}" for g in GROUPS]), f"confusion_{tag}", 0)
        fig_confusion(cms)

        header("8. HD AND MR SHARES BY SENIOR x JUNIOR OUTPUT PERCENTILE (deciles)")
        W = fig_wpct(F, y)
        for k, v in W.items():
            v.to_csv(os.path.join(OUT_DIR, f"wpct_{k}.csv"))
        log(f"cells with >= {MIN_CELL} dyads: {int((W['n'] >= MIN_CELL).to_numpy().sum())} of 100")
        log_table(W["HD"], "wpct_HD_share", 1)

        header("9. PERMUTATION IMPORTANCE (test set)")
        imps = {}
        for tag in ["B", "D"]:
            imps[tag] = pd.read_csv(os.path.join(IN_DIR, f"importance_{tag}.csv"), index_col=0)
        m, cols = models["B_noyear"]
        imp = permutation_importance(m, F[cols].to_numpy(dtype=float)[te], y[te], scoring="balanced_accuracy",
                                     n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
        I = pd.DataFrame({"importance": imp.importances_mean, "sd": imp.importances_std}, index=cols)
        imps["B_noyear"] = I[I["importance"].abs() > 1e-6].sort_values("importance", ascending=False)
        log_table(imps["B_noyear"], "importance_B_noyear", 4)
        fig_importance(imps)
    finally:
        with open(os.path.join(OUT_DIR, "rq3_figures_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()