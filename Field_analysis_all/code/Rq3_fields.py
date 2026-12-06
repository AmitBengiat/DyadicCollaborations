#!/usr/bin/env python3
"""
Paper 4a -- research fields of the partners (OpenAlex), four analyses.

FIELD OF A RESEARCHER: primary_topic_domain / primary_topic_field = domain and field of the
author's top OpenAlex topic (researcher_stats/researchers_table.parquet, built by
Researcher_descriptive_stats.py). Researchers without topics in OpenAlex (not_found /
no_topics) form their own category "Unknown".

SAMPLE: the 145,573 dyads of rq3_features.csv (rq3_tree.py), the same sample, train / test
split and model definitions as rq3_tree.py, rq3_models.py and rq3_within_senior.py.
Pattern names: LS -> LI (low intensity), MR -> MI (medium), HD -> HI (high).

1. Section 3.1 -- population: primary_topic_domain and primary_topic_field (10 largest + Other
   + Unknown) of the distinct partners of the dyads, by BFS depth.
2. Results 4.3 -- intensity patterns by the SENIOR's domain (4 + Unknown) and field (10 largest
   + Other + Unknown): shares of LI / MI / HI, chi-square and Cramer's V (with and without
   Unknown), and the median team size by field. Figure: stacked bars (FD1_patterns_by_field.png).
3. Appendix -- field fixed effects:
   a. linear probability models of CHY (pooled, SEs clustered by the senior) with and without
      senior-field fixed effects (also senior-domain FE), on all dyads and on the seniors with
      >= 2 dyads; main coefficients side by side.
   b. CART tree B (+ senior domain, one-hot) with the selection rule of rq3_tree.py; test
      scores and permutation importance (the domain dummies are also permuted jointly).
4. Appendix -- field match of the partners: same_domain (main) and same_field (secondary);
   rate in each pattern; added to the pooled linear model and to the within-senior model
   (senior fixed effects). A dyad with an Unknown partner gets same_* = 0 and the dummy
   field_unknown = 1. Robustness: only juniors with >= 50% (and >= 75%) of their career
   publications outside the dyad. The junior's field covers the whole career, so these are
   associations only.

No Neo4j. Runs in a few minutes. Press Run.
Output: rq3_fields/ next to this script (rq3_fields_report.txt <- send this; FD1_*.png; csvs).
"""

import os
import glob
import importlib.util
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore", category=FutureWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "rq3_fields")
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))

FEATURES_CSV = os.path.join(SCRIPT_DIR, "rq3_tree", "rq3_features.csv")
NODE_INDEX = os.path.join(ROOT, "Clastring_latest_version", "dyad_events", "node_index.csv")
DYAD_EVENTS = os.path.join(ROOT, "Clastring_latest_version", "dyad_events", "dyad_events")
RESEARCHERS = os.path.join(ROOT, "researcher_stats", "researchers_table.parquet")
NODE_PARTS = os.path.join(ROOT, "researcher_stats", "cache", "nodes")
RQ3_TREE_PY = os.path.join(SCRIPT_DIR, "Rq3_tree.py")
RQ3_WITHIN_PY = os.path.join(ROOT, "4a", "Rq3_within_senior.py")

TOP_FIELDS = 10
OUTSIDE_SHARES = [0.50, 0.75]
RANDOM_STATE = 42
N_PERM = 5
RENAME = {"LS": "LI", "MR": "MI", "HD": "HI"}
PATTERNS = ["LI", "MI", "HI"]
COLORS = {"LI": "tab:blue", "MI": "tab:orange", "HI": "tab:red"}
UNKNOWN = "Unknown"
MAIN_COEFS = ["sen_W_pct", "jun_W_pct", "newcomer", "year"]
DOMAIN_SHORT = {"Physical Sciences": "Physical", "Health Sciences": "Health",
                "Life Sciences": "Life", "Social Sciences": "Social"}

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)
REP = []


def log(*lines):
    for line in lines:
        print(line, flush=True)
        REP.append(str(line))


def header(t):
    log("", "=" * 100, t, "=" * 100)


def log_table(df, name, digits=3):
    df.to_csv(os.path.join(OUT_DIR, f"{name}.csv"))
    log(f"[{name}]")
    log(df.round(digits).to_string())


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cramers_v(ct):
    """Chi-square test and Cramer's V (plain and bias-corrected, Bergsma 2013) of a contingency table."""
    ct = np.asarray(ct, dtype=float)
    ct = ct[ct.sum(axis=1) > 0][:, ct.sum(axis=0) > 0]
    chi2, p, dof, _ = chi2_contingency(ct, correction=False)
    n = ct.sum()
    r, k = ct.shape
    v = np.sqrt(chi2 / n / (min(r, k) - 1))
    phi2c = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    vc = np.sqrt(phi2c / (min(rc, kc) - 1))
    return {"N": int(n), "chi2": chi2, "df": dof, "p": p, "cramers_V": v, "cramers_V_corrected": vc}


def v_label(v):
    # Cohen (1988) for the smaller dimension = 3 patterns (df* = 2): 0.07 small, 0.21 medium, 0.35 large
    return "negligible" if v < 0.07 else "small" if v < 0.21 else "medium" if v < 0.35 else "large"


def top_with_other(s, top_names):
    return s.where(s.isin(top_names) | (s == UNKNOWN), "Other")


# ======================================================================
# Data
# ======================================================================
def load_data():
    header("0. DATA")
    F = pd.read_csv(FEATURES_CSV)
    F["pattern"] = F["cluster"].map(RENAME)
    log(f"dyads: {len(F):,} ({FEATURES_CSV})")
    log("pattern shares (%): " + ", ".join(f"{p} {np.mean(F['pattern'] == p) * 100:.2f}" for p in PATTERNS))

    ni = pd.read_csv(NODE_INDEX, usecols=["node_idx", "element_id"])
    nodes = pd.unique(np.r_[F["sen_node"].to_numpy(), F["jun_node"].to_numpy()]).astype("int64")
    ni = ni[ni["node_idx"].isin(nodes)]
    parts = sorted(glob.glob(os.path.join(NODE_PARTS, "part_*.parquet")))
    eid_oa = pd.concat([pd.read_parquet(p, columns=["eid", "openalex_id"]) for p in parts], ignore_index=True)
    ni = ni.merge(eid_oa, left_on="element_id", right_on="eid", how="left")
    R = pd.read_parquet(RESEARCHERS, columns=["openalex_id", "oa_status", "primary_topic_domain",
                                              "primary_topic_field", "total_publications"])
    ni = ni.merge(R, on="openalex_id", how="left")
    dup = int(ni["node_idx"].duplicated().sum())
    ni = ni.drop_duplicates("node_idx", keep="first")
    log(f"distinct partners: {len(nodes):,}; matched to the researchers table: "
        f"{ni['openalex_id'].notna().sum():,} (duplicate rows of the same node dropped: {dup})")
    log("OpenAlex status of the partners: " +
        ", ".join(f"{k} {v:,}" for k, v in ni["oa_status"].fillna("unmatched").value_counts().items()))
    for c in ["primary_topic_domain", "primary_topic_field"]:
        ni[c] = ni[c].where(ni["oa_status"] == "ok", UNKNOWN).fillna(UNKNOWN)
    info = ni.set_index("node_idx")

    for role, col in [("sen", "sen_node"), ("jun", "jun_node")]:
        F[f"{role}_domain"] = F[col].map(info["primary_topic_domain"]).fillna(UNKNOWN)
        F[f"{role}_field"] = F[col].map(info["primary_topic_field"]).fillna(UNKNOWN)
        F[f"{role}_total_pubs"] = F[col].map(info["total_publications"])
    log("dyads whose senior has an Unknown field: "
        f"{(F['sen_field'] == UNKNOWN).sum():,} ({(F['sen_field'] == UNKNOWN).mean() * 100:.2f}%); junior: "
        f"{(F['jun_field'] == UNKNOWN).sum():,} ({(F['jun_field'] == UNKNOWN).mean() * 100:.2f}%)")

    # joint works of each dyad over the whole period (one row per joint work in dyad_events)
    keys = pd.DataFrame({"a": np.minimum(F["sen_node"], F["jun_node"]).astype("int64"),
                         "b": np.maximum(F["sen_node"], F["jun_node"]).astype("int64")})
    want = keys.drop_duplicates()
    cnt = []
    for p in sorted(glob.glob(os.path.join(DYAD_EVENTS, "*.parquet"))):
        d = pd.read_parquet(p, columns=["a_idx", "b_idx"])
        a = np.minimum(d["a_idx"], d["b_idx"]).astype("int64")
        b = np.maximum(d["a_idx"], d["b_idx"]).astype("int64")
        g = pd.DataFrame({"a": a, "b": b}).value_counts().rename("n").reset_index()
        cnt.append(g.merge(want, on=["a", "b"]))
    J = pd.concat(cnt).groupby(["a", "b"], as_index=False)["n"].sum()
    keys = keys.merge(J, on=["a", "b"], how="left")
    F["joint_works"] = keys["n"].fillna(0).to_numpy()
    tp = pd.to_numeric(F["jun_total_pubs"], errors="coerce")
    F["jun_outside_share"] = (1 - F["joint_works"] / tp.where(tp > 0)).clip(lower=0)
    log(f"joint works per dyad (dyad_events): median {F['joint_works'].median():.0f}, "
        f"dyads without any: {(F['joint_works'] == 0).sum():,}")
    log("junior's share of career publications (OpenAlex total) outside the dyad: median "
        f"{F['jun_outside_share'].median():.3f}; missing {F['jun_outside_share'].isna().sum():,}")
    return F, info


# ======================================================================
# 1. Population
# ======================================================================
def analysis_population(F, info):
    header("1. SECTION 3.1 -- FIELDS OF THE PARTNERS BY BFS DEPTH (distinct researchers in the dyads)")
    dep = pd.concat([F[["sen_node", "sen_depth"]].set_axis(["node", "depth"], axis=1),
                     F[["jun_node", "jun_depth"]].set_axis(["node", "depth"], axis=1)])
    dep = dep.dropna().drop_duplicates("node").set_index("node")["depth"].astype(int)
    P = pd.DataFrame({"node": pd.unique(np.r_[F["sen_node"], F["jun_node"]])})
    P["depth"] = P["node"].map(dep)
    P["domain"] = P["node"].map(info["primary_topic_domain"]).fillna(UNKNOWN)
    P["field"] = P["node"].map(info["primary_topic_field"]).fillna(UNKNOWN)
    P["depth_lbl"] = P["depth"].map(lambda d: f"depth {int(d)}" if pd.notna(d) else "depth missing")
    log(f"distinct partners: {len(P):,}; by depth: " +
        ", ".join(f"{k} {v:,}" for k, v in P["depth_lbl"].value_counts().sort_index().items()))

    def by_depth(col, order):
        ct = pd.crosstab(P[col], P["depth_lbl"])
        ct["all"] = ct.sum(axis=1)
        ct = ct.reindex(order).fillna(0).astype(int)
        pct = ct / ct.sum() * 100
        out = pd.concat({"n": ct, "%": pct}, axis=1).swaplevel(axis=1).sort_index(axis=1, level=0)
        return out, pct

    dom_order = [d for d in P.loc[P["domain"] != UNKNOWN, "domain"].value_counts().index] + [UNKNOWN]
    D, Dp = by_depth("domain", dom_order)
    log("\nprimary_topic_domain by depth (n and % of the column):")
    log_table(D, "pop_domain_by_depth", 1)

    top = P.loc[P["field"] != UNKNOWN, "field"].value_counts().head(TOP_FIELDS).index.tolist()
    P["field_top"] = top_with_other(P["field"], top)
    Fd, Fp = by_depth("field_top", top + ["Other", UNKNOWN])
    log(f"\nprimary_topic_field by depth ({TOP_FIELDS} largest + Other + Unknown):")
    log_table(Fd, "pop_field_by_depth", 1)

    a = Dp["all"]
    log("\nSentence for the paper (all partners):")
    known = a.drop(UNKNOWN)
    log("  " + "; ".join(f"{k} {v:.1f}%" for k, v in known.items()) + f"; no OpenAlex topic {a[UNKNOWN]:.1f}%. "
        "Largest fields: " + ", ".join(f"{k} {Fp.loc[k, 'all']:.1f}%" for k in top[:5]) + ".")
    return top


# ======================================================================
# 2. Patterns by the senior's field
# ======================================================================
def analysis_patterns(F):
    header("2. RESULTS 4.3 -- INTENSITY PATTERNS BY THE SENIOR'S FIELD")
    top = F.loc[F["sen_field"] != UNKNOWN, "sen_field"].value_counts().head(TOP_FIELDS).index.tolist()
    F["sen_field_top"] = top_with_other(F["sen_field"], top)
    dom_order = [d for d in F.loc[F["sen_domain"] != UNKNOWN, "sen_domain"].value_counts().index] + [UNKNOWN]
    fld_order = top + ["Other", UNKNOWN]
    tests, tables = [], {}
    for col, order, name in [("sen_domain", dom_order, "domain"), ("sen_field_top", fld_order, "field")]:
        ct = pd.crosstab(F[col], F["pattern"]).reindex(index=order, columns=PATTERNS).fillna(0).astype(int)
        sh = ct.div(ct.sum(axis=1), axis=0) * 100
        T = sh.add_suffix(" %")
        T.insert(0, "n", ct.sum(axis=1))
        T["median sen_team"] = F.groupby(col)["sen_team"].median().reindex(order)
        T["median jun_team"] = F.groupby(col)["jun_team"].median().reindex(order)
        tot = pd.DataFrame([{"n": len(F), **{f"{p} %": np.mean(F["pattern"] == p) * 100 for p in PATTERNS},
                             "median sen_team": F["sen_team"].median(),
                             "median jun_team": F["jun_team"].median()}], index=["ALL DYADS"])
        T = pd.concat([T, tot])
        log(f"\npattern shares by the senior's {name} (% of the row); team size = mean team size of the "
            "partner's co-authored works before t0:")
        log_table(T, f"patterns_by_senior_{name}", 2)
        tables[name] = (ct, sh)
        for lbl, sub in [("all categories", ct), ("without Unknown", ct.drop(index=UNKNOWN, errors="ignore"))]:
            r = cramers_v(sub.to_numpy())
            r.update({"classification": f"senior {name}", "categories": lbl, "rows": int((sub.sum(axis=1) > 0).sum())})
            tests.append(r)
        if name == "field":
            known = T.drop(index=["ALL DYADS", UNKNOWN, "Other"], errors="ignore")["median sen_team"]
            log(f"median senior team size across the {len(known)} largest fields: {known.min():.1f} -- "
                f"{known.max():.1f} (ratio {known.max() / max(known.min(), 1e-9):.1f})")
    Tt = pd.DataFrame(tests).set_index(["classification", "categories"])
    Tt["effect size"] = Tt["cramers_V"].map(v_label)
    log("\nchi-square of independence (pattern x category) and Cramer's V "
        "(df* = 2: 0.07 small, 0.21 medium, 0.35 large):")
    log_table(Tt, "chi2_cramers_v", 4)

    # spread of the HI and MI+HI shares across the categories
    for name, (ct, sh) in tables.items():
        s = sh.drop(index=UNKNOWN, errors="ignore")
        log(f"range across senior {name}s (without Unknown): HI {s['HI'].min():.2f}-{s['HI'].max():.2f}%, "
            f"MI+HI {(s['MI'] + s['HI']).min():.1f}-{(s['MI'] + s['HI']).max():.1f}% "
            f"(all dyads: HI {np.mean(F['pattern'] == 'HI') * 100:.2f}%, "
            f"MI+HI {np.mean(F['pattern'] != 'LI') * 100:.1f}%)")
    figure_patterns(tables, F)


def figure_patterns(tables, F):
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), gridspec_kw={"height_ratios": [3, 1],
                                                                  "width_ratios": [1, 2.6]})
    overall = {p: np.mean(F["pattern"] == p) * 100 for p in PATTERNS}
    for j, name in enumerate(["domain", "field"]):
        ct, sh = tables[name]
        labels = [DOMAIN_SHORT.get(i, i) if name == "domain" else i for i in sh.index]
        x = np.arange(len(sh))
        ax = axes[0, j]
        bottom = np.zeros(len(sh))
        for p in PATTERNS:
            ax.bar(x, sh[p], 0.75, bottom=bottom, color=COLORS[p], label=p, edgecolor="white", lw=0.5)
            bottom += sh[p].to_numpy()
        lo = overall["LI"]
        ax.axhline(lo, color="black", ls="--", lw=1)
        for xi, (mi, hi) in enumerate(zip(sh["MI"], sh["HI"])):
            ax.text(xi, 101, f"{mi + hi:.0f}", ha="center", va="bottom", fontsize=7.5, color="0.25")
        ax.set_ylim(0, 108)
        ax.set_xticks(x)
        ax.set_xticklabels([])
        ax.set_title(f"Senior's {name} (OpenAlex primary topic)", fontsize=10)
        if j == 0:
            ax.set_ylabel("Share of dyads (%)")
        ax.spines[["top", "right"]].set_visible(False)
        a2 = axes[1, j]
        a2.bar(x, ct.sum(axis=1), 0.75, color="0.5")
        a2.set_yscale("log")
        a2.set_xticks(x)
        a2.set_xticklabels(labels, rotation=35 if name == "field" else 0, ha="right" if name == "field" else "center",
                           fontsize=8)
        if j == 0:
            a2.set_ylabel("Dyads")
        a2.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="lower left", fontsize=8, frameon=True)
    fig.text(0.5, 0.005, "Numbers above the bars: MI + HI (%). Dashed line: LI share of all dyads.",
             ha="center", fontsize=8, color="0.3")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(OUT_DIR, "FD1_patterns_by_field.png"), dpi=200)
    plt.close(fig)
    log(f"figure: {os.path.join(OUT_DIR, 'FD1_patterns_by_field.png')}")


# ======================================================================
# Linear models
# ======================================================================
def standardized(F, cols):
    Z = F[cols].astype(float)
    return ((Z - Z.mean()) / Z.std(ddof=0)).to_numpy()


def fit_lpm(W, y, X, sen_codes, fe_codes=None, names=None):
    """OLS (LPM) with an intercept or with fixed effects (within transformation); SEs clustered by
    the senior. Returns coefficients, SEs and R2 (total, incl. the FE)."""
    if fe_codes is None:
        Xd = np.column_stack([np.ones(len(y)), X])
        b, se, e = W.ols_clustered(Xd, y, sen_codes)
        b, se = b[1:], se[1:]
        n_abs = 0
    else:
        Xw = W.demean(X, fe_codes)
        yw = W.demean(y[:, None], fe_codes)[:, 0]
        keep = Xw.std(axis=0) > 1e-9
        bk, sk, e = W.ols_clustered(Xw[:, keep], yw, sen_codes, n_absorbed=fe_codes.max() + 1)
        b, se = np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan)
        b[keep], se[keep] = bk, sk
    r2 = 1 - float(e @ e) / float(((y - y.mean()) ** 2).sum())
    return pd.Series(b, index=names), pd.Series(se, index=names), r2


def analysis_field_fe(F, W, T):
    header("3a. APPENDIX -- SENIOR FIELD FIXED EFFECTS IN THE POOLED LINEAR MODEL (CHY)")
    cols = list(W.SETS["CHY"])
    for c in ["sen_depth", "jun_depth"]:
        F[c] = F[c].fillna(F[c].median())
    y_all = {"y_high": np.isin(F["cluster"], ["MR", "HD"]).astype(float),
             "y_hd": (F["cluster"] == "HD").astype(float).to_numpy()}
    desc = {"y_high": "MI or HI (vs LI)", "y_hd": "HI (vs MI or LI)"}
    Z = standardized(F, cols)        # per SD of the full sample, as in rq3_within_senior.py
    n_sen = F.groupby("sen_node")["sen_node"].transform("size").to_numpy()
    samples = {"all dyads": np.ones(len(F), bool), "seniors with >= 2 dyads": n_sen >= 2}
    rows, r2rows = [], []
    for sname, S in samples.items():
        sen_codes = pd.factorize(F.loc[S, "sen_node"])[0]
        fld_codes = pd.factorize(F.loc[S, "sen_field"])[0]
        dom_codes = pd.factorize(F.loc[S, "sen_domain"])[0]
        for o, yv in y_all.items():
            y = np.asarray(yv)[S]
            X = Z[S]
            res = {}
            for spec, fe in [("no FE", None), ("+ senior domain FE", dom_codes), ("+ senior field FE", fld_codes)]:
                res[spec] = fit_lpm(W, y, X, sen_codes, fe, cols)
                r2rows.append({"sample": sname, "outcome": desc[o], "model": spec, "N": int(S.sum()),
                               "R2": res[spec][2]})
            for c in cols:
                b0, s0 = res["no FE"][0][c], res["no FE"][1][c]
                bf, sf = res["+ senior field FE"][0][c], res["+ senior field FE"][1][c]
                bd = res["+ senior domain FE"][0][c]
                rows.append({"sample": sname, "outcome": desc[o], "predictor": c,
                             "no FE": b0, "sig": W.stars(b0, s0), "domain FE": bd,
                             "field FE": bf, "sig FE": W.stars(bf, sf),
                             "field FE / no FE": bf / b0 if abs(b0) > 1e-12 else np.nan,
                             "main": c in MAIN_COEFS})
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(OUT_DIR, "fe_coefficients_all.csv"), index=False)
    log("change in probability per SD of the full sample; SEs clustered by the senior; "
        "* p<0.05, ** p<0.01, *** p<0.001")
    log("\nMAIN COEFFICIENTS:")
    M = C[C["main"]].drop(columns="main").set_index(["sample", "outcome", "predictor"])
    log_table(M, "fe_coefficients_main", 4)
    log("\nall CHY coefficients: max |field FE - no FE| per model: ")
    C["abs diff"] = (C["field FE"] - C["no FE"]).abs()
    log(C.groupby(["sample", "outcome"])["abs diff"].agg(["max", "mean"]).round(4).to_string())
    log("\nR2 (the FE models count the fixed effects):")
    log_table(pd.DataFrame(r2rows).set_index(["sample", "outcome", "model"]), "fe_r2", 4)
    log("within-senior model (rq3_within_senior.py): the senior fixed effect already absorbs the senior's field.")

    # ---------------- CART ----------------
    header("3b. APPENDIX -- CART TREE B + SENIOR DOMAIN")
    B = [c for c in T.__dict__.get("B_COLS", [])] or (
        ["sen_W_pct", "jun_W_pct", "sen_pubs_pct", "jun_pubs_pct", "sen_age_pct", "jun_age_pct",
         "sen_team_pct", "jun_team_pct", "sen_solo", "jun_solo", "sen_cs", "jun_cs", "sen_depth", "jun_depth",
         "log_W_ratio", "log_pub_ratio", "age_gap", "cs_gap", "newcomer", "both_newcomers", "year"])
    dom_levels = sorted(F["sen_domain"].unique(), key=lambda d: (d == UNKNOWN, d))
    dummies = []
    for d in dom_levels:
        c = "sen_dom_" + DOMAIN_SHORT.get(d, d).replace(" ", "_")
        F[c] = (F["sen_domain"] == d).astype(float)
        dummies.append(c)
    y = F["cluster"].to_numpy()
    groups = F["sen_node"].to_numpy()
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr, te = next(sg.split(np.zeros(len(F)), y, groups))
    log(f"train {len(tr):,}, test {len(te):,} (same split as rq3_tree.py)")
    out = []
    for tag, cols_t in [("B", B), ("B + senior domain", B + dummies)]:
        X = F[cols_t].to_numpy(dtype=float)
        grid = []
        for d in T.DEPTHS:
            for fr in T.LEAF_FRACS:
                leaf = max(1, int(fr * len(tr)))
                ba, sd, f1 = T.grouped_cv(X[tr], y[tr], groups[tr], d, leaf)
                grid.append({"max_depth": d, "min_leaf_frac": fr, "min_leaf": leaf, "cv_bal_acc": ba})
        G = pd.DataFrame(grid)
        best = G["cv_bal_acc"].max()
        ch = G[G["cv_bal_acc"] >= best - T.TOL].sort_values(["max_depth", "min_leaf_frac"],
                                                            ascending=[True, False]).iloc[0]
        m = DecisionTreeClassifier(max_depth=int(ch.max_depth), min_samples_leaf=int(ch.min_leaf),
                                   class_weight="balanced", random_state=RANDOM_STATE).fit(X[tr], y[tr])
        p = m.predict(X[te])
        base = balanced_accuracy_score(y[te], p)
        rec = recall_score(y[te], p, labels=T.GROUPS, average=None)
        out.append({"tree": tag, "depth": int(ch.max_depth), "min_leaf_frac": ch.min_leaf_frac,
                    "leaves": int(m.get_n_leaves()), "cv_bal_acc": ch.cv_bal_acc, "test_bal_acc": base,
                    "test_macro_f1": f1_score(y[te], p, average="macro"),
                    **{f"recall_{RENAME[g]}": r for g, r in zip(T.GROUPS, rec)}})
        # permutation importance (balanced accuracy drop), single features and the domain block jointly
        rng = np.random.default_rng(RANDOM_STATE)
        Xte = X[te].copy()
        blocks = {c: [i] for i, c in enumerate(cols_t)}
        if tag != "B":
            blocks["SENIOR DOMAIN (all dummies jointly)"] = [cols_t.index(c) for c in dummies]
        imp = {}
        for bname, idx in blocks.items():
            drops = []
            for _ in range(N_PERM):
                Xp = Xte.copy()
                perm = rng.permutation(len(Xp))
                Xp[:, idx] = Xte[perm][:, idx]
                drops.append(base - balanced_accuracy_score(y[te], m.predict(Xp)))
            imp[bname] = (np.mean(drops), np.std(drops))
        I = pd.DataFrame(imp, index=["importance", "sd"]).T.sort_values("importance", ascending=False)
        I["rank"] = np.arange(1, len(I) + 1)
        log(f"\ntree {tag}: depth {int(ch.max_depth)}, min leaf {ch.min_leaf_frac:.1%}, test balanced accuracy "
            f"{base:.4f}; domain dummies used in splits: "
            f"{sorted(set(cols_t[f] for f in m.tree_.feature if f >= 0) & set(dummies)) or 'none'}")
        log_table(I, f"cart_importance_{'B' if tag == 'B' else 'B_domain'}", 4)
    log("")
    log_table(pd.DataFrame(out).set_index("tree"), "cart_summary", 4)


# ======================================================================
# 4. Field match
# ======================================================================
def analysis_match(F, W):
    header("4. APPENDIX -- FIELD MATCH OF THE PARTNERS")
    unk = (F["sen_field"] == UNKNOWN) | (F["jun_field"] == UNKNOWN)
    F["field_unknown"] = unk.astype(float)
    F["same_domain"] = ((F["sen_domain"] == F["jun_domain"]) & ~unk).astype(float)
    F["same_field"] = ((F["sen_field"] == F["jun_field"]) & ~unk).astype(float)
    log(f"dyads with an Unknown partner (same_* = 0, field_unknown = 1): {unk.sum():,} ({unk.mean() * 100:.2f}%)")
    known = F[~unk]
    log(f"known dyads: same_domain {known['same_domain'].mean() * 100:.1f}%, "
        f"same_field {known['same_field'].mean() * 100:.1f}%")

    rows = []
    for p in PATTERNS + ["ALL"]:
        s = known if p == "ALL" else known[known["pattern"] == p]
        rows.append({"pattern": p, "n (known)": len(s), "same_domain %": s["same_domain"].mean() * 100,
                     "same_field %": s["same_field"].mean() * 100})
    log("\nrate in each pattern (dyads with both fields known):")
    log_table(pd.DataFrame(rows).set_index("pattern"), "match_by_pattern", 2)
    for v in ["same_domain", "same_field"]:
        r = cramers_v(pd.crosstab(known[v], known["pattern"]).to_numpy())
        log(f"{v} x pattern: chi2 {r['chi2']:,.1f}, df {r['df']}, p {r['p']:.2g}, Cramer's V {r['cramers_V']:.4f}")
    log("\npattern shares by match (% of the row):")
    M2 = pd.crosstab([known["same_domain"].map({1.0: "same domain", 0.0: "different domain"})],
                     known["pattern"], normalize="index").reindex(columns=PATTERNS) * 100
    log(M2.round(2).to_string())

    cols = list(W.SETS["CHY"])
    Zc = standardized(F, cols)
    y_all = {"y_high": np.isin(F["cluster"], ["MR", "HD"]).astype(float),
             "y_hd": (F["cluster"] == "HD").astype(float).to_numpy()}
    desc = {"y_high": "MI or HI (vs LI)", "y_hd": "HI (vs MI or LI)"}
    n_sen = F.groupby("sen_node")["sen_node"].transform("size").to_numpy()

    def run(mask, label):
        rows = []
        for var in ["same_domain", "same_field"]:
            X = np.column_stack([Zc, F[[var, "field_unknown"]].to_numpy(dtype=float)])
            names = cols + [var, "field_unknown"]
            for o, yv in y_all.items():
                for model, S, fe in [("pooled", mask, None), ("within senior", mask & (n_sen >= 2), "sen")]:
                    y = np.asarray(yv)[S]
                    sen_codes = pd.factorize(F.loc[S, "sen_node"])[0]
                    b, se, r2v = fit_lpm(W, y, X[S], sen_codes, sen_codes if fe else None, names)
                    rows.append({"sample": label, "match variable": var, "outcome": desc[o], "model": model,
                                 "N": int(S.sum()), "outcome mean": y.mean(), "coef": b[var], "SE": se[var],
                                 "sig": W.stars(b[var], se[var]),
                                 "coef / outcome mean": b[var] / y.mean() if y.mean() > 0 else np.nan})
        return rows

    log("\nlinear probability models: CHY (per SD) + match variable (0/1) + field_unknown (0/1); "
        "coefficient of the match variable = change in probability; SEs clustered by the senior")
    rows = run(np.ones(len(F), bool), "all dyads")
    for thr in OUTSIDE_SHARES:
        S = (F["jun_outside_share"] >= thr).to_numpy()
        log(f"robustness: juniors with >= {thr:.0%} of career publications outside the dyad: {S.sum():,} dyads "
            f"({S.mean() * 100:.1f}%); pattern shares " +
            ", ".join(f"{p} {np.mean(F.loc[S, 'pattern'] == p) * 100:.2f}" for p in PATTERNS))
        rows += run(S, f"junior >= {thr:.0%} outside")
    R = pd.DataFrame(rows).set_index(["match variable", "outcome", "model", "sample"]).sort_index()
    log_table(R, "match_models", 4)


# ======================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        W = load_module(RQ3_WITHIN_PY, "rq3_within_senior")
        W.OUT_DIR = OUT_DIR
        T = load_module(RQ3_TREE_PY, "rq3_tree")
        F, info = load_data()
        analysis_population(F, info)
        analysis_patterns(F)
        analysis_field_fe(F, W, T)
        analysis_match(F, W)
    finally:
        with open(os.path.join(OUT_DIR, "rq3_fields_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
