#!/usr/bin/env python3
"""
Paper 4a -- research fields of the partners (OpenAlex), version 2.

Changes from Rq3_fields.py (v1):
  * MERGED OPENALEX IDS: a researcher with oa_status == "ok" whose returned OpenAlex id differs
    from the id in the graph (the author was merged into another profile) gets "Unknown",
    exactly as not_found / no_topics. The v1 rule (merged ids kept) is recomputed here as the
    "v1" variant, and the key numbers are compared (section 8).
  * CLASSIFICATION parameter: "primary" (default) = primary_topic_field / primary_topic_domain;
    "summed" = the column field (largest summed count over the top-5 topics), with the domain
    DERIVED from the field through the OpenAlex field -> domain map (built from the pairs
    primary_topic_field / primary_topic_domain of the table, checked to be one-to-one).
    Analyses 2, 3a and 4 are also run with the other classification (robustness, section 9).
  * Analysis 3a is run on CHY and on the CORE set of the paper's main model (W1).
  * same_field is the main match variable, same_domain the secondary one.
  * Cramer's V with three decimals and Cohen's thresholds for df* = 2; no automatic labels.
  * Figures FD1_patterns_by_field.png and FD1_patterns_by_domain.png in the style of the paper.

SAMPLE: the 145,573 dyads of rq3_tree/rq3_features.csv; same split and model definitions as
rq3_tree.py and rq3_within_senior.py (imported, nothing of their outputs is written).
Pattern names: LS -> LI, MR -> MI, HD -> HI.

Run:  python Rq3_fields_v2.py [--classification primary|summed]
No Neo4j. Output: rq3_fields_v2/ next to this script; report rq3_fields_v2_report.txt.
"""

import os
import sys
import glob
import argparse
import importlib.util
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import chi2_contingency
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore", category=FutureWarning)
try:                                    # names with non-ASCII characters on a Windows console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
CLASSIFICATION = "primary"          # "primary" (default) or "summed"; --classification overrides

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "rq3_fields_v2")
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))

FEATURES_CSV = os.path.join(SCRIPT_DIR, "rq3_tree", "rq3_features.csv")
TREE_SUMMARY_CSV = os.path.join(SCRIPT_DIR, "rq3_tree", "summary.csv")
CORE_CSV = os.path.join(ROOT, "4a", "rq3_within_senior", "core_linear_y_high.csv")
CHY_CSV = os.path.join(ROOT, "4a", "rq3_within_senior", "coefficients_CHY_y_high.csv")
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
UNKNOWN = "Unknown"
MAIN_COEFS = ["sen_W_pct", "jun_W_pct", "newcomer", "year"]
CORE = ["sen_W_pct", "jun_W_pct", "newcomer", "sen_team_pct", "jun_team_pct", "jun_cs", "sen_cs", "year"]
COHEN = "Cohen (1988) thresholds for df* = min(rows, cols) - 1 = 2: 0.07 / 0.21 / 0.35 (small / medium / large)"
FIG_COLORS = {"LI": "#4285F4", "MI": "#34A853", "HI": "#EA4335"}
PP_TOL, REL_TOL = 0.5, 0.05            # flags: > 0.5 percentage point, > 5% relative

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)
pd.set_option("display.max_rows", 500)
REP = []
STATE = {"quiet": False, "sub": ""}     # quiet: variants print only their summaries


def log(*lines, force=False):
    if STATE["quiet"] and not force:
        return
    for line in lines:
        print(line, flush=True)
        REP.append(str(line))


def header(t, force=False):
    log("", "=" * 100, t, "=" * 100, force=force)


def log_table(df, name, digits=3, force=False):
    d = os.path.join(OUT_DIR, STATE["sub"]) if STATE["sub"] else OUT_DIR
    os.makedirs(d, exist_ok=True)
    df.to_csv(os.path.join(d, f"{name}.csv"))
    log(f"[{name}]", force=force)
    log(df.round(digits).to_string(), force=force)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def short_id(s):
    return s.astype(str).str.rstrip("/").str.rsplit("/", n=1).str[-1].str.upper()


def cramers_v(ct):
    ct = np.asarray(ct, dtype=float)
    ct = ct[ct.sum(axis=1) > 0][:, ct.sum(axis=0) > 0]
    chi2, p, dof, _ = chi2_contingency(ct, correction=False)
    n = ct.sum()
    r, k = ct.shape
    v = np.sqrt(chi2 / n / (min(r, k) - 1))
    return {"N": int(n), "chi2": chi2, "df": dof, "p": p, "df*": min(r, k) - 1, "cramers_V": v}


def top_with_other(s, top_names):
    return s.where(s.isin(top_names) | (s == UNKNOWN), "Other")


class Metrics:
    """Key numbers of one variant: name -> (kind, value). kind: 'pp' (percent), 'coef', 'V', 'R2', 'acc'."""

    def __init__(self):
        self.d = {}

    def add(self, name, kind, value):
        self.d[name] = (kind, float(value) if value is not None and pd.notna(value) else np.nan)


def paper_numbers(lines):
    log("", "-" * 100, "NUMBERS FOR THE PAPER:", *["  " + s for s in lines], "-" * 100)


# ======================================================================
# Data
# ======================================================================
def load_base():
    header("0. DATA", force=True)
    F = pd.read_csv(FEATURES_CSV)
    F["pattern"] = F["cluster"].map(RENAME)
    log(f"dyads: {len(F):,} ({FEATURES_CSV})", force=True)
    log("pattern shares (%): " + ", ".join(f"{p} {np.mean(F['pattern'] == p) * 100:.2f}" for p in PATTERNS),
        force=True)

    T = pd.read_parquet(RESEARCHERS, columns=["openalex_id", "oa_id_returned", "oa_status", "name",
                                              "primary_topic_domain", "primary_topic_field", "field",
                                              "total_publications", "cs_relevance", "depth"])
    T["merged"] = (T["oa_status"] == "ok") & (short_id(T["openalex_id"]) != short_id(T["oa_id_returned"]))
    okT = T[T["oa_status"] == "ok"]
    m = okT.groupby("primary_topic_field")["primary_topic_domain"].agg(lambda s: sorted(s.unique()))
    bad = m[m.map(len) != 1]
    if len(bad):
        raise SystemExit(f"field -> domain map is not one-to-one: {bad.to_dict()}")
    F2D = m.map(lambda v: v[0]).to_dict()
    missing = sorted(set(okT["field"].dropna().unique()) - set(F2D))
    if missing:
        raise SystemExit(f"summed fields without a domain in the map: {missing}")

    ni = pd.read_csv(NODE_INDEX, usecols=["node_idx", "element_id"])
    nodes = pd.unique(np.r_[F["sen_node"].to_numpy(), F["jun_node"].to_numpy()]).astype("int64")
    ni = ni[ni["node_idx"].isin(nodes)]
    parts = sorted(glob.glob(os.path.join(NODE_PARTS, "part_*.parquet")))
    eid_oa = pd.concat([pd.read_parquet(p, columns=["eid", "openalex_id"]) for p in parts], ignore_index=True)
    ni = ni.merge(eid_oa, left_on="element_id", right_on="eid", how="left").merge(T, on="openalex_id", how="left")
    dup = int(ni["node_idx"].duplicated().sum())
    NI = ni.drop_duplicates("node_idx", keep="first").set_index("node_idx")
    log(f"distinct partners: {len(nodes):,}; matched: {NI['openalex_id'].notna().sum():,} "
        f"(duplicate rows of the same node dropped: {dup})", force=True)

    # joint works per dyad (one row per joint work in dyad_events)
    keys = pd.DataFrame({"a": np.minimum(F["sen_node"], F["jun_node"]).astype("int64"),
                         "b": np.maximum(F["sen_node"], F["jun_node"]).astype("int64")})
    want = keys.drop_duplicates()
    cnt = []
    for p in sorted(glob.glob(os.path.join(DYAD_EVENTS, "*.parquet"))):
        d = pd.read_parquet(p, columns=["a_idx", "b_idx"])
        g = pd.DataFrame({"a": np.minimum(d["a_idx"], d["b_idx"]).astype("int64"),
                          "b": np.maximum(d["a_idx"], d["b_idx"]).astype("int64")}).value_counts()
        cnt.append(g.rename("n").reset_index().merge(want, on=["a", "b"]))
    J = pd.concat(cnt).groupby(["a", "b"], as_index=False)["n"].sum()
    F["joint_works"] = keys.merge(J, on=["a", "b"], how="left")["n"].fillna(0).to_numpy()
    F["jun_total_pubs"] = pd.to_numeric(F["jun_node"].map(NI["total_publications"]), errors="coerce")
    raw = 1 - F["joint_works"] / F["jun_total_pubs"].where(F["jun_total_pubs"] > 0)
    F["jun_outside_raw"] = raw
    F["jun_outside_share"] = raw.clip(lower=0)
    for c in ["sen_depth", "jun_depth"]:
        F[c + "_raw"] = F[c]
    return F, NI, T, F2D


def classify(df, classification, merged_unknown, F2D):
    """domain, field series for researchers in df (columns of researchers_table)."""
    ok = df["oa_status"] == "ok"
    if merged_unknown:
        ok &= ~df["merged"].fillna(False).astype(bool)
    if classification == "primary":
        fld, dom = df["primary_topic_field"], df["primary_topic_domain"]
    else:
        fld = df["field"]
        dom = fld.map(F2D)
    return dom.where(ok, UNKNOWN).fillna(UNKNOWN), fld.where(ok, UNKNOWN).fillna(UNKNOWN)


def make_variant(F, NI, classification, merged_unknown, F2D):
    Fv = F.copy()
    dom, fld = classify(NI, classification, merged_unknown, F2D)
    for role, col in [("sen", "sen_node"), ("jun", "jun_node")]:
        Fv[f"{role}_domain"] = Fv[col].map(dom).fillna(UNKNOWN)
        Fv[f"{role}_field"] = Fv[col].map(fld).fillna(UNKNOWN)
    return Fv, dom, fld


# ======================================================================
# 1. Population (dyad partners by depth)
# ======================================================================
def analysis_population(F, dom, fld, M):
    header("1. SECTION 3.1 -- FIELDS OF THE PARTNERS BY BFS DEPTH (distinct researchers in the dyads)")
    dep = pd.concat([F[["sen_node", "sen_depth_raw"]].set_axis(["node", "depth"], axis=1),
                     F[["jun_node", "jun_depth_raw"]].set_axis(["node", "depth"], axis=1)])
    dep = dep.dropna().drop_duplicates("node").set_index("node")["depth"].astype(int)
    P = pd.DataFrame({"node": pd.unique(np.r_[F["sen_node"], F["jun_node"]])})
    P["depth_lbl"] = P["node"].map(dep).map(lambda d: f"depth {int(d)}" if pd.notna(d) else "depth missing")
    P["domain"] = P["node"].map(dom).fillna(UNKNOWN)
    P["field"] = P["node"].map(fld).fillna(UNKNOWN)
    log(f"distinct partners: {len(P):,}; by depth: " +
        ", ".join(f"{k} {v:,}" for k, v in P["depth_lbl"].value_counts().sort_index().items()))

    def by_depth(col, order):
        ct = pd.crosstab(P[col], P["depth_lbl"])
        ct["all"] = ct.sum(axis=1)
        ct = ct.reindex(order).fillna(0).astype(int)
        pct = ct / ct.sum() * 100
        return pd.concat({"n": ct, "%": pct}, axis=1).swaplevel(axis=1).sort_index(axis=1, level=0), pct

    dom_order = list(P.loc[P["domain"] != UNKNOWN, "domain"].value_counts().index) + [UNKNOWN]
    D, Dp = by_depth("domain", dom_order)
    log("\ndomain by depth (n and % of the column):")
    log_table(D, "pop_domain_by_depth", 1)
    top = P.loc[P["field"] != UNKNOWN, "field"].value_counts().head(TOP_FIELDS).index.tolist()
    P["field_top"] = top_with_other(P["field"], top)
    Fd, Fp = by_depth("field_top", top + ["Other", UNKNOWN])
    log(f"\nfield by depth ({TOP_FIELDS} largest + Other + Unknown):")
    log_table(Fd, "pop_field_by_depth", 1)
    for k, v in Dp["all"].items():
        M.add(f"1 partners % domain: {k}", "pp", v)
    for k, v in Fp["all"].items():
        M.add(f"1 partners % field: {k}", "pp", v)
    paper_numbers([f"{len(P):,} distinct partners; " + "; ".join(f"{k} {v:.1f}%" for k, v in Dp["all"].items()),
                   "largest fields: " + "; ".join(f"{k} {Fp.loc[k, 'all']:.1f}%" for k in top),
                   "Computer Science by depth: " + ", ".join(
                       f"{c} {Fp.loc['Computer Science', c]:.1f}%" for c in Fp.columns
                       if 'Computer Science' in Fp.index)])
    return P


# ======================================================================
# 2. Patterns by the senior's field
# ======================================================================
def analysis_patterns(F, M, label):
    header(f"2. RESULTS 4.3 -- INTENSITY PATTERNS BY THE SENIOR'S FIELD ({label})")
    top = F.loc[F["sen_field"] != UNKNOWN, "sen_field"].value_counts().head(TOP_FIELDS).index.tolist()
    F = F.assign(sen_field_top=top_with_other(F["sen_field"], top))
    dom_order = list(F.loc[F["sen_domain"] != UNKNOWN, "sen_domain"].value_counts().index) + [UNKNOWN]
    tests, out = [], {}
    for col, order, name in [("sen_domain", dom_order, "domain"), ("sen_field_top", top + ["Other", UNKNOWN], "field")]:
        ct = pd.crosstab(F[col], F["pattern"]).reindex(index=order, columns=PATTERNS).fillna(0).astype(int)
        sh = ct.div(ct.sum(axis=1), axis=0) * 100
        Tb = sh.add_suffix(" %")
        Tb.insert(0, "n", ct.sum(axis=1))
        Tb["MI+HI %"] = sh["MI"] + sh["HI"]
        Tb["median sen_team"] = F.groupby(col)["sen_team"].median().reindex(order)
        Tb["median jun_team"] = F.groupby(col)["jun_team"].median().reindex(order)
        tot = pd.DataFrame([{"n": len(F), **{f"{p} %": np.mean(F["pattern"] == p) * 100 for p in PATTERNS},
                             "MI+HI %": np.mean(F["pattern"] != "LI") * 100,
                             "median sen_team": F["sen_team"].median(), "median jun_team": F["jun_team"].median()}],
                           index=["ALL DYADS"])
        Tb = pd.concat([Tb, tot])
        log(f"\npattern shares by the senior's {name} (% of the row):")
        log_table(Tb, f"patterns_by_senior_{name}", 2)
        for k in Tb.index:
            if k != "ALL DYADS":
                M.add(f"2 HI % | senior {name}: {k}", "pp", Tb.loc[k, "HI %"])
                M.add(f"2 MI+HI % | senior {name}: {k}", "pp", Tb.loc[k, "MI+HI %"])
        s = sh.drop(index=UNKNOWN, errors="ignore")
        mihi = s["MI"] + s["HI"]
        out[name] = {"HI": (s["HI"].min(), s["HI"].idxmin(), s["HI"].max(), s["HI"].idxmax()),
                     "MIHI": (mihi.min(), mihi.idxmin(), mihi.max(), mihi.idxmax())}
        for q, (lo, _, hi, _) in out[name].items():
            M.add(f"2 {q} range min | senior {name}", "pp", lo)
            M.add(f"2 {q} range max | senior {name}", "pp", hi)
        for lbl, sub in [("all categories", ct), ("without Unknown", ct.drop(index=UNKNOWN, errors="ignore"))]:
            r = cramers_v(sub.to_numpy())
            r.update({"classification": f"senior {name}", "categories": lbl})
            tests.append(r)
            M.add(f"2 Cramer's V | senior {name}, {lbl}", "V", r["cramers_V"])
        if name == "field":
            kn = Tb.drop(index=["ALL DYADS", UNKNOWN, "Other"], errors="ignore")["median sen_team"]
            out["team"] = (kn.min(), kn.idxmin(), kn.max(), kn.idxmax())
            log(f"median senior team size across the {len(kn)} largest fields: {kn.min():.2f} ({kn.idxmin()}) -- "
                f"{kn.max():.2f} ({kn.idxmax()}); ratio {kn.max() / kn.min():.2f}")
    Tt = pd.DataFrame(tests).set_index(["classification", "categories"])
    log("\nchi-square of independence (pattern x category) and Cramer's V; " + COHEN)
    Tt2 = Tt.copy()
    Tt2["cramers_V"] = Tt2["cramers_V"].map(lambda v: f"{v:.3f}")
    log_table(Tt2, "chi2_cramers_v", 4)
    for name in ["domain", "field"]:
        h, m = out[name]["HI"], out[name]["MIHI"]
        log(f"range across senior {name}s (without Unknown): HI {h[0]:.2f}% ({h[1]}) -- {h[2]:.2f}% ({h[3]}); "
            f"MI+HI {m[0]:.2f}% ({m[1]}) -- {m[2]:.2f}% ({m[3]})")
    v = Tt["cramers_V"]
    t = out["team"]
    paper_numbers([
        f"all dyads: LI {np.mean(F['pattern'] == 'LI') * 100:.2f}%, MI {np.mean(F['pattern'] == 'MI') * 100:.2f}%, "
        f"HI {np.mean(F['pattern'] == 'HI') * 100:.2f}%",
        f"senior domain: Cramer's V {v[('senior domain', 'all categories')]:.3f} (without Unknown "
        f"{v[('senior domain', 'without Unknown')]:.3f}), chi2 {Tt.loc[('senior domain', 'all categories'), 'chi2']:,.1f}, "
        f"df {int(Tt.loc[('senior domain', 'all categories'), 'df'])}, N {int(Tt.loc[('senior domain', 'all categories'), 'N']):,}",
        f"senior field: Cramer's V {v[('senior field', 'all categories')]:.3f} (without Unknown "
        f"{v[('senior field', 'without Unknown')]:.3f}), chi2 {Tt.loc[('senior field', 'all categories'), 'chi2']:,.1f}, "
        f"df {int(Tt.loc[('senior field', 'all categories'), 'df'])}",
        f"HI across senior fields {out['field']['HI'][0]:.2f}% ({out['field']['HI'][1]}) to "
        f"{out['field']['HI'][2]:.2f}% ({out['field']['HI'][3]}); MI+HI {out['field']['MIHI'][0]:.1f}% to "
        f"{out['field']['MIHI'][2]:.1f}%",
        f"HI across senior domains {out['domain']['HI'][0]:.2f}% to {out['domain']['HI'][2]:.2f}%; "
        f"MI+HI {out['domain']['MIHI'][0]:.1f}% to {out['domain']['MIHI'][2]:.1f}%",
        f"median senior team size across the {TOP_FIELDS} largest fields {t[0]:.2f} ({t[1]}) to {t[2]:.2f} ({t[3]}), "
        f"ratio {t[2] / t[0]:.2f}", COHEN])
    return out


# ======================================================================
# Linear models
# ======================================================================
def standardized(F, cols):
    Z = F[cols].astype(float)
    return ((Z - Z.mean()) / Z.std(ddof=0)).to_numpy()


def fit_lpm(W, y, X, sen_codes, fe_codes=None, names=None):
    if fe_codes is None:
        b, se, e = W.ols_clustered(np.column_stack([np.ones(len(y)), X]), y, sen_codes)
        b, se = b[1:], se[1:]
    else:
        Xw = W.demean(X, fe_codes)
        yw = W.demean(y[:, None], fe_codes)[:, 0]
        keep = Xw.std(axis=0) > 1e-9
        bk, sk, e = W.ols_clustered(Xw[:, keep], yw, sen_codes, n_absorbed=fe_codes.max() + 1)
        b, se = np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan)
        b[keep], se[keep] = bk, sk
    r2 = 1 - float(e @ e) / float(((y - y.mean()) ** 2).sum())
    return pd.Series(b, index=names), pd.Series(se, index=names), r2


def prep_models(F):
    for c in ["sen_depth", "jun_depth"]:
        F[c] = F[c].fillna(F[c].median())
    y = {"y_high": np.isin(F["cluster"], ["MR", "HD"]).astype(float),
         "y_hd": (F["cluster"] == "HD").astype(float).to_numpy()}
    desc = {"y_high": "MI or HI (vs LI)", "y_hd": "HI (vs MI or LI)"}
    n_sen = F.groupby("sen_node")["sen_node"].transform("size").to_numpy()
    return y, desc, n_sen


def analysis_fe(F, W, M, sets, label):
    header(f"3a. APPENDIX -- SENIOR FIELD FIXED EFFECTS IN THE POOLED LINEAR MODEL ({label})")
    y_all, desc, n_sen = prep_models(F)
    samples = {"all dyads": np.ones(len(F), bool), "seniors with >= 2 dyads": n_sen >= 2}
    log("change in probability per SD of the full sample; SEs clustered by the senior; * p<0.05, ** p<0.01, *** p<0.001")
    lines = []
    for set_name, cols in sets.items():
        Z = standardized(F, cols)
        rows, r2rows = [], []
        for sname, S in samples.items():
            sen_codes = pd.factorize(F.loc[S, "sen_node"])[0]
            fe = {"no FE": None, "+ senior domain FE": pd.factorize(F.loc[S, "sen_domain"])[0],
                  "+ senior field FE": pd.factorize(F.loc[S, "sen_field"])[0]}
            for o, yv in y_all.items():
                y = np.asarray(yv)[S]
                res = {k: fit_lpm(W, y, Z[S], sen_codes, c, cols) for k, c in fe.items()}
                for k in fe:
                    r2rows.append({"set": set_name, "sample": sname, "outcome": desc[o], "model": k,
                                   "N": int(S.sum()), "R2": res[k][2]})
                    M.add(f"3a R2 | {set_name} | {sname} | {desc[o]} | {k}", "R2", res[k][2])
                for c in cols:
                    b0, s0 = res["no FE"][0][c], res["no FE"][1][c]
                    bf, sf = res["+ senior field FE"][0][c], res["+ senior field FE"][1][c]
                    ratio = bf / b0 if abs(b0) > 1e-12 else np.nan
                    rows.append({"set": set_name, "sample": sname, "outcome": desc[o], "predictor": c,
                                 "no FE": b0, "sig": W.stars(b0, s0), "domain FE": res["+ senior domain FE"][0][c],
                                 "field FE": bf, "sig FE": W.stars(bf, sf), "field FE / no FE": ratio})
                    if c in MAIN_COEFS:
                        M.add(f"3a coef | {set_name} | {sname} | {desc[o]} | {c} | no FE", "coef", b0)
                        M.add(f"3a coef | {set_name} | {sname} | {desc[o]} | {c} | field FE", "coef", bf)
                        M.add(f"3a ratio FE/noFE | {set_name} | {sname} | {desc[o]} | {c}", "coef", ratio)
        C = pd.DataFrame(rows)
        C.to_csv(os.path.join(OUT_DIR, STATE["sub"], f"fe_coefficients_all_{set_name}.csv"), index=False)
        log(f"\n--- set {set_name}: {', '.join(cols)}")
        log("main coefficients:")
        Mn = C[C["predictor"].isin(MAIN_COEFS)].set_index(["sample", "outcome", "predictor"]).drop(columns="set")
        log_table(Mn, f"fe_coefficients_main_{set_name}", 4)
        C["abs diff"] = (C["field FE"] - C["no FE"]).abs()
        log("all coefficients of the set: |field FE - no FE|")
        log(C.groupby(["sample", "outcome"])["abs diff"].agg(["max", "mean"]).round(4).to_string())
        log("R2 (the FE models count the fixed effects):")
        R = pd.DataFrame(r2rows).set_index(["sample", "outcome", "model"]).drop(columns="set")
        log_table(R, f"fe_r2_{set_name}", 4)
        a = Mn.loc["all dyads"]
        lines.append(f"[{set_name}, all dyads, MI or HI] " + "; ".join(
            f"{p} {a.loc[('MI or HI (vs LI)', p), 'no FE']:.4f} -> {a.loc[('MI or HI (vs LI)', p), 'field FE']:.4f} "
            f"(x{a.loc[('MI or HI (vs LI)', p), 'field FE / no FE']:.3f})" for p in MAIN_COEFS))
        lines.append(f"[{set_name}, all dyads, HI] " + "; ".join(
            f"{p} {a.loc[('HI (vs MI or LI)', p), 'no FE']:.4f} -> {a.loc[('HI (vs MI or LI)', p), 'field FE']:.4f} "
            f"(x{a.loc[('HI (vs MI or LI)', p), 'field FE / no FE']:.3f})" for p in MAIN_COEFS))
        rr = R.loc["all dyads"]
        lines.append(f"[{set_name}, all dyads] R2 MI or HI: " + ", ".join(
            f"{k} {rr.loc[('MI or HI (vs LI)', k), 'R2']:.4f}" for k in ["no FE", "+ senior domain FE", "+ senior field FE"])
            + "; HI: " + ", ".join(f"{k} {rr.loc[('HI (vs MI or LI)', k), 'R2']:.4f}"
                                   for k in ["no FE", "+ senior domain FE", "+ senior field FE"]))
    log("within-senior model: the senior fixed effect already absorbs the senior's field.")
    paper_numbers(lines)


def analysis_cart(F, T, M):
    header("3b. APPENDIX -- CART TREE B + SENIOR DOMAIN")
    B = ["sen_W_pct", "jun_W_pct", "sen_pubs_pct", "jun_pubs_pct", "sen_age_pct", "jun_age_pct",
         "sen_team_pct", "jun_team_pct", "sen_solo", "jun_solo", "sen_cs", "jun_cs", "sen_depth", "jun_depth",
         "log_W_ratio", "log_pub_ratio", "age_gap", "cs_gap", "newcomer", "both_newcomers", "year"]
    dummies = []
    for d in sorted(F["sen_domain"].unique(), key=lambda d: (d == UNKNOWN, d)):
        c = "sen_dom_" + d.replace(" ", "_")
        F[c] = (F["sen_domain"] == d).astype(float)
        dummies.append(c)
    y = F["cluster"].to_numpy()
    groups = F["sen_node"].to_numpy()
    tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(np.zeros(len(F)), y, groups))
    log(f"train {len(tr):,}, test {len(te):,} (same split as rq3_tree.py)")
    out = []
    for tag, cols in [("B", B), ("B + senior domain", B + dummies)]:
        X = F[cols].to_numpy(dtype=float)
        grid = []
        for d in T.DEPTHS:
            for fr in T.LEAF_FRACS:
                leaf = max(1, int(fr * len(tr)))
                ba, sd, f1 = T.grouped_cv(X[tr], y[tr], groups[tr], d, leaf)
                grid.append({"max_depth": d, "min_leaf_frac": fr, "min_leaf": leaf, "cv_bal_acc": ba})
        G = pd.DataFrame(grid)
        ch = G[G["cv_bal_acc"] >= G["cv_bal_acc"].max() - T.TOL].sort_values(
            ["max_depth", "min_leaf_frac"], ascending=[True, False]).iloc[0]
        m = DecisionTreeClassifier(max_depth=int(ch.max_depth), min_samples_leaf=int(ch.min_leaf),
                                   class_weight="balanced", random_state=RANDOM_STATE).fit(X[tr], y[tr])
        p = m.predict(X[te])
        base = balanced_accuracy_score(y[te], p)
        rec = recall_score(y[te], p, labels=T.GROUPS, average=None)
        out.append({"tree": tag, "depth": int(ch.max_depth), "min_leaf_frac": ch.min_leaf_frac,
                    "leaves": int(m.get_n_leaves()), "cv_bal_acc": ch.cv_bal_acc, "test_bal_acc": base,
                    "test_macro_f1": f1_score(y[te], p, average="macro"),
                    **{f"recall_{RENAME[g]}": r for g, r in zip(T.GROUPS, rec)}})
        rng = np.random.default_rng(RANDOM_STATE)
        Xte = X[te]
        blocks = {c: [i] for i, c in enumerate(cols)}
        if tag != "B":
            blocks["SENIOR DOMAIN (all dummies jointly)"] = [cols.index(c) for c in dummies]
        imp = {}
        for bname, idx in blocks.items():
            drops = []
            for _ in range(N_PERM):
                Xp = Xte.copy()
                Xp[:, idx] = Xte[rng.permutation(len(Xp))][:, idx]
                drops.append(base - balanced_accuracy_score(y[te], m.predict(Xp)))
            imp[bname] = (np.mean(drops), np.std(drops))
        I = pd.DataFrame(imp, index=["importance", "sd"]).T.sort_values("importance", ascending=False)
        I["rank"] = np.arange(1, len(I) + 1)
        used = sorted(set(cols[f] for f in m.tree_.feature if f >= 0) & set(dummies))
        log(f"\ntree {tag}: depth {int(ch.max_depth)}, min leaf {ch.min_leaf_frac:.1%}, test balanced accuracy "
            f"{base:.4f}; domain dummies used in splits: {used or 'none'}")
        log_table(I[I["importance"].abs() > 0].head(15) if tag == "B" else I, f"cart_importance_{'B' if tag == 'B' else 'B_domain'}", 4)
        M.add(f"3b test balanced accuracy | {tag}", "acc", base)
        if tag != "B":
            M.add("3b permutation importance | senior domain (joint)", "acc", imp["SENIOR DOMAIN (all dummies jointly)"][0])
    S = pd.DataFrame(out).set_index("tree")
    log("")
    log_table(S, "cart_summary", 4)
    return S


# ======================================================================
# 4. Field match
# ======================================================================
def analysis_match(F, W, M, label):
    header(f"4. APPENDIX -- FIELD MATCH OF THE PARTNERS ({label}); MAIN: same_field, SECONDARY: same_domain")
    unk = (F["sen_field"] == UNKNOWN) | (F["jun_field"] == UNKNOWN)
    F["field_unknown"] = unk.astype(float)
    F["same_field"] = ((F["sen_field"] == F["jun_field"]) & ~unk).astype(float)
    F["same_domain"] = ((F["sen_domain"] == F["jun_domain"]) & ~unk).astype(float)
    known = F[~unk]
    log(f"dyads with an Unknown partner (same_* = 0, field_unknown = 1): {unk.sum():,} ({unk.mean() * 100:.2f}%)")
    log(f"dyads with both fields known: same_field {known['same_field'].mean() * 100:.2f}%, "
        f"same_domain {known['same_domain'].mean() * 100:.2f}%")
    rows = []
    for p in PATTERNS + ["ALL"]:
        s = known if p == "ALL" else known[known["pattern"] == p]
        rows.append({"pattern": p, "n (known)": len(s), "same_field %": s["same_field"].mean() * 100,
                     "same_domain %": s["same_domain"].mean() * 100})
        M.add(f"4 same_field % | {p}", "pp", s["same_field"].mean() * 100)
    log("\nrate in each pattern (both fields known):")
    log_table(pd.DataFrame(rows).set_index("pattern"), "match_by_pattern", 2)
    vtxt = []
    for v in ["same_field", "same_domain"]:
        r = cramers_v(pd.crosstab(known[v], known["pattern"]).to_numpy())
        log(f"{v} x pattern: chi2 {r['chi2']:,.1f}, df {r['df']}, p {r['p']:.2g}, Cramer's V {r['cramers_V']:.3f} "
            f"(df* = {r['df*']}: thresholds for df* = 1 are 0.10 / 0.30 / 0.50)")
        M.add(f"4 Cramer's V | {v} x pattern", "V", r["cramers_V"])
        vtxt.append(f"{v} x pattern: V {r['cramers_V']:.3f}")
    for v, nm in [("same_field", "field"), ("same_domain", "domain")]:
        log(f"\npattern shares by {nm} match (% of the row):")
        log((pd.crosstab(known[v].map({1.0: f"same {nm}", 0.0: f"different {nm}"}), known["pattern"],
                         normalize="index").reindex(columns=PATTERNS) * 100).round(2).to_string())

    y_all, desc, n_sen = prep_models(F)
    cols = list(W.SETS["CHY"])
    Zc = standardized(F, cols)

    def run(mask, slabel):
        rr = []
        for var in ["same_field", "same_domain"]:
            X = np.column_stack([Zc, F[[var, "field_unknown"]].to_numpy(dtype=float)])
            names = cols + [var, "field_unknown"]
            for o, yv in y_all.items():
                for model, S, fe in [("pooled", mask, False), ("within senior", mask & (n_sen >= 2), True)]:
                    y = np.asarray(yv)[S]
                    sc = pd.factorize(F.loc[S, "sen_node"])[0]
                    b, se, _ = fit_lpm(W, y, X[S], sc, sc if fe else None, names)
                    rr.append({"match variable": var, "outcome": desc[o], "model": model, "sample": slabel,
                               "N": int(S.sum()), "outcome mean": y.mean(), "coef": b[var], "SE": se[var],
                               "sig": W.stars(b[var], se[var]), "coef / outcome mean": b[var] / y.mean()})
                    M.add(f"4 coef | {var} | {desc[o]} | {model} | {slabel}", "coef", b[var])
        return rr

    log("\nlinear probability models: CHY (per SD) + match variable (0/1) + field_unknown (0/1); coefficient = change "
        "in probability; SEs clustered by the senior")
    rows = run(np.ones(len(F), bool), "all dyads")
    for thr in OUTSIDE_SHARES:
        S = (F["jun_outside_share"] >= thr).to_numpy()
        log(f"robustness: juniors with >= {thr:.0%} of career publications outside the dyad: {S.sum():,} dyads "
            f"({S.mean() * 100:.1f}%)")
        rows += run(S, f"junior >= {thr:.0%} outside")
    R = pd.DataFrame(rows).set_index(["match variable", "outcome", "model", "sample"])
    order = pd.Index(["same_field", "same_domain"])
    R = R.reindex(sorted(R.index, key=lambda k: (order.get_loc(k[0]), k[1], k[2])))
    log_table(R, "match_models", 4)
    f = R.loc["same_field"]
    paper_numbers(
        [f"same_field among dyads with both fields known: " + ", ".join(
            f"{r['pattern']} {r['same_field %']:.2f}%" for r in rows_pattern(known)), *vtxt] +
        [f"same_field, {o}, {m}, {s}: {f.loc[(o, m, s), 'coef'] * 100:+.2f} pp (SE {f.loc[(o, m, s), 'SE'] * 100:.2f}) "
         f"{f.loc[(o, m, s), 'sig']}, {f.loc[(o, m, s), 'coef / outcome mean'] * 100:.1f}% of the mean, N {f.loc[(o, m, s), 'N']:,}"
         for o in ["MI or HI (vs LI)", "HI (vs MI or LI)"] for m in ["pooled", "within senior"]
         for s in ["all dyads"] + [f"junior >= {t:.0%} outside" for t in OUTSIDE_SHARES]])
    return R


def rows_pattern(known):
    return [{"pattern": p, "same_field %": (known if p == "ALL" else known[known["pattern"] == p])["same_field"].mean() * 100}
            for p in PATTERNS + ["ALL"]]


# ======================================================================
# Task sections
# ======================================================================
def section_merged(T, NI):
    header("A. MERGED OPENALEX IDS (oa_status == 'ok' and returned id != graph id)", force=True)
    ok = T["oa_status"] == "ok"
    n_ok, n_m = int(ok.sum()), int(T["merged"].sum())
    log(f"whole network: {len(T):,} researchers, {n_ok:,} with status ok, merged ids {n_m:,} "
        f"({n_m / n_ok * 100:.2f}% of ok, {n_m / len(T) * 100:.2f}% of all)", force=True)
    okp = NI["oa_status"] == "ok"
    mp = int(NI["merged"].fillna(False).sum())
    log(f"dyad partners: {len(NI):,}, with status ok {int(okp.sum()):,}, merged ids {mp:,} "
        f"({mp / okp.sum() * 100:.2f}% of ok, {mp / len(NI) * 100:.2f}% of all)", force=True)
    ex = T[T["merged"]].head(5)[["openalex_id", "oa_id_returned", "name"]]
    log("examples:", ex.to_string(index=False), force=True)
    log("v2 rule: these researchers get Unknown (as not_found / no_topics).", force=True)
    return n_m, mp


def section_consistency(W, F):
    header("B. CONSISTENCY WITH THE PAPER: PREDICTOR SETS AND TREE B", force=True)
    log("W.SETS (Rq3_within_senior.py):", force=True)
    for k, v in W.SETS.items():
        log(f"  {k:7s} ({len(v):2d}): {', '.join(v)}", force=True)
    log(f"CORE set of the paper's main linear model (core_linear_y_high.csv, figure W1; defined in part_a of "
        f"Rq3_within_senior.py, not in W.SETS) ({len(CORE)}): {', '.join(CORE)}", force=True)
    log(f"field FE analysis of v1 used CHY ({len(W.SETS['CHY'])} predictors) -> the sets DIFFER; v2 runs 3a on both "
        "CHY and CORE.", force=True)
    # recompute the pooled CORE and CHY coefficients of the paper (seniors with >= 2 dyads, outcome high)
    y_all, _, n_sen = prep_models(F)
    S = n_sen >= 2
    sc = pd.factorize(F.loc[S, "sen_node"])[0]
    for nm, cols, path in [("CORE", CORE, CORE_CSV), ("CHY", list(W.SETS["CHY"]), CHY_CSV)]:
        b, _, _ = fit_lpm(W, np.asarray(y_all["y_high"])[S], standardized(F, cols)[S], sc, None, cols)
        ref = pd.read_csv(path, index_col=0)["pooled"]
        diff = (b - ref.reindex(b.index)).abs().max()
        log(f"recomputed pooled {nm} coefficients (high, seniors >= 2) vs {os.path.basename(path)}: max |diff| = "
            f"{diff:.2e} -> {'identical' if diff < 1e-6 else 'DIFFERENT'}", force=True)


def tree_check(S):
    ref = pd.read_csv(TREE_SUMMARY_CSV, index_col=0).loc["B", "test_bal_acc"]
    got = S.loc["B", "test_bal_acc"]
    log(f"tree B test balanced accuracy: v2 {got:.10f}; rq3_tree/summary.csv {ref:.10f} -> "
        f"{'identical' if abs(got - ref) < 1e-12 else 'DIFFERENT'}", force=True)


def section_task4(F):
    header("C. JOINT WORKS vs THE JUNIOR'S PUBLICATIONS", force=True)
    over = (F["jun_outside_raw"] < 0)
    log(f"dyads with joint_works > junior total_publications (jun_outside_share clipped to 0): {int(over.sum()):,} "
        f"({over.mean() * 100:.2f}%)", force=True)
    log(f"dyads with jun_outside_share missing (junior total_publications missing or 0): "
        f"{int(F['jun_outside_raw'].isna().sum()):,}", force=True)
    log(f"median joint_works per dyad: {F['joint_works'].median():.1f}; median junior total_publications (per dyad): "
        f"{F['jun_total_pubs'].median():.1f}; median junior total_publications (distinct juniors): "
        f"{F.drop_duplicates('jun_node')['jun_total_pubs'].median():.1f}", force=True)
    log(f"median jun_outside_share: {F['jun_outside_share'].median():.3f}", force=True)


def section_population(T, NI, F, P, F2D):
    header("D. SECTION 3.1 -- WHOLE NETWORK vs DYAD PARTNERS (v2 rule, primary topic)", force=True)
    domT, fldT = classify(T, "primary", True, F2D)
    domP, fldP = P.set_index("node")["domain"], P.set_index("node")["field"]

    def dist(s):
        n = s.value_counts()
        return pd.DataFrame({"n": n, "% of all": n / n.sum() * 100, "% of known": n / n.drop(UNKNOWN, errors="ignore").sum() * 100})

    dn, dp = dist(domT), dist(domP)
    D = pd.concat({"whole network": dn, "dyad partners": dp}, axis=1)
    D = D.reindex([i for i in dn.index if i != UNKNOWN] + [UNKNOWN])
    D.loc[UNKNOWN, [("whole network", "% of known"), ("dyad partners", "% of known")]] = np.nan
    log(f"domain (whole network N = {len(T):,}; dyad partners N = {len(P):,}):", force=True)
    log_table(D, "population_domain_network_vs_partners", 2, force=True)
    fn, fp = dist(fldT).drop(UNKNOWN), dist(fldP).drop(UNKNOWN)
    topn, topp = fn.head(TOP_FIELDS).index.tolist(), fp.head(TOP_FIELDS).index.tolist()
    rows = list(dict.fromkeys(topn + topp))
    Fd = pd.concat({"whole network": fn.reindex(rows), "dyad partners": fp.reindex(rows)}, axis=1)
    Fd[("whole network", "rank")] = [topn.index(r) + 1 if r in topn else np.nan for r in rows]
    Fd[("dyad partners", "rank")] = [topp.index(r) + 1 if r in topp else np.nan for r in rows]
    Fd = Fd.sort_index(axis=1, level=0, sort_remaining=False)
    log(f"\nfields: union of the {TOP_FIELDS} largest in each population (% of known):", force=True)
    log_table(Fd, "population_fields_network_vs_partners", 2, force=True)

    header("E. SEEDS (depth 0) IN THE DYADS WHOSE FIELD IS NOT COMPUTER SCIENCE", force=True)
    seeds = P[P["depth_lbl"] == "depth 0"]["node"]
    Sd = NI.loc[seeds, ["name", "primary_topic_field", "merged", "oa_status", "cs_relevance"]].copy()
    Sd["v2 field"] = fldP.reindex(seeds).to_numpy()
    nonCS = Sd[Sd["v2 field"] != "Computer Science"].sort_values("cs_relevance", ascending=False)
    log(f"seeds in the dyads: {len(Sd)}; with v2 field Computer Science: {(Sd['v2 field'] == 'Computer Science').sum()}; "
        f"other: {len(nonCS)}", force=True)
    log_table(nonCS.reset_index(drop=True), "seeds_not_cs", 1, force=True)

    header("F. MEDIAN cs_relevance BY primary_topic_field (dyad partners, v2 field; -1 = not computed excluded)", force=True)
    cs = pd.DataFrame({"field": fldP, "cs": NI["cs_relevance"].reindex(fldP.index).astype(float)})
    C = cs.groupby("field")["cs"].agg(n="size", n_with_cs="count", median="median", mean="mean")
    C = C.sort_values("median", ascending=False)
    log_table(C, "cs_relevance_by_field_partners", 2, force=True)
    paper_numbers([
        "whole network: " + "; ".join(f"{k} {D.loc[k, ('whole network', '% of all')]:.1f}%" for k in D.index),
        "dyad partners: " + "; ".join(f"{k} {D.loc[k, ('dyad partners', '% of all')]:.1f}%" for k in D.index),
        "largest fields, whole network (% of known): " + "; ".join(f"{k} {fn.loc[k, '% of known']:.1f}%" for k in topn),
        "largest fields, dyad partners (% of known): " + "; ".join(f"{k} {fp.loc[k, '% of known']:.1f}%" for k in topp),
        f"seeds in the dyads: {len(Sd)}, of which {len(nonCS)} not Computer Science"])
    STATE["quiet"] = False


def figures(cls_label):
    for kind in ["field", "domain"]:
        path = os.path.join(OUT_DIR, f"patterns_by_senior_{kind}.csv")
        D = pd.read_csv(path, index_col=0)
        li_all = D.loc["ALL DYADS", "LI %"]
        D = D.drop(index=["ALL DYADS", UNKNOWN], errors="ignore")
        fig, ax = plt.subplots(figsize=(9, 5.2))
        x = np.arange(len(D))
        bottom = np.zeros(len(D))
        for p in PATTERNS:
            ax.bar(x, D[f"{p} %"], 0.7, bottom=bottom, color=FIG_COLORS[p], edgecolor="white", linewidth=0.6)
            bottom += D[f"{p} %"].to_numpy()
        ax.axhline(li_all, color="black", ls="--", lw=1.2)
        for xi, v in enumerate(D["MI %"] + D["HI %"]):
            ax.text(xi, 101, f"{v:.1f}", ha="center", va="bottom", fontsize=11)
        ax.set_ylim(0, 108)
        ax.set_xlim(-0.6, len(D) - 0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(D.index, rotation=35, ha="right", rotation_mode="anchor", fontsize=12)
        ax.tick_params(axis="y", labelsize=12)
        ax.set_ylabel("Share of dyads (%)", fontsize=14, fontweight="bold")
        ax.set_xlabel(f"Senior partner's {kind} ({cls_label})", fontsize=14, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        handles = [Patch(color=FIG_COLORS[p], label=p) for p in PATTERNS]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        out = os.path.join(OUT_DIR, f"FD1_patterns_by_{kind}.png")
        fig.savefig(out, dpi=300)
        plt.close(fig)
        log(f"figure: {out} (from {os.path.basename(path)}; numbers above the bars: MI + HI %; dashed line: "
            f"LI share of all dyads {li_all:.2f}%)", force=True)


def compare(Ma, Mb, la, lb, prefixes, name):
    rows = []
    for k, (kind, va) in Ma.d.items():
        if not any(k.startswith(p) for p in prefixes):
            continue
        vb = Mb.d.get(k, (kind, np.nan))[1]
        diff = vb - va
        if kind == "pp":
            flag = abs(diff) > PP_TOL
            rel = np.nan
        else:
            rel = diff / abs(va) if pd.notna(va) and abs(va) > 1e-12 else np.nan
            flag = pd.notna(rel) and abs(rel) > REL_TOL
        rows.append({"metric": k, "kind": kind, la: va, lb: vb, "diff": diff, "rel diff": rel,
                     "FLAG": "<<" if flag else ""})
    for k, (kind, vb) in Mb.d.items():          # metrics only in b (e.g. a field that enters the top 10)
        if k not in Ma.d and any(k.startswith(p) for p in prefixes):
            rows.append({"metric": k, "kind": kind, la: np.nan, lb: vb, "diff": np.nan, "rel diff": np.nan,
                         "FLAG": "new"})
    C = pd.DataFrame(rows).set_index("metric")
    log_table(C, name, 4, force=True)
    return C


# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", choices=["primary", "summed"], default=CLASSIFICATION)
    cls = ap.parse_args().classification
    alt = "summed" if cls == "primary" else "primary"
    cls_label = {"primary": "OpenAlex primary topic", "summed": "OpenAlex topics, summed counts"}
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        log(f"CLASSIFICATION = {cls} (robustness: {alt}); merged OpenAlex ids -> Unknown", force=True)
        W = load_module(RQ3_WITHIN_PY, "rq3_within_senior")
        W.OUT_DIR = OUT_DIR
        T = load_module(RQ3_TREE_PY, "rq3_tree")
        F, NI, TT, F2D = load_base()
        log(f"field -> domain map: {len(F2D)} fields, each with exactly one domain", force=True)
        section_merged(TT, NI)
        sets = {"CHY": list(W.SETS["CHY"]), "CORE": CORE}

        # ---------------- main variant (v2) ----------------
        Mv2 = Metrics()
        Fm, dom, fld = make_variant(F, NI, cls, True, F2D)
        log(f"\nv2 ({cls}): dyads whose senior is Unknown {(Fm['sen_field'] == UNKNOWN).sum():,} "
            f"({(Fm['sen_field'] == UNKNOWN).mean() * 100:.2f}%); junior {(Fm['jun_field'] == UNKNOWN).sum():,} "
            f"({(Fm['jun_field'] == UNKNOWN).mean() * 100:.2f}%)", force=True)
        P = analysis_population(Fm, dom, fld, Mv2)
        analysis_patterns(Fm, Mv2, f"v2, {cls}")
        section_consistency(W, Fm)
        analysis_fe(Fm, W, Mv2, sets, f"v2, {cls}")
        S = analysis_cart(Fm, T, Mv2)
        tree_check(S)
        analysis_match(Fm, W, Mv2, f"v2, {cls}")
        section_task4(Fm)
        section_population(TT, NI, Fm, P, F2D)
        figures(cls_label[cls])

        # ---------------- v1 rule (merged ids kept), same classification ----------------
        header("G. RECOMPUTING THE v1 RULE (merged ids keep their field) FOR THE COMPARISON", force=True)
        Mv1 = Metrics()
        STATE.update(quiet=True, sub="variant_v1_merged_kept")
        Fa, doma, flda = make_variant(F, NI, cls, False, F2D)
        analysis_population(Fa, doma, flda, Mv1)
        analysis_patterns(Fa, Mv1, "v1")
        analysis_fe(Fa, W, Mv1, sets, "v1")
        analysis_match(Fa, W, Mv1, "v1")
        STATE.update(quiet=False, sub="")
        log("v1 variant done (tables in variant_v1_merged_kept/).", force=True)
        v = Mv1.d.get("2 Cramer's V | senior field, all categories", ("V", np.nan))[1]
        log(f"check against the v1 report (Rq3_fields.py): Cramer's V senior field = {v:.4f} (v1 report: 0.2098)", force=True)

        # ---------------- alternative classification (v2 rule) ----------------
        header(f"H. ROBUSTNESS: CLASSIFICATION = {alt} (analyses 2, 3a, 4)", force=True)
        Malt = Metrics()
        STATE.update(quiet=True, sub=f"variant_{alt}")
        Fb, _, _ = make_variant(F, NI, alt, True, F2D)
        analysis_patterns(Fb, Malt, alt)
        analysis_fe(Fb, W, Malt, sets, alt)
        analysis_match(Fb, W, Malt, alt)
        STATE.update(quiet=False, sub="")
        log(f"{alt} variant done (tables in variant_{alt}/). Summed field = column field; domain derived from the field.",
            force=True)
        agree = (Fm["sen_field"] == Fb["sen_field"]).mean() * 100
        log(f"senior field identical in the two classifications: {agree:.2f}% of dyads", force=True)

        # ---------------- comparisons ----------------
        header("I. v1 (merged ids kept) vs v2 (merged ids -> Unknown): KEY NUMBERS", force=True)
        log(f"FLAG '<<': percent shares moved by more than {PP_TOL} percentage point; coefficients, V, R2 and ratios "
            f"moved by more than {REL_TOL:.0%} relative.", force=True)
        C1 = compare(Mv1, Mv2, "v1", "v2", ["1 ", "2 ", "3a ", "4 "], "compare_v1_v2")
        header(f"J. {cls} vs {alt} (both with the v2 rule): KEY NUMBERS", force=True)
        keep2 = ["2 Cramer's V", "2 HI range", "2 MIHI range", "3a R2", "3a coef", "3a ratio", "4 coef | same_field",
                 "4 Cramer's V", "4 same_field %"]
        C2 = compare(Mv2, Malt, cls, alt, keep2, f"compare_{cls}_{alt}")

        header("K. SUMMARY: FLAGGED CHANGES v1 -> v2", force=True)
        fl = C1[C1["FLAG"] == "<<"]
        log(f"{len(fl)} of {len(C1)} key numbers moved beyond the thresholds:", force=True)
        log(fl.round(4).to_string() if len(fl) else "  none", force=True)
        new = C1[C1["FLAG"] == "new"]
        if len(new):
            log("categories present only in v2:", new.round(4).to_string(), force=True)
        fl2 = C2[C2["FLAG"] == "<<"]
        log(f"\n{cls} vs {alt}: {len(fl2)} of {len(C2)} key numbers differ beyond the thresholds:", force=True)
        log(fl2.round(4).to_string() if len(fl2) else "  none", force=True)
    finally:
        with open(os.path.join(OUT_DIR, "rq3_fields_v2_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
