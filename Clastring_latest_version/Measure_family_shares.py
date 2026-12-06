#!/usr/bin/env python3
"""
Other normalized measures -- does the conclusion depend on the choice of
normalization?

Every measure of the form  joint output / f(W_s, W_j)  splits into the same
four terms as Salton's cosine, only with different coefficients:

    log m = log K + g*log(w/K) - b_s*log W_s - b_j*log W_j   (+ const)

    Salton (cosine)            g=1  b_s=1/2  b_j=1/2   (the paper)
    Association strength       g=1  b_s=1    b_j=1
    Junior share, fractional   g=1  b_s=0    b_j=1     w / W_j
    Junior share, count        g=0  b_s=0    b_j=1     K / W_j  (mentorship studies)
    Senior share, count        g=0  b_s=1    b_j=0     K / W_s
The Jaccard index  w / (W_s + W_j - w)  is not additive; its correlations
with the terms are reported instead.

Same dyads, same ages and same corrected W as the paper (run _min5_age15_Wcorr,
folder node_events_final). Section 0 is a built-in check: it must reproduce
the paper's variance shares at age 0 (5.3 / 46.9 / 18.3 / 29.5).

Place this file in Clastring_latest_version (next to Dyad_lifecycle_dirB_decomposition.py).
No Neo4j needed. Just press Run in PyCharm.
Output: dirB_decomposition/dirB_measure_family_min5_age15_Wcorr.txt
"""

import os

import numpy as np
import pandas as pd

RUN_SUFFIX = "_min5_age15_Wcorr"
# Leave empty to search automatically. If several are found, paste the right
# full path here, e.g. r"C:\Users\AMIT\...\node_events_final"
NODE_EVENTS_FINAL = r""

SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT    = os.path.dirname(SCRIPT_DIR)
DYAD_EVENTS_DIR = os.path.join(SCRIPT_DIR, "dyad_events", "dyad_events")
OUT_DIR         = os.path.join(SCRIPT_DIR, "dirB_decomposition")

AGES   = [0, 4, 9, 14]
PAIR   = ["a_idx", "b_idx"]
GROUPS = ["LS", "MR", "HD"]
TERMS  = ["logK", "logTeam", "logWs", "logWj"]          # raw logs
LABELS = ["joint output", "team size", "senior output", "junior output"]

PAPER_AGE0 = [5.3, 46.9, 18.3, 29.5]                    # Table decomposition, age 0
PAPER_N0   = 188_099

MEASURES = {   # coefficients on (log K, log w/K, log W_s, log W_j)
    "Salton (cosine)":          (1, 1, -0.5, -0.5),
    "Association strength":     (1, 1, -1.0, -1.0),
    "Junior share, fractional": (1, 1,  0.0, -1.0),
    "Junior share, count":      (1, 0,  0.0, -1.0),
    "Senior share, count":      (1, 0, -1.0,  0.0),
}

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea"}
pd.set_option("display.width", 220)


# ----------------------------------------------------------------------
# locating the inputs
# ----------------------------------------------------------------------
def _walk_find(root, name, want_dir):
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        pool = dirnames if want_dir else filenames
        if name in pool:
            hits.append(os.path.join(dirpath, name))
    return hits


def locate(name, want_dir, preferred):
    exists = os.path.isdir if want_dir else os.path.isfile
    for p in preferred:
        if p and exists(p):
            return p
    hits = []
    for root in (SCRIPT_DIR, PROJECT_ROOT):
        hits = sorted(set(_walk_find(root, name, want_dir)))
        if hits:
            break
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise FileNotFoundError(f"Could not find '{name}' anywhere under {PROJECT_ROOT}.")
    raise FileNotFoundError(f"Several '{name}' were found. Paste the right one at the top "
                            f"of this script:\n  " + "\n  ".join(hits))


def read_events(path, cols):
    try:
        return pd.read_parquet(path, columns=cols)
    except Exception as e:
        raise RuntimeError(f"Could not read columns {cols} from {path}: "
                           f"{type(e).__name__}: {e}") from e


# ----------------------------------------------------------------------
# building the components (same code as Dyad_lifecycle_dirB_decomposition.py)
# ----------------------------------------------------------------------
def node_cumulative(node_ev):
    nc = (node_ev.groupby(["node_idx", "year"], as_index=False)["contrib"].sum()
                 .sort_values(["node_idx", "year"]))
    nc["cum"] = nc.groupby("node_idx")["contrib"].cumsum()
    nc["node_idx"] = nc["node_idx"].astype("int64")
    nc["year"] = nc["year"].astype("int64")
    return nc


def attach_cum(skel, node_cum, node_col, out_col):
    left = skel.sort_values("year").copy()
    left["node_idx"] = left[node_col].astype("int64")
    left["year"] = left["year"].astype("int64")
    right = node_cum[["node_idx", "year", "cum"]].sort_values("year")
    m = pd.merge_asof(left, right, on="year", by="node_idx", direction="backward")
    return m.drop(columns=["node_idx"]).rename(columns={"cum": out_col})


def components_at_ages(ev, node_cum, assign, ages):
    dy = (ev.groupby(PAIR + ["year"])
            .agg(k=("contrib", "size"), c=("contrib", "sum"))
            .reset_index().sort_values(PAIR + ["year"]))
    dy["K"] = dy.groupby(PAIR)["k"].cumsum()
    dy["w"] = dy.groupby(PAIR)["c"].cumsum()
    dy["year"] = dy["year"].astype("int64")

    parts = []
    for a in ages:
        sub = assign.loc[assign["length"] > a, PAIR + ["cluster", "first_year"]].copy()
        sub["age"] = a
        sub["year"] = (sub["first_year"] + a).astype("int64")
        parts.append(sub)
    skel = pd.concat(parts, ignore_index=True).sort_values("year")

    right = dy[PAIR + ["year", "K", "w"]].sort_values("year")
    skel = pd.merge_asof(skel, right, on="year", by=PAIR, direction="backward")
    skel = attach_cum(skel, node_cum, "a_idx", "Wa")
    skel = attach_cum(skel, node_cum, "b_idx", "Wb")
    return skel


def add_terms(comp):
    """Senior = larger W at age 0. Raw logs of the four quantities."""
    base = comp[comp["age"] == 0][PAIR + ["Wa", "Wb"]].rename(columns={"Wa": "Wa0", "Wb": "Wb0"})
    comp = comp.merge(base, on=PAIR, how="inner")
    a_sen = comp["Wa0"] >= comp["Wb0"]
    comp["Ws"] = np.where(a_sen, comp["Wa"], comp["Wb"])
    comp["Wj"] = np.where(a_sen, comp["Wb"], comp["Wa"])
    comp = comp[(comp["K"] > 0) & (comp["w"] > 0) & (comp["Ws"] > 0) & (comp["Wj"] > 0)].copy()
    comp["logK"] = np.log(comp["K"])
    comp["logTeam"] = np.log(comp["w"] / comp["K"])
    comp["logWs"] = np.log(comp["Ws"])
    comp["logWj"] = np.log(comp["Wj"])
    comp["logr"] = comp["logK"] + comp["logTeam"] - 0.5 * comp["logWs"] - 0.5 * comp["logWj"]
    return comp


# ----------------------------------------------------------------------
# the measures
# ----------------------------------------------------------------------
def parts_of(sub, coef):
    X = sub[TERMS].to_numpy(dtype=float) * np.asarray(coef, dtype=float)
    return X, X.sum(axis=1)


def shares(X, y):
    v = y.var(ddof=1)
    return [np.cov(X[:, m], y, ddof=1)[0, 1] / v * 100 for m in range(4)]


def log_jaccard(sub):
    denom = sub["Ws"] + sub["Wj"] - sub["w"]
    return np.log((sub["w"] / denom).where(denom > 0))


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, f"dirB_measure_family{RUN_SUFFIX}.txt")
    rep = []

    def log(line=""):
        print(line, flush=True)
        rep.append(line)

    # ---- inputs ----
    assign_name = f"dyad_cluster_assignments{RUN_SUFFIX}.csv"
    assign_path = locate(assign_name, False,
                         [os.path.join(SCRIPT_DIR, f"run{RUN_SUFFIX}", assign_name)])
    if not os.path.isdir(DYAD_EVENTS_DIR):
        raise FileNotFoundError(f"{DYAD_EVENTS_DIR} not found. Put this script in the same "
                                f"folder as Dyad_lifecycle_dirB_decomposition.py.")
    nef = locate("node_events_final", True,
                 [NODE_EVENTS_FINAL,
                  os.path.join(SCRIPT_DIR, "node_events_final"),
                  os.path.join(PROJECT_ROOT, "W_correction", "node_events_final")])

    log(f"OTHER NORMALIZED MEASURES -- run {RUN_SUFFIX}")
    log(f"assignments : {assign_path}")
    log(f"dyad events : {DYAD_EVENTS_DIR}")
    log(f"corrected W : {nef}")

    assign = pd.read_csv(assign_path, usecols=["a_idx", "b_idx", "cluster", "first_year", "length"])
    for c in ["a_idx", "b_idx", "first_year", "length"]:
        assign[c] = assign[c].astype("int64")

    print("Loading dyad events ...", flush=True)
    ev = read_events(DYAD_EVENTS_DIR, ["a_idx", "b_idx", "year", "contrib"])
    for c in ["a_idx", "b_idx", "year"]:
        ev[c] = ev[c].astype("int64")
    ev = ev.merge(assign[PAIR], on=PAIR, how="inner")

    print("Loading corrected node events ...", flush=True)
    nodes = pd.unique(pd.concat([assign["a_idx"], assign["b_idx"]]))
    ne = read_events(nef, ["node_idx", "year", "contrib"])
    ne["node_idx"] = ne["node_idx"].astype("int64")
    ne["year"] = ne["year"].astype("int64")
    ne = ne[ne["node_idx"].isin(nodes)]
    nc = node_cumulative(ne)
    del ne

    print("Computing components ...", flush=True)
    comp = add_terms(components_at_ages(ev, nc, assign, AGES))
    del ev, nc

    order = comp[comp["age"] == 0].groupby("cluster")["logr"].mean().sort_values().index.tolist()
    name_map = dict(zip(order, GROUPS))
    comp["group"] = comp["cluster"].map(name_map)
    log("Cluster naming by mean log r at age 0: " +
        ", ".join(f"cluster {k} = {v}" for k, v in name_map.items()))

    # ---- 0. check against the paper ----
    log("\n=== 0. CHECK: Salton variance shares at age 0 must match the paper ===")
    d0 = comp[comp["age"] == 0]
    s0 = shares(*parts_of(d0, MEASURES["Salton (cosine)"]))
    for lab, got, exp in zip(LABELS, s0, PAPER_AGE0):
        log(f"  {lab:14s} {got:6.1f}%   (paper {exp:.1f}%)")
    ok = all(abs(g - e) < 0.2 for g, e in zip(s0, PAPER_AGE0)) and len(d0) == PAPER_N0
    log(f"  n at age 0 = {len(d0):,}   (paper {PAPER_N0:,})")
    log("  RESULT: " + ("OK -- same data as the paper" if ok else
                         "MISMATCH -- do not use these numbers; send this report to Claude"))

    # ---- 1. variance shares per measure ----
    log("\n=== 1. Share of the variance of log m contributed by each term (%), per measure ===")
    log("Each row sums to 100. 'corr Salton' = correlation of log m with log r (Salton).")
    for a in AGES:
        sub = comp[comp["age"] == a]
        rows = {}
        for name, coef in MEASURES.items():
            X, y = parts_of(sub, coef)
            rows[name] = shares(X, y) + [np.corrcoef(y, sub["logr"])[0, 1]]
        tab = pd.DataFrame.from_dict(rows, orient="index", columns=LABELS + ["corr Salton"])
        log(f"\n-- age {a} (n={len(sub):,}) --")
        log(tab.round({**{l: 1 for l in LABELS}, "corr Salton": 3}).to_string())

        lj = log_jaccard(sub)
        corr = {lab: lj.corr(sub[t]) for lab, t in zip(LABELS, TERMS)}
        corr["Salton"] = lj.corr(sub["logr"])
        log("Jaccard (not additive), correlation of log J with: "
            + ", ".join(f"{k} {v:+.2f}" for k, v in corr.items())
            + "   [W terms are log W, so a negative sign is expected]")

    # ---- 2. clusters under each measure ----
    log("\n=== 2. Cluster means of log m and the share of each gap due to joint output ===")
    for a in [0, 9]:
        sub = comp[comp["age"] == a]
        g = sub["group"].to_numpy()
        rows = {}
        for name, coef in MEASURES.items():
            X, y = parts_of(sub, coef)
            mean = {grp: y[g == grp].mean() for grp in GROUPS}
            k = {grp: X[g == grp, 0].mean() for grp in GROUPS}
            gap_mr, gap_hd = mean["MR"] - mean["LS"], mean["HD"] - mean["LS"]
            rows[name] = {"LS": mean["LS"], "MR": mean["MR"], "HD": mean["HD"],
                          "MR-LS gap": gap_mr,
                          "K share MR-LS %": (k["MR"] - k["LS"]) / gap_mr * 100,
                          "HD-LS gap": gap_hd,
                          "K share HD-LS %": (k["HD"] - k["LS"]) / gap_hd * 100}
        log(f"\n-- age {a} --")
        log(pd.DataFrame(rows).T.round(2).to_string())

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()