#!/usr/bin/env python3
"""
Direction B -- what does normalized collaboration intensity actually measure?

The cumulative Salton intensity used in the paper,
    r = w / sqrt(W_s * W_j),
can be split EXACTLY (no model, no approximation) into four additive terms
on the log scale:

    log r = log K                (how many joint works the pair has)
          + log (w / K)          (team size: mean weight 1/(n-1) per joint work)
          - 0.5 log W_s          (collaborative output of the senior partner)
          - 0.5 log W_j          (collaborative output of the junior partner)

K is the "relational" part -- how much the two actually work together. The
other three terms are "structural": they depend on team size and on how much
each partner produces with everyone else. ("Senior" = the partner with the
larger W at the dyad's first year t0.)

For the dyads of one run of the paper (default: _min5_age15) the script
reports, at dyad ages 0, 4, 9 and 14:

  1. VARIANCE DECOMPOSITION of log r across dyads: the share of the variance
     contributed by each term, Cov(term, log r) / Var(log r). The four shares
     sum to 1 exactly.
  2. BETWEEN-CLUSTER DECOMPOSITION: how much of the difference in mean log r
     between HD / MR and LS comes from each term.
  3. DYNAMICS: the change in each term from age 0 to ages 9 and 14, per
     cluster -- i.e., WHY each cluster's intensity rises or falls.
  4. How well each term predicts cluster membership on its own
     (multinomial logit, McFadden pseudo-R^2), at age 0.

Note: the decomposition uses the raw cumulative r (before smoothing); the
smoothed series used for clustering is a moving average of it.

No Neo4j needed. Just press Run in PyCharm.
Output: dirB_decomposition/dirB_report<suffix>.txt
"""

import os
import argparse

import numpy as np
import pandas as pd

SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
# Shared event tables of the pipeline (READ only) -- lives in the original clustering folder.
EVENTS_DIR      = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\Clastring_latest_version\dyad_events"
DYAD_EVENTS_DIR = os.path.join(EVENTS_DIR, "dyad_events")
NODE_EVENTS_DIR = os.path.join(EVENTS_DIR, "node_events")
OUT_DIR         = os.path.join(SCRIPT_DIR, "dirB_decomposition")

AGES   = [0, 4, 9, 14]
PAIR   = ["a_idx", "b_idx"]
GROUPS = ["LS", "MR", "HD"]
TERMS  = ["logK", "logTeam", "senior", "junior"]
TERM_LABELS = {
    "logK":    "joint works  (log K)",
    "logTeam": "team size    (log w/K)",
    "senior":  "senior output(-0.5 log W_s)",
    "junior":  "junior output(-0.5 log W_j)",
}

pd.set_option("display.width", 200)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, default="_min5_age15")
    p.add_argument("--node-events-dir", type=str, default=None,
                   help="Source of W (default: original in-graph node_events). "
                        "For the corrected W, pass the node_events_final folder.")
    return p.parse_args()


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
    """One row per (dyad, age) for every age the dyad is observed at
    (age < trajectory length): cumulative K, w, W_a, W_b at year t0+age."""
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
    """Orient partners (senior = larger W at age 0) and build the four terms."""
    base = comp[comp["age"] == 0][PAIR + ["Wa", "Wb"]].rename(columns={"Wa": "Wa0", "Wb": "Wb0"})
    comp = comp.merge(base, on=PAIR, how="inner")
    a_sen = comp["Wa0"] >= comp["Wb0"]
    comp["Ws"] = np.where(a_sen, comp["Wa"], comp["Wb"])
    comp["Wj"] = np.where(a_sen, comp["Wb"], comp["Wa"])
    comp = comp[(comp["K"] > 0) & (comp["w"] > 0) & (comp["Ws"] > 0) & (comp["Wj"] > 0)].copy()
    comp["logK"] = np.log(comp["K"])
    comp["logTeam"] = np.log(comp["w"] / comp["K"])
    comp["senior"] = -0.5 * np.log(comp["Ws"])
    comp["junior"] = -0.5 * np.log(comp["Wj"])
    comp["logr"] = comp[TERMS].sum(axis=1)
    return comp


def variance_shares(df):
    y = df["logr"].to_numpy()
    v = y.var(ddof=1)
    return {t: np.cov(df[t].to_numpy(), y, ddof=1)[0, 1] / v for t in TERMS}


# ----------------------------------------------------------------------
def main():
    args = parse_args()
    suffix = args.run_suffix
    run_dir = os.path.join(SCRIPT_DIR, f"run{suffix}")
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, f"dirB_report{suffix}.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    assign = pd.read_csv(os.path.join(run_dir, f"dyad_cluster_assignments{suffix}.csv"),
                         usecols=["a_idx", "b_idx", "cluster", "first_year", "length"])
    for c in ["a_idx", "b_idx", "first_year", "length"]:
        assign[c] = assign[c].astype("int64")

    print("Loading dyad_events ...")
    ev = pd.read_parquet(DYAD_EVENTS_DIR, columns=["a_idx", "b_idx", "year", "contrib"])
    ev["a_idx"] = ev["a_idx"].astype("int64")
    ev["b_idx"] = ev["b_idx"].astype("int64")
    ev["year"] = ev["year"].astype("int64")
    ev = ev.merge(assign[PAIR], on=PAIR, how="inner")

    print("Loading node_events ...")
    nodes = pd.unique(pd.concat([assign["a_idx"], assign["b_idx"]]))
    ne_dir = args.node_events_dir or NODE_EVENTS_DIR
    print(f"  W source: {ne_dir}")
    ne = pd.read_parquet(ne_dir, columns=["node_idx", "year", "contrib"])
    ne["node_idx"] = ne["node_idx"].astype("int64")
    ne["year"] = ne["year"].astype("int64")
    ne = ne[ne["node_idx"].isin(nodes)]
    nc = node_cumulative(ne)
    del ne

    print("Computing components ...")
    comp = add_terms(components_at_ages(ev, nc, assign, AGES))
    del ev, nc

    order = comp[comp["age"] == 0].groupby("cluster")["logr"].mean().sort_values().index.tolist()
    name_map = dict(zip(order, GROUPS))
    comp["group"] = comp["cluster"].map(name_map)

    log(f"DIRECTION B -- decomposition of collaboration intensity, run {suffix}")
    log(f"W source: {args.node_events_dir or NODE_EVENTS_DIR}")
    log("log r = log K + log(w/K) - 0.5 log W_s - 0.5 log W_j   (exact identity)")
    log("Cluster naming by mean log r at age 0: " +
        ", ".join(f"cluster {k} = {v}" for k, v in name_map.items()))
    log("\nDyads observed at each age:")
    log(comp.groupby(["age", "group"]).size().unstack().reindex(columns=GROUPS).to_string())

    # ---- 1. variance decomposition ----
    log("\n=== 1. Share of the variance of log r contributed by each term (sums to 1) ===")
    tab = pd.DataFrame({a: variance_shares(comp[comp["age"] == a]) for a in AGES}).T
    tab.columns = [TERM_LABELS[t] for t in TERMS]
    tab.index.name = "age"
    log((tab * 100).round(1).to_string())
    log("Relational part = joint works; structural part = team size + senior output + junior output.")

    # ---- 2. between-cluster decomposition ----
    log("\n=== 2. Mean of each term by cluster, and decomposition of the gap to LS ===")
    for a in [0, 9]:
        sub = comp[comp["age"] == a]
        means = sub.groupby("group")[TERMS + ["logr"]].mean().reindex(GROUPS)
        log(f"\n-- age {a}: means --")
        log(means.round(3).to_string())
        for g in ["MR", "HD"]:
            diff = means.loc[g] - means.loc["LS"]
            total = diff["logr"]
            parts = ", ".join(f"{TERM_LABELS[t].split('(')[0].strip()}: {diff[t]:+.3f} "
                              f"({diff[t] / total * 100:.0f}%)" for t in TERMS)
            log(f"  {g} - LS: total log-r gap {total:+.3f} = {parts}")

    # ---- 3. dynamics ----
    log("\n=== 3. Change in each term from age 0, per cluster (dyads observed at both ages) ===")
    base = comp[comp["age"] == 0].set_index(PAIR)[TERMS + ["logr", "group"]]
    for a in [9, 14]:
        later = comp[comp["age"] == a].set_index(PAIR)[TERMS + ["logr"]]
        both = later.join(base, lsuffix="_a", rsuffix="_0", how="inner")
        rows = {}
        for g in GROUPS:
            s = both[both["group"] == g]
            rows[g] = {**{TERM_LABELS[t]: (s[f"{t}_a"] - s[f"{t}_0"]).mean() for t in TERMS},
                       "total change in log r": (s["logr_a"] - s["logr_0"]).mean(),
                       "n": len(s)}
        log(f"\n-- age 0 -> {a} --")
        log(pd.DataFrame(rows).T.reindex(GROUPS).round(3).to_string())

    # ---- 4. predictive power ----
    log("\n=== 4. Predicting cluster membership at age 0 (multinomial logit, McFadden pseudo-R^2) ===")
    try:
        import statsmodels.api as sm
        sub = comp[comp["age"] == 0].copy()
        y = sub["cluster"].astype(int)
        specs = {
            "joint works only (relational)": ["logK"],
            "team size only": ["logTeam"],
            "senior output only": ["senior"],
            "junior output only": ["junior"],
            "structural (team + both outputs)": ["logTeam", "senior", "junior"],
            "all four terms": TERMS,
            "log r itself": ["logr"],
        }
        for name, cols in specs.items():
            X = sub[cols]
            X = sm.add_constant((X - X.mean()) / X.std())
            m = sm.MNLogit(y, X).fit(disp=0, maxiter=200)
            log(f"  {name:36s} pseudo-R2 = {m.prsquared:.3f}")
    except Exception as e:
        log(f"  (multinomial models failed: {type(e).__name__}: {e})")

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()