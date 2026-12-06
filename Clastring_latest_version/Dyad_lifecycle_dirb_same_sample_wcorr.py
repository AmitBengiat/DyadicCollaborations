#!/usr/bin/env python3
"""
Robustness check -- decomposition of log r with the CORRECTED collaborative
output W, on the SAME stratified sample of 20,763 dyads that was used for the
in-graph vs. uncorrected record-based comparison
(dirB_coverage/dirB_coverage_report_min5_age15.txt).

What is held fixed, so that ONLY the measure of W changes:
  - the dyads: the same stratified sample (at most 7,000 per cluster,
    random seed 42) drawn from the ORIGINAL tau=5 run (run_min5_age15);
  - the ages at which each dyad is observed (trajectory length of that run);
  - the cluster labels used for the gap decomposition and the pseudo-R^2
    (the original run's labels, exactly as in the coverage report).

Versions of W computed on these dyads:
  1. in-graph W (dyad_events/node_events)          -- sanity check: should
     reproduce the coverage report (joint works = 3.9% at age 0, 10.3% at 9);
  2. corrected W (node_events_final, Stage W3)      -- the missing number.
As a secondary view, the corrected version is also reported with the
corrected run's own cluster labels (run_min5_age15_Wcorr).

    log r = log K + log(w/K) - 0.5 log W_s - 0.5 log W_j   (exact identity)
    senior = partner with the larger W at the dyad's first year (per version)

No Neo4j needed. Place this file in Clastring_latest_version (next to the
dyad_events/ folder and the run_* folders) and press Run in PyCharm.
Output: dirB_same_sample/dirB_same_sample_report_min5_age15.txt
"""

import os

import numpy as np
import pandas as pd

SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT    = os.path.dirname(SCRIPT_DIR)
EVENTS_DIR      = os.path.join(SCRIPT_DIR, "dyad_events")
DYAD_EVENTS_DIR = os.path.join(EVENTS_DIR, "dyad_events")
NODE_EVENTS_DIR = os.path.join(EVENTS_DIR, "node_events")
OUT_DIR         = os.path.join(SCRIPT_DIR, "dirB_same_sample")

# The three inputs below are searched for automatically in the project folder
# if they are not at these paths. You can also paste a full path here.
OLD_ASSIGN = os.path.join(SCRIPT_DIR, "run_min5_age15", "dyad_cluster_assignments_min5_age15.csv")
NEW_ASSIGN = os.path.join(SCRIPT_DIR, "run_min5_age15_Wcorr",
                          "dyad_cluster_assignments_min5_age15_Wcorr.csv")
NODE_EVENTS_FINAL_CANDIDATES = [
    os.path.join(SCRIPT_DIR, "node_events_final"),
    os.path.join(PROJECT_ROOT, "W_correction", "node_events_final"),
    os.path.join(SCRIPT_DIR, "W_correction", "node_events_final"),
]

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events", "node_events",
             "node_events_final", "node_events_corrected", "node_summary_corrected"}

MAX_PER_CLUSTER = 7_000
RANDOM_STATE    = 42
AGES            = [0, 9]
PAIR            = ["a_idx", "b_idx"]
GROUPS          = ["LS", "MR", "HD"]
TERMS           = ["logK", "logTeam", "senior", "junior"]
EXPECTED        = {"n_age0": 20_763, "graph_logK_age0": 3.9, "graph_logK_age9": 10.3}

pd.set_option("display.width", 200)


# ----------------------------------------------------------------------
# Locating inputs
# ----------------------------------------------------------------------
def find_file(configured):
    """Return `configured` if it exists, else search PROJECT_ROOT for a file with that name."""
    if os.path.isfile(configured):
        return configured
    name = os.path.basename(configured)
    print(f"  {name} not at {os.path.dirname(configured)} -- searching {PROJECT_ROOT} ...")
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if name in filenames:
            hits.append(os.path.join(dirpath, name))
    for h in hits:
        print(f"    found: {h}")
    if len(hits) > 1:
        print("    several copies found -- using the first; set the path at the top to choose another")
    return hits[0] if hits else None


def find_dir(candidates, name):
    for p in candidates:
        if os.path.isdir(p):
            return p
    print(f"  {name} not at the expected places -- searching {PROJECT_ROOT} ...")
    for dirpath, dirnames, _ in os.walk(PROJECT_ROOT):
        if name in dirnames:
            hit = os.path.join(dirpath, name)
            print(f"    found: {hit}")
            return hit
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
    return None


# ----------------------------------------------------------------------
# Sample (identical to the coverage check)
# ----------------------------------------------------------------------
def draw_sample(assign):
    """Same draw as the coverage script: per cluster, at most 7,000 dyads, seed 42."""
    parts = [g.sample(n=min(len(g), MAX_PER_CLUSTER), random_state=RANDOM_STATE)
             for _, g in assign.groupby("cluster")]
    return pd.concat(parts, ignore_index=True)


def load_assignments(path, cols):
    df = pd.read_csv(path)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{path} lacks columns {missing}")
    df = df[cols].copy()
    for c in cols:
        df[c] = df[c].astype("int64")
    return df


# ----------------------------------------------------------------------
# Reading events for the sampled dyads / researchers only
# ----------------------------------------------------------------------
def read_filtered(path, columns, col, values):
    values = list(values)
    try:
        return pd.read_parquet(path, columns=columns, filters=[(col, "in", values)])
    except Exception:
        df = pd.read_parquet(path, columns=columns)
        return df[df[col].isin(values)]


def node_cumulative(node_ev):
    node_ev = node_ev.copy()
    node_ev["node_idx"] = node_ev["node_idx"].astype("int64")
    node_ev["year"] = node_ev["year"].astype("int64")
    nc = (node_ev.groupby(["node_idx", "year"], as_index=False)["contrib"].sum()
                 .sort_values(["node_idx", "year"]))
    nc["cum"] = nc.groupby("node_idx")["contrib"].cumsum()
    return nc


def attach_cum(skel, node_cum, node_col, out_col):
    left = skel.sort_values("year").copy()
    left["node_idx"] = left[node_col].astype("int64")
    left["year"] = left["year"].astype("int64")
    right = node_cum[["node_idx", "year", "cum"]].sort_values("year")
    m = pd.merge_asof(left, right, on="year", by="node_idx", direction="backward")
    return m.drop(columns=["node_idx"]).rename(columns={"cum": out_col})


def joint_components(ev, sample, ages):
    """One row per (dyad, age) observed (age < length): cumulative K and w at t0+age."""
    ev = ev.copy()
    for c in ["a_idx", "b_idx", "year"]:
        ev[c] = ev[c].astype("int64")
    dy = (ev.groupby(PAIR + ["year"])
            .agg(k=("contrib", "size"), c=("contrib", "sum"))
            .reset_index().sort_values(PAIR + ["year"]))
    dy["K"] = dy.groupby(PAIR)["k"].cumsum()
    dy["w"] = dy.groupby(PAIR)["c"].cumsum()
    parts = []
    for a in ages:
        sub = sample.loc[sample["length"] > a, PAIR + ["cluster", "first_year"]].copy()
        sub["age"] = a
        sub["year"] = (sub["first_year"] + a).astype("int64")
        parts.append(sub)
    skel = pd.concat(parts, ignore_index=True).sort_values("year")
    return pd.merge_asof(skel, dy[PAIR + ["year", "K", "w"]].sort_values("year"),
                         on="year", by=PAIR, direction="backward")


# ----------------------------------------------------------------------
# Decomposition
# ----------------------------------------------------------------------
def build_terms(comp, wa, wb):
    """Senior = larger W at age 0, decided within each version of W."""
    base = comp[comp["age"] == 0][PAIR + [wa, wb]].rename(columns={wa: "Wa0", wb: "Wb0"})
    d = comp.merge(base, on=PAIR, how="inner")
    a_sen = d["Wa0"] >= d["Wb0"]
    d["Ws"] = np.where(a_sen, d[wa], d[wb])
    d["Wj"] = np.where(a_sen, d[wb], d[wa])
    d = d[(d["K"] > 0) & (d["w"] > 0) & (d["Ws"] > 0) & (d["Wj"] > 0)].copy()
    d["logK"] = np.log(d["K"])
    d["logTeam"] = np.log(d["w"] / d["K"])
    d["senior"] = -0.5 * np.log(d["Ws"])
    d["junior"] = -0.5 * np.log(d["Wj"])
    d["logr"] = d[TERMS].sum(axis=1)
    return d


def variance_shares(d):
    y = d["logr"].to_numpy()
    v = y.var(ddof=1)
    return {t: np.cov(d[t].to_numpy(), y, ddof=1)[0, 1] / v * 100 for t in TERMS}


def gap_shares(d, group_col):
    means = d.groupby(group_col)[TERMS + ["logr"]].mean()
    out = {}
    for g in ["MR", "HD"]:
        if g in means.index and "LS" in means.index:
            diff = means.loc[g] - means.loc["LS"]
            out[f"{g}-LS"] = {**{t: diff[t] / diff["logr"] * 100 for t in TERMS},
                              "gap": diff["logr"]}
    return out


def pseudo_r2(d, cols, cluster_col):
    import statsmodels.api as sm
    X = d[cols]
    X = sm.add_constant((X - X.mean()) / X.std())
    return sm.MNLogit(d[cluster_col].astype(int), X).fit(disp=0, maxiter=200).prsquared


def name_clusters(d, cluster_col):
    """LS / MR / HD by increasing mean log r at age 0."""
    order = d[d["age"] == 0].groupby(cluster_col)["logr"].mean().sort_values().index.tolist()
    return dict(zip(order, GROUPS))


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, "dirB_same_sample_report_min5_age15.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    for p in [DYAD_EVENTS_DIR, NODE_EVENTS_DIR]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Not found: {p}")
    print("Locating inputs ...")
    old_assign = find_file(OLD_ASSIGN)
    if old_assign is None:
        raise FileNotFoundError("dyad_cluster_assignments_min5_age15.csv (original tau=5 run) not found "
                                "anywhere in the project; set OLD_ASSIGN at the top.")
    new_assign = find_file(NEW_ASSIGN)
    final_dir = find_dir(NODE_EVENTS_FINAL_CANDIDATES, "node_events_final")
    if final_dir is None:
        raise FileNotFoundError("node_events_final not found anywhere in the project; "
                                "set NODE_EVENTS_FINAL_CANDIDATES at the top.")

    print("Drawing the stratified sample from the original tau=5 run ...")
    old = load_assignments(old_assign, ["a_idx", "b_idx", "cluster", "first_year", "length"])
    sample = draw_sample(old)
    del old

    print("Loading joint works of the sampled dyads ...")
    ev = read_filtered(DYAD_EVENTS_DIR, ["a_idx", "b_idx", "year", "contrib"],
                       "a_idx", pd.unique(sample["a_idx"]))
    ev = ev.merge(sample[PAIR], on=PAIR, how="inner")
    comp = joint_components(ev, sample, AGES)
    del ev

    nodes = pd.unique(pd.concat([sample["a_idx"], sample["b_idx"]]))
    for label, path, col_a, col_b in [("in-graph", NODE_EVENTS_DIR, "Wa_graph", "Wb_graph"),
                                      ("corrected", final_dir, "Wa_corr", "Wb_corr")]:
        print(f"Loading {label} W from {path} ...")
        nc = node_cumulative(read_filtered(path, ["node_idx", "year", "contrib"], "node_idx", nodes))
        comp = attach_cum(comp, nc, "a_idx", col_a)
        comp = attach_cum(comp, nc, "b_idx", col_b)
        del nc

    has_new = new_assign is not None
    if has_new:
        new = load_assignments(new_assign, ["a_idx", "b_idx", "cluster"]).rename(
            columns={"cluster": "cluster_new"})
        comp = comp.merge(new, on=PAIR, how="left")
        n_matched = comp.loc[comp["age"] == 0, "cluster_new"].notna().sum()
    else:
        comp["cluster_new"] = np.nan
        n_matched = 0

    log("ROBUSTNESS -- decomposition of log r on the same stratified sample, "
        "in-graph vs. corrected W")
    log(f"Original run's labels: {old_assign}")
    log(f"Corrected run's labels: {new_assign if has_new else 'NOT FOUND -- secondary view skipped'}")
    log(f"Corrected W source: {final_dir}")
    log(f"Sampled dyads: {len(sample):,} (expected {EXPECTED['n_age0']:,}); "
        f"matched to the corrected run's labels: {n_matched:,}")

    versions = [("in-graph W", "Wa_graph", "Wb_graph"), ("corrected W", "Wa_corr", "Wb_corr")]
    terms = {label: build_terms(comp, wa, wb) for label, wa, wb in versions}

    # cluster names: original labels named by in-graph log r (as in the coverage report);
    # corrected run's labels named by corrected log r
    old_names = name_clusters(terms["in-graph W"], "cluster")
    log("Original labels: " + ", ".join(f"cluster {k} = {v}" for k, v in old_names.items()))
    new_names = {}
    if has_new:
        new_names = name_clusters(terms["corrected W"].dropna(subset=["cluster_new"]), "cluster_new")
        log("Corrected run's labels: " + ", ".join(f"cluster {int(k)} = {v}" for k, v in new_names.items()))
    for d in terms.values():
        d["group_old"] = d["cluster"].map(old_names)
        d["group_new"] = d["cluster_new"].map(new_names)

    checks = {}
    for label, _, _ in versions:
        d_all = terms[label]
        log("\n" + "=" * 78)
        log(f"=== Decomposition with {label} ===")
        log("=" * 78)
        for a in AGES:
            d = d_all[d_all["age"] == a]
            vs = variance_shares(d)
            checks[(label, a)] = vs["logK"]
            log(f"\n-- age {a} (n={len(d):,}) --")
            log("Variance shares (%): " + ", ".join(f"{t}: {v:.1f}" for t, v in vs.items()))
            for k, v in gap_shares(d, "group_old").items():
                log(f"Gap {k} (original labels): total {v['gap']:+.3f} log units; shares (%): "
                    + ", ".join(f"{t}: {v[t]:.0f}" for t in TERMS))
            if label == "corrected W" and has_new:
                dn = d.dropna(subset=["group_new"])
                for k, v in gap_shares(dn, "group_new").items():
                    log(f"Gap {k} (corrected run's labels): total {v['gap']:+.3f} log units; shares (%): "
                        + ", ".join(f"{t}: {v[t]:.0f}" for t in TERMS))
            if a == 0:
                for lab_name, ccol, dd in [("original labels", "cluster", d),
                                           ("corrected run's labels", "cluster_new",
                                            d.dropna(subset=["cluster_new"]))]:
                    if ccol == "cluster_new" and (label == "in-graph W" or not has_new):
                        continue
                    try:
                        log(f"Cluster prediction, pseudo-R2 ({lab_name}): " + ", ".join(
                            f"{name}={pseudo_r2(dd, cols, ccol):.3f}" for name, cols in [
                                ("relational (K)", ["logK"]),
                                ("structural (team+outputs)", ["logTeam", "senior", "junior"]),
                                ("all four", TERMS)]))
                    except Exception as e:
                        log(f"(pseudo-R2 failed: {type(e).__name__}: {e})")

    log("\n" + "=" * 78)
    log("=== Sanity check against the coverage report (same dyads, in-graph W) ===")
    for a, key in [(0, "graph_logK_age0"), (9, "graph_logK_age9")]:
        got = checks[("in-graph W", a)]
        ok = abs(got - EXPECTED[key]) < 0.15
        log(f"age {a}: joint-works share {got:.1f}% vs. {EXPECTED[key]:.1f}% in the coverage report"
            f" -> {'OK, same sample' if ok else 'MISMATCH -- tell Claude'}")

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()