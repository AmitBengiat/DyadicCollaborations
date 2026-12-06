#!/usr/bin/env python3
"""
Direction B WITHIN FIELD -- is the decomposition of collaboration intensity
an artifact of mixing research fields?

Same exact identity and the same code as Dyad_lifecycle_dirB_decomposition.py:
    log r = log K + log(w/K) - 0.5 log W_s - 0.5 log W_j
computed for the dyads of one run (default: the corrected-W run
_min5_age15_Wcorr) with the corrected W (node_events_final).

The field of a dyad is the mean CS relevance of its two partners (node
property cs_relevance, fetched once from Neo4j and cached). Dyads are split
into quartiles of this score; a stricter "both partners high-CS" subset is
also reported (both partners at or above the upper-quartile cut-off).

Sections of the report:
  0. Setup: paths, CS coverage, quartile cut-offs, cluster composition by
     quartile.
  A. POOLED -- a built-in check: must reproduce sections 1 and 4 of
     dirB_report_min5_age15_Wcorr.txt.
  B. PER STRATUM: variance shares at ages 0/4/9/14, the share of the MR-LS
     and HD-LS gaps due to joint works (log K) at ages 0 and 9, and how well
     K alone vs the structural terms predict the cluster at age 0.
  C. POOLED WITHIN FIELD: every term demeaned by quartile (field fixed
     effects) at each age; variance shares of the within-field variance.
  D. DYNAMICS WITHIN STRATA: change from age 0 to 9 per cluster.
  E. SUMMARY TABLE across strata.
  Z. DATA CHECK: joint-work and node events per year around 1970, to detect
     placeholder publication dates ("1970-01-01").

How to read it: if the share of log K stays small in every quartile (as in
the pooled decomposition), the conclusion of Direction B does not come from
mixing fields.

Place this script in the folder that holds the run_..._Wcorr folders (the
dirB folder). Paths are found automatically; set them below if several
candidates exist. Needs Neo4j only the first time (for cs_relevance).
Just press Run in PyCharm.
Output: dirB_within_field/dirB_within_field_report<suffix>.txt
"""

import os
import time
import argparse

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import logsumexp

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Corrected W used by the Wcorr sweep. Leave as is, or set to "" to search.
NODE_EVENTS_FINAL = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\W_correction\node_events_final"
RUN_DIR    = r""     # run_<suffix> folder; empty = search
EVENTS_DIR = r""     # the folder holding node_index.csv and dyad_events/; empty = search
OUT_DIR    = os.path.join(SCRIPT_DIR, "dirB_within_field")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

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
SHORT = {"logK": "K", "logTeam": "team", "senior": "senior", "junior": "junior"}
QUARTILES = ["Q1 low CS", "Q2", "Q3", "Q4 high CS"]
STRICT = "both partners high CS"
MIN_GROUP = 30

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_events",
             "node_events_corrected", "node_summary_corrected"}

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, default="_min5_age15_Wcorr")
    return p.parse_args()


# ----------------------------------------------------------------------
# Locating inputs
# ----------------------------------------------------------------------
def walk_dirs(name, accept=lambda p: True):
    hits = []
    for dirpath, dirnames, _ in os.walk(PROJECT_ROOT):
        if os.path.basename(dirpath) == name and accept(dirpath):
            hits.append(dirpath)
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames
                       if d == name or (d not in SKIP_DIRS and not d.startswith("run_")
                                        and not d.startswith("node_events"))]
    return hits


def find_dir(name, configured="", accept=lambda p: True, prefer_near=None):
    if configured:
        if os.path.isdir(configured):
            return configured
        print(f"  {configured} not found -- searching for {name} instead")
    local = os.path.join(SCRIPT_DIR, name)
    if os.path.isdir(local) and accept(local):
        return local
    print(f"Searching {PROJECT_ROOT} for {name} ...")
    hits = walk_dirs(name, accept)
    if prefer_near and len(hits) > 1:
        near = [h for h in hits if os.path.dirname(h) == prefer_near]
        if len(near) == 1:
            hits = near
    if len(hits) == 1:
        print(f"  found: {hits[0]}")
        return hits[0]
    if not hits:
        raise FileNotFoundError(f"No folder named {name} under {PROJECT_ROOT}; set it at the top.")
    raise FileNotFoundError(f"Several folders named {name} -- set the right one at the top:\n  "
                            + "\n  ".join(hits))


# ----------------------------------------------------------------------
# Identical to Dyad_lifecycle_dirB_decomposition.py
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
# Multinomial logit (McFadden pseudo-R^2), same model as dirB's MNLogit
# ----------------------------------------------------------------------
def mnlogit_pseudo_r2(y, X):
    classes, yc = np.unique(np.asarray(y), return_inverse=True)
    k = len(classes)
    if k < 2:
        return np.nan
    X = np.asarray(X, float)
    X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    Xc = np.hstack([np.ones((len(X), 1)), X])
    n, p = Xc.shape
    Y = np.zeros((n, k))
    Y[np.arange(n), yc] = 1.0

    def nll(theta):
        B = np.hstack([np.zeros((p, 1)), theta.reshape(p, k - 1)])
        eta = Xc @ B
        lse = logsumexp(eta, axis=1)
        P = np.exp(eta - lse[:, None])
        f = -(np.sum(Y * eta) - lse.sum())
        g = -(Xc.T @ (Y - P))[:, 1:]
        return f, g.ravel()

    res = optimize.minimize(nll, np.zeros(p * (k - 1)), jac=True, method="L-BFGS-B",
                            options={"maxiter": 2000, "gtol": 1e-9, "ftol": 1e-14})
    counts = Y.sum(axis=0)
    ll_null = np.sum(counts * np.log(counts / n))
    return 1.0 - (-res.fun) / ll_null


PRED_SPECS = {"K only (relational)": ["logK"],
              "structural (team + outputs)": ["logTeam", "senior", "junior"],
              "all four terms": TERMS}


# ----------------------------------------------------------------------
# CS relevance from Neo4j (cached)
# ----------------------------------------------------------------------
def check_neo4j():
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        driver.close()
    except Exception as e:
        raise SystemExit(f"\nNeo4j is NOT reachable at {NEO4J_URI} ({type(e).__name__}).\n"
                         f"It is needed once, to fetch cs_relevance. Start it and re-run.")


def fetch_cs(element_ids):
    from neo4j import GraphDatabase
    element_ids = list(element_ids)
    print(f"Fetching cs_relevance for {len(element_ids):,} researchers ...")
    BATCH, MAX_RETRIES = 20_000, 6
    out = {}
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    for i in range(0, len(element_ids), BATCH):
        batch_ids = element_ids[i:i + BATCH]
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                with driver.session(database=NEO4J_DATABASE) as session:
                    res = session.run("MATCH (n) WHERE elementId(n) IN $ids "
                                      "RETURN elementId(n) AS eid, n.cs_relevance AS cs", ids=batch_ids)
                    batch = {r["eid"]: (float(r["cs"]) if isinstance(r["cs"], (int, float)) else np.nan)
                             for r in res}
                out.update(batch)
                break
            except Exception as e:
                wait = min(30 * attempt, 180)
                print(f"  WARNING: batch at {i:,} failed ({type(e).__name__}); retrying in {wait}s")
                if attempt == MAX_RETRIES:
                    driver.close()
                    raise RuntimeError("Neo4j did not respond. Restart it and re-run.")
                try:
                    driver.close()
                except Exception:
                    pass
                time.sleep(wait)
                driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        print(f"  fetched {min(i + BATCH, len(element_ids)):,} / {len(element_ids):,}")
    driver.close()
    return out


def load_cs(nodes, node_index_path, cache_path):
    nodes = pd.Series(pd.unique(nodes), name="node_idx").astype("int64")
    cache = pd.DataFrame(columns=["node_idx", "cs"])
    if os.path.exists(cache_path):
        cache = pd.read_csv(cache_path)
    missing = nodes[~nodes.isin(cache["node_idx"])]
    if len(missing):
        check_neo4j()
        idx = pd.read_csv(node_index_path)
        idx = idx[idx["node_idx"].isin(missing)]
        got = fetch_cs(idx["element_id"])
        new = pd.DataFrame({"node_idx": idx["node_idx"].astype("int64"),
                            "cs": idx["element_id"].map(got).astype(float)})
        cache = pd.concat([cache, new], ignore_index=True).drop_duplicates("node_idx")
        cache.to_csv(cache_path, index=False)
        print(f"Saved cs_relevance cache: {cache_path}")
    else:
        print(f"cs_relevance from cache: {cache_path}")
    return cache.set_index("node_idx")["cs"]


# ----------------------------------------------------------------------
# Report pieces
# ----------------------------------------------------------------------
def shares_table(comp):
    rows = {}
    for a in AGES:
        s = comp[comp["age"] == a]
        if len(s) > 2:
            rows[a] = {**{TERM_LABELS[t]: v * 100 for t, v in variance_shares(s).items()}, "n": len(s)}
    t = pd.DataFrame(rows).T
    t.index.name = "age"
    return t


def gap_parts(sub):
    out = {}
    means = sub.groupby("group")[TERMS + ["logr"]].mean()
    sizes = sub["group"].value_counts()
    for g in ["MR", "HD"]:
        if min(sizes.get(g, 0), sizes.get("LS", 0)) < MIN_GROUP:
            out[g] = None
            continue
        diff = means.loc[g] - means.loc["LS"]
        out[g] = (diff["logr"], {t: diff[t] / diff["logr"] * 100 for t in TERMS})
    return out


def fmt_gap(res):
    if res is None:
        return "too few dyads"
    total, parts = res
    return f"{total:+.3f} (" + ", ".join(f"{SHORT[t]} {parts[t]:.0f}%" for t in TERMS) + ")"


def pseudo_r2s(sub0):
    sizes = sub0["group"].value_counts()
    sub0 = sub0[sub0["group"].isin([g for g in GROUPS if sizes.get(g, 0) >= MIN_GROUP])]
    return {name: mnlogit_pseudo_r2(sub0["cluster"], sub0[cols]) for name, cols in PRED_SPECS.items()}


# ----------------------------------------------------------------------
def main():
    args = parse_args()
    suffix = args.run_suffix
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, f"dirB_within_field_report{suffix}.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    run_dir = find_dir(f"run{suffix}", RUN_DIR)
    events_dir = find_dir("dyad_events", EVENTS_DIR,
                          accept=lambda p: os.path.exists(os.path.join(p, "node_index.csv")),
                          prefer_near=os.path.dirname(run_dir))
    ne_dir = find_dir("node_events_final", NODE_EVENTS_FINAL)
    cs_cache = os.path.join(OUT_DIR, "cs_relevance_nodes.csv")

    assign = pd.read_csv(os.path.join(run_dir, f"dyad_cluster_assignments{suffix}.csv"),
                         usecols=["a_idx", "b_idx", "cluster", "first_year", "length"])
    for c in ["a_idx", "b_idx", "first_year", "length"]:
        assign[c] = assign[c].astype("int64")
    nodes = pd.unique(pd.concat([assign["a_idx"], assign["b_idx"]]))

    # CS relevance first (the only step that may need Neo4j)
    cs = load_cs(nodes, os.path.join(events_dir, "node_index.csv"), cs_cache)

    print("Loading dyad_events ...")
    ev = pd.read_parquet(os.path.join(events_dir, "dyad_events"),
                         columns=["a_idx", "b_idx", "year", "contrib"])
    ev["a_idx"] = ev["a_idx"].astype("int64")
    ev["b_idx"] = ev["b_idx"].astype("int64")
    ev["year"] = ev["year"].astype("int64")
    ev = ev.merge(assign[PAIR], on=PAIR, how="inner")

    print("Loading node_events_final (corrected W) ...")
    ne = pd.read_parquet(ne_dir, columns=["node_idx", "year", "contrib"])
    ne["node_idx"] = ne["node_idx"].astype("int64")
    ne["year"] = ne["year"].astype("int64")
    ne = ne[ne["node_idx"].isin(nodes)]

    # ---- Z. data check (computed now, reported at the end) ----
    yrs = list(range(1965, 1976))
    zcheck = pd.DataFrame({"joint-work events": ev["year"].value_counts().reindex(yrs, fill_value=0),
                           "node events": ne["year"].value_counts().reindex(yrs, fill_value=0),
                           "dyads with first joint year": assign["first_year"].value_counts()
                                                                .reindex(yrs, fill_value=0)})
    zcheck.index.name = "year"

    nc = node_cumulative(ne)
    del ne
    print("Computing components ...")
    comp = add_terms(components_at_ages(ev, nc, assign, AGES))
    del ev, nc

    order = comp[comp["age"] == 0].groupby("cluster")["logr"].mean().sort_values().index.tolist()
    name_map = dict(zip(order, GROUPS))
    comp["group"] = comp["cluster"].map(name_map)

    # ---- field of each dyad ----
    dy = assign[PAIR].copy()
    dy["cs_a"] = dy["a_idx"].map(cs)
    dy["cs_b"] = dy["b_idx"].map(cs)
    dy["cs_mean"] = dy[["cs_a", "cs_b"]].mean(axis=1, skipna=False)
    base = comp[comp["age"] == 0][PAIR].merge(dy, on=PAIR, how="left")
    ok = base["cs_mean"].notna()
    cuts = base.loc[ok, "cs_mean"].quantile([0.25, 0.5, 0.75]).to_numpy()
    base["stratum"] = pd.cut(base["cs_mean"], [-np.inf, *cuts, np.inf], labels=QUARTILES).astype(object)
    base["strict_high"] = (base["cs_a"] >= cuts[2]) & (base["cs_b"] >= cuts[2])
    comp = comp.merge(base[PAIR + ["cs_mean", "stratum", "strict_high"]], on=PAIR, how="left")

    # ================= 0. setup =================
    log(f"DIRECTION B WITHIN FIELD -- run {suffix}")
    log("log r = log K + log(w/K) - 0.5 log W_s - 0.5 log W_j   (exact identity, as in dirB)")
    log(f"Run folder: {run_dir}\nEvents: {events_dir}\nW source (corrected): {ne_dir}")
    log("Cluster naming by mean log r at age 0: " +
        ", ".join(f"cluster {k} = {v}" for k, v in name_map.items()))
    log(f"\nDyads at age 0: {len(base):,}; with cs_relevance for both partners: {ok.sum():,} "
        f"({ok.mean() * 100:.1f}%)")
    log(f"Field of a dyad = mean cs_relevance of the two partners. Quartile cut-offs: "
        f"{cuts[0]:.1f} / {cuts[1]:.1f} / {cuts[2]:.1f}")
    log(f"'{STRICT}': both partners >= {cuts[2]:.1f} -- {int(base['strict_high'].sum()):,} dyads")
    b0 = comp[comp["age"] == 0]
    ct = pd.crosstab(b0["stratum"], b0["group"]).reindex(index=QUARTILES, columns=GROUPS)
    log("\nDyads per quartile and cluster (age 0):")
    log(ct.to_string())
    log("\nShare of each cluster falling in each quartile (%, columns sum to 100):")
    log((ct / ct.sum() * 100).round(1).to_string())
    log("\nMean cs_relevance of the dyad, by cluster: " +
        ", ".join(f"{g}={b0.loc[b0['group'] == g, 'cs_mean'].mean():.1f}" for g in GROUPS))

    # ================= A. pooled (built-in check) =================
    log("\n" + "=" * 100)
    log("A. POOLED, all dyads -- must match sections 1 and 4 of dirB_report" + suffix + ".txt")
    log("=" * 100)
    log("Share of the variance of log r (%):")
    log(shares_table(comp).round(1).to_string())
    log("Predicting the cluster at age 0 (McFadden pseudo-R^2):")
    for name, v in pseudo_r2s(comp[comp["age"] == 0]).items():
        log(f"  {name:32s} {v:.3f}")

    # ================= B. per stratum =================
    strata = [(q, comp[comp["stratum"] == q]) for q in QUARTILES]
    strata.append((STRICT, comp[comp["strict_high"] == True]))  # noqa: E712
    summary = {}
    log("\n" + "=" * 100)
    log("B. WITHIN EACH FIELD STRATUM")
    log("=" * 100)
    for label, sub in strata:
        s0 = sub[sub["age"] == 0]
        log("\n" + "-" * 100)
        log(f"{label}   (dyads at age 0: " +
            ", ".join(f"{g}={int((s0['group'] == g).sum()):,}" for g in GROUPS) + ")")
        log("-" * 100)
        st = shares_table(sub)
        log("Share of the variance of log r (%):")
        log(st.round(1).to_string())
        gaps = {}
        for a in [0, 9]:
            gaps[a] = gap_parts(sub[sub["age"] == a])
            log(f"Gap to LS at age {a}, log units (share of each term): "
                f"MR {fmt_gap(gaps[a]['MR'])};  HD {fmt_gap(gaps[a]['HD'])}")
        pr = pseudo_r2s(s0)
        log("Predicting the cluster at age 0 (pseudo-R^2): " +
            ", ".join(f"{k}: {v:.3f}" for k, v in pr.items()))
        row = {f"K var% age {a}": st.loc[a, TERM_LABELS["logK"]] if a in st.index else np.nan for a in AGES}
        for a in [0, 9]:
            h = gaps[a]["HD"]
            row[f"K% of HD-LS gap, age {a}"] = h[1]["logK"] if h else np.nan
        row["pseudo-R2 K only"] = pr["K only (relational)"]
        row["pseudo-R2 structural"] = pr["structural (team + outputs)"]
        summary[label] = row

    # ================= C. pooled within field =================
    log("\n" + "=" * 100)
    log("C. POOLED WITHIN FIELD -- every term demeaned by quartile at each age (field fixed effects)")
    log("=" * 100)
    cq = comp[comp["stratum"].notna()].copy()
    rows = {}
    for a in AGES:
        s = cq[cq["age"] == a].copy()
        total_var = s["logr"].var(ddof=1)
        for c in TERMS + ["logr"]:
            s[c] = s[c] - s.groupby("stratum")[c].transform("mean")
        rows[a] = {**{TERM_LABELS[t]: v * 100 for t, v in variance_shares(s).items()},
                   "between-field % of Var(log r)": (1 - s["logr"].var(ddof=1) / total_var) * 100,
                   "n": len(s)}
    t = pd.DataFrame(rows).T
    t.index.name = "age"
    log("Share of the WITHIN-field variance of log r (%), and the between-field share of the total:")
    log(t.round(1).to_string())

    # ================= D. dynamics within strata =================
    log("\n" + "=" * 100)
    log("D. DYNAMICS WITHIN STRATA -- mean change from age 0 to 9 (dyads observed at both ages)")
    log("=" * 100)
    b = comp[comp["age"] == 0].set_index(PAIR)[TERMS + ["logr", "group", "stratum"]]
    l9 = comp[comp["age"] == 9].set_index(PAIR)[TERMS + ["logr"]]
    both = l9.join(b, lsuffix="_9", rsuffix="_0", how="inner")
    both["d_K"] = both["logK_9"] - both["logK_0"]
    both["d_structural"] = sum(both[f"{t}_9"] - both[f"{t}_0"] for t in ["logTeam", "senior", "junior"])
    both["d_logr"] = both["logr_9"] - both["logr_0"]
    dyn = (both[both["stratum"].notna()]
           .groupby(["stratum", "group"])[["d_K", "d_structural", "d_logr"]]
           .agg(["mean"]).droplevel(1, axis=1))
    dyn["n"] = both[both["stratum"].notna()].groupby(["stratum", "group"]).size()
    dyn = dyn.reindex(pd.MultiIndex.from_product([QUARTILES, GROUPS]))
    log("d_K = change in log K (relational); d_structural = change in team + both outputs; "
        "d_logr = total")
    log(dyn.round(3).to_string())

    # ================= E. summary =================
    log("\n" + "=" * 100)
    log("E. SUMMARY ACROSS STRATA (compare with the pooled values in section A)")
    log("=" * 100)
    log(pd.DataFrame(summary).T.round(3).to_string())

    # ================= Z. data check =================
    log("\n" + "=" * 100)
    log("Z. DATA CHECK -- events per year around 1970 (a spike at 1970 suggests placeholder dates)")
    log("=" * 100)
    log(zcheck.to_string())

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()