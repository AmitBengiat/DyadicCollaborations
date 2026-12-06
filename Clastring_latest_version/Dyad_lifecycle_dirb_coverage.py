#!/usr/bin/env python3
"""
Direction B -- coverage check for W.

In the paper, each researcher's collaborative output W_i is summed over the
co-authorship EDGES stored in the graph. A co-authored paper contributes
exactly 1 to W_i only if ALL its co-authors are in the graph; researchers
added in the second BFS round (the large majority) may have co-authors that
were never collected, so their W_i can be too small -- and their r too large.

This script checks how large that gap is and whether it changes the
Direction B conclusions:

  1. For a stratified sample of dyads from one run (default _min5_age15),
     fetch each researcher's full publication list from Neo4j and count
     their CO-AUTHORED works up to each year (W_full). Compare with the
     in-graph W (W_graph):  coverage = W_graph / W_full.
     Reported by BFS depth, and by cluster and role.
  2. Re-run the exact decomposition
        log r = log K + log(w/K) - 0.5 log W_s - 0.5 log W_j
     with W_graph (as in the paper) and with W_full, on the same dyads, at
     ages 0 and 9: variance shares, decomposition of the HD-LS and MR-LS
     gaps, and cluster prediction (McFadden pseudo-R^2).
     (w and K -- the joint works -- are complete in both versions, because
     every joint work sits on the dyad's own edge.)

A work counts as co-authored if is_solo is False (fallback: coauthors_count).
The report also shows how coauthors_count behaves for solo works, to
document which convention the data uses.

Requires Neo4j. Just press Run in PyCharm.
Output: dirB_coverage/dirB_coverage_report<suffix>.txt
"""

import os
import re
import json
import time
import argparse

import numpy as np
import pandas as pd

SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
EVENTS_DIR      = os.path.join(SCRIPT_DIR, "dyad_events")
DYAD_EVENTS_DIR = os.path.join(EVENTS_DIR, "dyad_events")
NODE_EVENTS_DIR = os.path.join(EVENTS_DIR, "node_events")
NODE_INDEX_PATH = os.path.join(EVENTS_DIR, "node_index.csv")
OUT_DIR         = os.path.join(SCRIPT_DIR, "dirB_coverage")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

AGES         = [0, 9]
PAIR         = ["a_idx", "b_idx"]
GROUPS       = ["LS", "MR", "HD"]
TERMS        = ["logK", "logTeam", "senior", "junior"]
RANDOM_STATE = 42

pd.set_option("display.width", 200)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, default="_min5_age15")
    p.add_argument("--max-per-cluster", type=int, default=7_000)
    return p.parse_args()


# ----------------------------------------------------------------------
# Graph-based components (same computation as the Direction B script)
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
    skel = pd.merge_asof(skel, dy[PAIR + ["year", "K", "w"]].sort_values("year"),
                         on="year", by=PAIR, direction="backward")
    skel = attach_cum(skel, node_cum, "a_idx", "Wa_graph")
    skel = attach_cum(skel, node_cum, "b_idx", "Wb_graph")
    return skel


# ----------------------------------------------------------------------
# Full co-authored output from n.works
# ----------------------------------------------------------------------
def parse_works(raw):
    if raw is None:
        return []
    if isinstance(raw, list):
        if len(raw) == 0:
            return []
        if isinstance(raw[0], dict):
            return raw
        works = []
        for item in raw:
            works.extend(_parse_one(str(item)))
        return works
    return _parse_one(str(raw))


def _parse_one(raw):
    candidate = raw.strip()
    if not candidate:
        return []
    if not candidate.startswith("["):
        candidate = "[" + candidate + "]"
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        return []


def extract_year(date_str):
    if not date_str:
        return None
    m = re.match(r"(\d{4})", str(date_str))
    return int(m.group(1)) if m else None


def is_coauthored(w, diag):
    solo = w.get("is_solo")
    cc = w.get("coauthors_count")
    if isinstance(solo, str):
        solo = solo.strip().lower() == "true"
    if isinstance(solo, bool):
        if solo and isinstance(cc, (int, float)):
            diag["cc_when_solo"][int(cc)] = diag["cc_when_solo"].get(int(cc), 0) + 1
        diag["by_is_solo"] += 1
        return not solo
    if isinstance(cc, (int, float)):
        diag["by_cc"] += 1
        return cc > 0
    diag["unknown"] += 1
    return None


def fetch_full(element_ids):
    from neo4j import GraphDatabase
    element_ids = list(element_ids)
    print(f"Fetching publication records for {len(element_ids):,} researchers ...")
    BATCH, MAX_RETRIES = 5_000, 4
    co_years, depth = {}, {}
    diag = {"by_is_solo": 0, "by_cc": 0, "unknown": 0, "cc_when_solo": {}}
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    for i in range(0, len(element_ids), BATCH):
        batch_ids = element_ids[i:i + BATCH]
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                b_years, b_depth = {}, {}
                with driver.session(database=NEO4J_DATABASE) as session:
                    result = session.run(
                        "MATCH (n) WHERE elementId(n) IN $ids "
                        "RETURN elementId(n) AS element_id, n.works AS works, n.depth AS depth",
                        ids=batch_ids)
                    for rec in result:
                        ys = []
                        for w in parse_works(rec["works"]):
                            if not isinstance(w, dict):
                                continue
                            y = extract_year(w.get("publication_date"))
                            if y is None:
                                continue
                            if is_coauthored(w, diag):
                                ys.append(y)
                        b_years[rec["element_id"]] = np.sort(np.asarray(ys, dtype=np.int64))
                        b_depth[rec["element_id"]] = rec["depth"]
                co_years.update(b_years)
                depth.update(b_depth)
                break
            except Exception as e:
                print(f"  WARNING: batch at {i:,} failed (attempt {attempt}/{MAX_RETRIES}): "
                      f"{type(e).__name__}: {e}")
                if attempt == MAX_RETRIES:
                    driver.close()
                    raise
                try:
                    driver.close()
                except Exception:
                    pass
                time.sleep(5 * attempt)
                driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        print(f"  fetched {min(i + BATCH, len(element_ids)):,} / {len(element_ids):,}")
    driver.close()
    return co_years, depth, diag


def w_full(co_years, eids, years):
    empty = np.array([], dtype=np.int64)
    return np.array([np.searchsorted(co_years.get(e, empty), y, side="right")
                     for e, y in zip(eids, years)], dtype=float)


# ----------------------------------------------------------------------
# Decomposition
# ----------------------------------------------------------------------
def build_terms(comp, wa_col, wb_col):
    """Orientation (senior = larger W at age 0) is decided within each version."""
    base = comp[comp["age"] == 0][PAIR + [wa_col, wb_col]].rename(
        columns={wa_col: "Wa0", wb_col: "Wb0"})
    d = comp.merge(base, on=PAIR, how="inner")
    a_sen = d["Wa0"] >= d["Wb0"]
    d["Ws"] = np.where(a_sen, d[wa_col], d[wb_col])
    d["Wj"] = np.where(a_sen, d[wb_col], d[wa_col])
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


def gap_shares(d):
    means = d.groupby("group")[TERMS + ["logr"]].mean()
    out = {}
    for g in ["MR", "HD"]:
        if g in means.index and "LS" in means.index:
            diff = means.loc[g] - means.loc["LS"]
            out[f"{g}-LS"] = {**{t: diff[t] / diff["logr"] * 100 for t in TERMS},
                              "gap (log r)": diff["logr"]}
    return out


def pseudo_r2(d, cols):
    import statsmodels.api as sm
    X = d[cols]
    X = sm.add_constant((X - X.mean()) / X.std())
    return sm.MNLogit(d["cluster"].astype(int), X).fit(disp=0, maxiter=200).prsquared


# ----------------------------------------------------------------------
def main():
    args = parse_args()
    suffix = args.run_suffix
    run_dir = os.path.join(SCRIPT_DIR, f"run{suffix}")
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, f"dirB_coverage_report{suffix}.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    assign = pd.read_csv(os.path.join(run_dir, f"dyad_cluster_assignments{suffix}.csv"),
                         usecols=["a_idx", "b_idx", "cluster", "first_year", "length"])
    for c in ["a_idx", "b_idx", "first_year", "length"]:
        assign[c] = assign[c].astype("int64")
    parts = [g.sample(n=min(len(g), args.max_per_cluster), random_state=RANDOM_STATE)
             for _, g in assign.groupby("cluster")]
    assign = pd.concat(parts, ignore_index=True)

    print("Loading dyad_events ...")
    ev = pd.read_parquet(DYAD_EVENTS_DIR, columns=["a_idx", "b_idx", "year", "contrib"])
    for c in ["a_idx", "b_idx", "year"]:
        ev[c] = ev[c].astype("int64")
    ev = ev.merge(assign[PAIR], on=PAIR, how="inner")

    print("Loading node_events ...")
    nodes = pd.unique(pd.concat([assign["a_idx"], assign["b_idx"]]))
    ne = pd.read_parquet(NODE_EVENTS_DIR, columns=["node_idx", "year", "contrib"])
    ne["node_idx"] = ne["node_idx"].astype("int64")
    ne["year"] = ne["year"].astype("int64")
    nc = node_cumulative(ne[ne["node_idx"].isin(nodes)])
    del ne

    comp = components_at_ages(ev, nc, assign, AGES)
    del ev, nc

    node_index = pd.read_csv(NODE_INDEX_PATH)
    id_map = dict(zip(node_index["node_idx"], node_index["element_id"]))
    comp["a_eid"] = comp["a_idx"].map(id_map)
    comp["b_eid"] = comp["b_idx"].map(id_map)

    eids = pd.unique(pd.concat([comp["a_eid"], comp["b_eid"]]).dropna())
    co_years, depth, diag = fetch_full(eids)
    comp["Wa_full"] = w_full(co_years, comp["a_eid"], comp["year"])
    comp["Wb_full"] = w_full(co_years, comp["b_eid"], comp["year"])
    comp["a_depth"] = comp["a_eid"].map(depth)
    comp["b_depth"] = comp["b_eid"].map(depth)

    log(f"DIRECTION B -- coverage check for W, run {suffix}")
    log(f"Sampled dyads: {assign.shape[0]:,} (at most {args.max_per_cluster:,} per cluster)")
    log(f"\nHow co-authorship was determined: is_solo for {diag['by_is_solo']:,} works, "
        f"coauthors_count for {diag['by_cc']:,}, undetermined for {diag['unknown']:,}.")
    if diag["cc_when_solo"]:
        top = sorted(diag["cc_when_solo"].items(), key=lambda kv: -kv[1])[:5]
        log("coauthors_count values among solo works (value: count): " +
            ", ".join(f"{k}: {v:,}" for k, v in top))

    # cluster naming (by mean graph-based log r at age 0)
    tmp = build_terms(comp, "Wa_graph", "Wb_graph")
    order = tmp[tmp["age"] == 0].groupby("cluster")["logr"].mean().sort_values().index.tolist()
    name_map = dict(zip(order, GROUPS))
    comp["group"] = comp["cluster"].map(name_map)
    log("Cluster naming: " + ", ".join(f"cluster {k} = {v}" for k, v in name_map.items()))

    # ---- 1. coverage ----
    log("\n=== 1. Coverage = W_graph / W_full at the dyad's first year (age 0) ===")
    a0 = comp[comp["age"] == 0]
    long = pd.concat([
        pd.DataFrame({"depth": a0["a_depth"], "Wg": a0["Wa_graph"], "Wf": a0["Wa_full"],
                      "group": a0["group"], "sen": a0["Wa_graph"] >= a0["Wb_graph"]}),
        pd.DataFrame({"depth": a0["b_depth"], "Wg": a0["Wb_graph"], "Wf": a0["Wb_full"],
                      "group": a0["group"], "sen": a0["Wb_graph"] > a0["Wa_graph"]}),
    ], ignore_index=True)
    long = long[long["Wf"] > 0]
    long["coverage"] = long["Wg"] / long["Wf"]
    long["role"] = np.where(long["sen"], "senior", "junior")
    q = lambda s: pd.Series({"n": len(s), "median": s.median(), "mean": s.mean(),
                             "p10": s.quantile(.1), "p90": s.quantile(.9),
                             "share<0.5": (s < 0.5).mean()})
    log("\nBy BFS depth:")
    log(long.groupby("depth")["coverage"].apply(q).unstack().round(3).to_string())
    log("\nBy cluster and role (role by graph W at age 0):")
    log(long.groupby(["group", "role"])["coverage"].apply(q).unstack()
            .reindex(GROUPS, level=0).round(3).to_string())
    n_bad = ((a0["Wa_full"] == 0) | (a0["Wb_full"] == 0)).sum()
    log(f"\nDyads where a partner has W_full = 0 at age 0 (record gap; excluded below): {n_bad:,}")

    # ---- 2. decomposition, graph vs full ----
    for label, wa, wb in [("W_graph (as in the paper)", "Wa_graph", "Wb_graph"),
                          ("W_full (all co-authored works)", "Wa_full", "Wb_full")]:
        d = build_terms(comp, wa, wb)
        d["group"] = d["cluster"].map(name_map)
        log("\n" + "=" * 78)
        log(f"=== 2. Decomposition with {label} ===")
        log("=" * 78)
        for a in AGES:
            s = d[d["age"] == a]
            vs = variance_shares(s)
            log(f"\n-- age {a} (n={len(s):,}) --")
            log("Variance shares (%): " + ", ".join(f"{t}: {v:.1f}" for t, v in vs.items()))
            for k, v in gap_shares(s).items():
                log(f"Gap {k}: total {v['gap (log r)']:+.3f} log units; shares (%): " +
                    ", ".join(f"{t}: {v[t]:.0f}" for t in TERMS))
            if a == 0:
                if wa == "Wa_full":
                    log(f"Share of dyads with r_full > 1 (W_full < joint weight): "
                        f"{(np.exp(s['logr']) > 1).mean() * 100:.2f}%")
                try:
                    log("Cluster prediction, pseudo-R2: " + ", ".join(
                        f"{name}={pseudo_r2(s, cols):.3f}" for name, cols in [
                            ("relational (K)", ["logK"]),
                            ("structural (team+outputs)", ["logTeam", "senior", "junior"]),
                            ("all four", TERMS)]))
                except Exception as e:
                    log(f"(pseudo-R2 failed: {type(e).__name__}: {e})")

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()