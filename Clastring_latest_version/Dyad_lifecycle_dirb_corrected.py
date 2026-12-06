#!/usr/bin/env python3
"""
Direction B with a CORRECTED W (option A).

Problem found by the W diagnostic: n.works is incomplete (median 67-85% of
total_publications, worse for prolific researchers), while the in-graph W is
far too small for BFS depth-2 researchers. Each node, however, stores the
OpenAlex total `collaborative_publications`, which is exactly the paper's
definition of W as of 2025 -- only without a breakdown by year.

Option A: keep the year profile from n.works and rescale it to that total:
    W_corr(<= t) = W_full(<= t) * f,   f = collaborative_publications / (co-authored works in n.works)
(f is floored at 1 -- works we can see do exist -- and capped at 20.)
This is valid only if the missing works are spread evenly over time.

The script therefore:
  1. CHECKS THE ASSUMPTION. For every sampled dyad it fetches the joint works
     stored on the dyad's own edge (these have ids) and tests whether each is
     present in each partner's n.works. If the share found does not depend on
     publication year or on career stage, the missing works are not
     time-dependent and the rescaling is appropriate.
  2. Reports the correction factor f by BFS depth.
  3. Re-runs the exact decomposition
        log r = log K + log(w/K) - 0.5 log W_s - 0.5 log W_j
     on the same dyads with three versions of W -- in-graph (paper), full
     n.works (uncorrected), and corrected -- at ages 0 and 9: variance
     shares, decomposition of the HD-LS and MR-LS gaps, and cluster
     prediction (McFadden pseudo-R^2).

Same dyad sample as the coverage check (same seed). Requires Neo4j.
Just press Run in PyCharm.
Output: dirB_corrected/dirB_corrected_report<suffix>.txt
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
OUT_DIR         = os.path.join(SCRIPT_DIR, "dirB_corrected")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")
COAUTHOR_REL      = "COLLABORATED_WITH"
SHARED_WORKS_PROP = "shared_works_json"

AGES         = [0, 9]
PAIR         = ["a_idx", "b_idx"]
GROUPS       = ["LS", "MR", "HD"]
TERMS        = ["logK", "logTeam", "senior", "junior"]
F_CAP        = 20.0
RANDOM_STATE = 42

pd.set_option("display.width", 200)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, default="_min5_age15")
    p.add_argument("--max-per-cluster", type=int, default=7_000)
    return p.parse_args()


# ----------------------------------------------------------------------
# Parsing helpers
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


def norm_id(x):
    if not x:
        return None
    return str(x).rstrip("/").rsplit("/", 1)[-1].upper()


def is_solo(w):
    s = w.get("is_solo")
    if isinstance(s, str):
        return s.strip().lower() == "true"
    return bool(s)


# ----------------------------------------------------------------------
# Graph-based components (same as the Direction B scripts)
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
# Neo4j
# ----------------------------------------------------------------------
class Neo:
    def __init__(self):
        from neo4j import GraphDatabase
        self.GD = GraphDatabase
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def run(self, query, **params):
        for attempt in range(1, 5):
            try:
                with self.driver.session(database=NEO4J_DATABASE) as s:
                    return list(s.run(query, **params))
            except Exception as e:
                print(f"  WARNING: query failed (attempt {attempt}/4): {type(e).__name__}: {e}")
                if attempt == 4:
                    raise
                try:
                    self.driver.close()
                except Exception:
                    pass
                time.sleep(5 * attempt)
                self.driver = self.GD.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def close(self):
        self.driver.close()


def fetch_researchers(neo, eids):
    """Per researcher: sorted years of co-authored works in n.works, set of all
    work ids, first publication year, OpenAlex collaborative total, depth."""
    info = {}
    eids = list(eids)
    q = ("MATCH (n) WHERE elementId(n) IN $ids RETURN elementId(n) AS id, n.works AS works, "
         "n.collaborative_publications AS collab, n.total_publications AS total, n.depth AS depth")
    for i in range(0, len(eids), 2_000):
        for r in neo.run(q, ids=eids[i:i + 2_000]):
            co_years, ids, all_years = [], set(), []
            for w in parse_works(r["works"]):
                if not isinstance(w, dict):
                    continue
                y = extract_year(w.get("publication_date"))
                wid = norm_id(w.get("id"))
                if wid:
                    ids.add(wid)
                if y is None:
                    continue
                all_years.append(y)
                if not is_solo(w):
                    co_years.append(y)
            info[r["id"]] = {
                "co_years": np.sort(np.asarray(co_years, dtype=np.int64)),
                "ids": ids,
                "first_year": min(all_years) if all_years else None,
                "collab": r["collab"] if isinstance(r["collab"], (int, float)) else np.nan,
                "total": r["total"] if isinstance(r["total"], (int, float)) else np.nan,
                "depth": r["depth"],
            }
        print(f"  researchers fetched: {min(i + 2_000, len(eids)):,} / {len(eids):,}")
    return info


def fetch_edge_works(neo, pairs):
    """Joint works (id, year) stored on each dyad's own edge."""
    out = {}
    q = (f"UNWIND $pairs AS p MATCH (a)-[e:{COAUTHOR_REL}]-(b) "
         f"WHERE elementId(a) = p[0] AND elementId(b) = p[1] "
         f"RETURN p[0] AS a, p[1] AS b, e.{SHARED_WORKS_PROP} AS sw")
    pairs = [list(p) for p in pairs]
    for i in range(0, len(pairs), 500):
        for r in neo.run(q, pairs=pairs[i:i + 500]):
            lst = out.setdefault((r["a"], r["b"]), [])
            for w in parse_works(r["sw"]):
                if isinstance(w, dict):
                    lst.append((norm_id(w.get("id")), extract_year(w.get("publication_date"))))
        print(f"  edges fetched: {min(i + 500, len(pairs)):,} / {len(pairs):,}")
    return out


# ----------------------------------------------------------------------
# W versions and decomposition
# ----------------------------------------------------------------------
def w_count(info, eids, years):
    empty = np.array([], dtype=np.int64)
    return np.array([np.searchsorted(info[e]["co_years"], y, side="right") if e in info
                     else 0 for e, y in zip(eids, years)], dtype=float)


def correction_factor(rec):
    n_co = len(rec["co_years"])
    if n_co == 0 or not np.isfinite(rec["collab"]):
        return np.nan
    return float(np.clip(rec["collab"] / n_co, 1.0, F_CAP))


def build_terms(comp, wa_col, wb_col):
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
            out[g] = {**{t: diff[t] / diff["logr"] * 100 for t in TERMS}, "gap": diff["logr"]}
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
    report_path = os.path.join(OUT_DIR, f"dirB_corrected_report{suffix}.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    # ---- same sample as the coverage check ----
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
    assign["a_eid"] = assign["a_idx"].map(id_map)
    assign["b_eid"] = assign["b_idx"].map(id_map)

    neo = Neo()
    eids = pd.unique(pd.concat([assign["a_eid"], assign["b_eid"]]).dropna())
    print(f"Fetching {len(eids):,} researchers ...")
    info = fetch_researchers(neo, eids)
    print(f"Fetching edges of {len(assign):,} dyads ...")
    edge_works = fetch_edge_works(neo, zip(assign["a_eid"], assign["b_eid"]))
    neo.close()

    log(f"DIRECTION B WITH CORRECTED W (option A), run {suffix}")
    log(f"Sampled dyads: {len(assign):,}; edges found: {len(edge_works):,}")

    # ---- 1. is missingness time-dependent? ----
    log("\n=== 1. Are the missing works time-dependent? ===")
    log("For each joint work on a dyad's edge: is it present in each partner's n.works?")
    rows = []
    for (a, b), lst in edge_works.items():
        for wid, y in lst:
            if wid is None or y is None:
                continue
            for e in (a, b):
                rec = info.get(e)
                if rec is None:
                    continue
                fy = rec["first_year"]
                rows.append({"year": y, "found": wid in rec["ids"], "depth": rec["depth"],
                             "career": (y - fy) if fy is not None else np.nan})
    fw = pd.DataFrame(rows)
    fw["year_bin"] = pd.cut(fw["year"], [0, 1989, 1999, 2004, 2009, 2014, 2019, 2100],
                            labels=["<1990", "1990-99", "2000-04", "2005-09", "2010-14",
                                    "2015-19", "2020+"])
    fw["career_bin"] = pd.cut(fw["career"], [-100, 4, 9, 19, 29, 200],
                              labels=["0-4", "5-9", "10-19", "20-29", "30+"])
    log(f"Joint work x partner checks: {len(fw):,}; overall found: {fw['found'].mean() * 100:.1f}%")
    log("\nShare found, by publication year (rows) and BFS depth of the partner (columns):")
    log((fw.pivot_table(index="year_bin", columns="depth", values="found", aggfunc="mean",
                        observed=False) * 100).round(1).to_string())
    log("\nShare found, by years since the partner's first publication:")
    log((fw.groupby("career_bin", observed=False)["found"].agg(["mean", "size"])
           .assign(mean=lambda t: (t["mean"] * 100).round(1))).to_string())

    # ---- 2. correction factor ----
    f = {e: correction_factor(r) for e, r in info.items()}
    fdf = pd.DataFrame({"f": pd.Series(f), "depth": pd.Series({e: r["depth"] for e, r in info.items()})})
    log("\n=== 2. Correction factor f = collaborative_publications / co-authored works in n.works ===")
    log(fdf.groupby("depth")["f"].describe(percentiles=[.1, .5, .9]).round(2).to_string())
    log(f"Share of researchers at the cap ({F_CAP:.0f}): {(fdf['f'] >= F_CAP).mean() * 100:.2f}%;"
        f" missing f: {fdf['f'].isna().mean() * 100:.2f}%")

    # ---- 3. three W versions ----
    comp["Wa_full"] = w_count(info, comp["a_eid"], comp["year"])
    comp["Wb_full"] = w_count(info, comp["b_eid"], comp["year"])
    comp["Wa_corr"] = comp["Wa_full"] * comp["a_eid"].map(f)
    comp["Wb_corr"] = comp["Wb_full"] * comp["b_eid"].map(f)

    tmp = build_terms(comp, "Wa_graph", "Wb_graph")
    order = tmp[tmp["age"] == 0].groupby("cluster")["logr"].mean().sort_values().index.tolist()
    name_map = dict(zip(order, GROUPS))
    log("\nCluster naming: " + ", ".join(f"cluster {k} = {v}" for k, v in name_map.items()))

    versions = [("graph (paper)", "Wa_graph", "Wb_graph"),
                ("full n.works", "Wa_full", "Wb_full"),
                ("CORRECTED", "Wa_corr", "Wb_corr")]
    log("\n=== 3. Decomposition of log r with three versions of W ===")
    for a in AGES:
        log(f"\n-- age {a} --")
        vs_rows, gap_rows, pr_rows = {}, {}, {}
        for label, wa, wb in versions:
            d = build_terms(comp, wa, wb)
            d = d[d["age"] == a].copy()
            d["group"] = d["cluster"].map(name_map)
            vs = variance_shares(d)
            vs_rows[label] = {**{t: round(v, 1) for t, v in vs.items()},
                              "relational (K)": round(vs["logK"], 1),
                              "structural": round(100 - vs["logK"], 1), "n": len(d)}
            for g, v in gap_shares(d).items():
                gap_rows[(label, f"{g}-LS")] = {**{t: round(v[t]) for t in TERMS},
                                               "gap (log r)": round(v["gap"], 3)}
            if a == 0:
                if label == "CORRECTED":
                    log(f"Share of dyads with r_corrected > 1: {(np.exp(d['logr']) > 1).mean() * 100:.2f}%")
                try:
                    pr_rows[label] = {name: round(pseudo_r2(d, cols), 3) for name, cols in [
                        ("relational (K)", ["logK"]),
                        ("structural", ["logTeam", "senior", "junior"]),
                        ("all four", TERMS)]}
                except Exception as e:
                    pr_rows[label] = {"error": f"{type(e).__name__}: {e}"}
        log("Variance shares (%):")
        log(pd.DataFrame(vs_rows).T.to_string())
        log("\nDecomposition of the gap to LS (% of the gap):")
        log(pd.DataFrame(gap_rows).T.to_string())
        if pr_rows:
            log("\nCluster prediction at age 0 (pseudo-R^2):")
            log(pd.DataFrame(pr_rows).T.to_string())

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()