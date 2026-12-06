#!/usr/bin/env python3
"""
Diagnostic -- why is the in-graph W LARGER than the researcher's full number
of co-authored works for BFS depth 0-1 researchers (coverage > 1)?

By the paper's definition, every co-authored work contributes exactly 1 to
W_i when all its co-authors are in the graph (sum over its n-1 co-author
edges of 1/(n-1)). Coverage above 1 therefore means one of:

  A. n.works is INCOMPLETE (missing works), so the full count is too small.
     Checked by comparing len(n.works) with any count-like numeric property
     stored on the node (e.g. a works/publication count from OpenAlex),
     and by the share of shared works that cannot be found in n.works.
  B. The same work appears MORE THAN ONCE in one edge's shared_works_json.
  C. A work sits on MORE co-author edges than it has co-authors
     (edges > authors_count - 1): duplicate author profiles, or an
     authors_count that is smaller than the true number of authors.
  D. n.works itself has duplicate entries (this would lower coverage, not
     raise it, but matters for W_full).

For a sample of researchers at each BFS depth, the script rebuilds W_graph
from the researcher's own edges and attributes any excess to B / C / A.
It also reports year mismatches between the same work on the edge and in
n.works (these explain dyads whose partner has W_full = 0 at age 0).

Requires Neo4j. Just press Run in PyCharm.
Output: w_diagnostic/w_diagnostic_report.txt
"""

import os
import re
import json
import time

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_SUFFIX = "_min5_age15"
ASSIGN     = os.path.join(SCRIPT_DIR, f"run{RUN_SUFFIX}", f"dyad_cluster_assignments{RUN_SUFFIX}.csv")
NODE_INDEX = os.path.join(SCRIPT_DIR, "dyad_events", "node_index.csv")
OUT_DIR    = os.path.join(SCRIPT_DIR, "w_diagnostic")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")
COAUTHOR_REL      = "COLLABORATED_WITH"
SHARED_WORKS_PROP = "shared_works_json"

PER_DEPTH    = 250      # researchers sampled per BFS depth (all seeds are used for depth 0)
POOL_SIZE    = 6_000    # researchers drawn from the clustered dyads to find depths
EDGE_BATCH   = 25       # researchers per edge query
RANDOM_STATE = 42

pd.set_option("display.width", 200)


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


def norm_title(t):
    if not t:
        return None
    s = re.sub(r"\W+", " ", str(t).lower()).strip()
    return s or None


def is_solo(w):
    s = w.get("is_solo")
    if isinstance(s, str):
        return s.strip().lower() == "true"
    return bool(s)


def keys_of(w):
    """Identifiers used to match a work across edges and n.works."""
    return norm_id(w.get("id")), norm_title(w.get("title"))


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


# ----------------------------------------------------------------------
def analyse_researcher(works, edges, shared_key_counter):
    """works: list of dicts (n.works); edges: list of (partner_id, raw shared works)."""
    works = [w for w in works if isinstance(w, dict)]
    n_works = len(works)
    n_co = sum(1 for w in works if not is_solo(w))

    ids = [norm_id(w.get("id")) for w in works if w.get("id")]
    dup_ids = len(ids) - len(set(ids))
    id_year = {norm_id(w.get("id")): extract_year(w.get("publication_date")) for w in works if w.get("id")}
    title_year = {}
    for w in works:
        t = norm_title(w.get("title"))
        if t:
            title_year.setdefault(t, extract_year(w.get("publication_date")))

    Wg = 0.0
    dup_within = 0.0
    per_work = {}
    for partner, raw in edges:
        seen = set()
        for w in parse_works(raw):
            if not isinstance(w, dict):
                continue
            for k in w.keys():
                shared_key_counter[k] = shared_key_counter.get(k, 0) + 1
            ac = w.get("authors_count")
            if not isinstance(ac, (int, float)) or ac <= 1:
                continue
            c = 1.0 / (ac - 1)
            Wg += c
            wid, wt = keys_of(w)
            key = ("id", wid) if wid else (("t", wt) if wt else None)
            if key is None:
                continue
            if key in seen:
                dup_within += c
                continue
            seen.add(key)
            d = per_work.setdefault(key, {"partners": set(), "ac": ac, "c": 0.0,
                                          "year": extract_year(w.get("publication_date"))})
            d["partners"].add(partner)
            d["c"] += c
            d["ac"] = max(d["ac"], ac)

    over_edges = 0.0
    unmatched_c, unmatched_n, matched_n, year_mismatch = 0.0, 0, 0, 0
    for (kind, val), d in per_work.items():
        excess = len(d["partners"]) - (d["ac"] - 1)
        if excess > 0:
            over_edges += excess / (d["ac"] - 1)
        ny = id_year.get(val) if kind == "id" else title_year.get(val)
        found = (val in id_year) if kind == "id" else (val in title_year)
        if not found:
            unmatched_n += 1
            unmatched_c += d["c"]
        else:
            matched_n += 1
            if ny is not None and d["year"] is not None and ny != d["year"]:
                year_mismatch += 1

    return {
        "n_works": n_works, "n_co": n_co, "dup_ids": dup_ids, "Wg": Wg,
        "coverage": Wg / n_co if n_co else np.nan,
        "dup_within": dup_within, "over_edges": over_edges,
        "unmatched_c": unmatched_c, "unmatched_n": unmatched_n,
        "shared_works": len(per_work), "matched_n": matched_n, "year_mismatch": year_mismatch,
        "max_partners_per_work": max((len(d["partners"]) for d in per_work.values()), default=0),
    }


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, "w_diagnostic_report.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    rng = np.random.default_rng(RANDOM_STATE)
    assign = pd.read_csv(ASSIGN)
    if "a_element_id" in assign.columns:
        pool = pd.unique(pd.concat([assign["a_element_id"], assign["b_element_id"]]).dropna())
    else:
        ni = pd.read_csv(NODE_INDEX)
        m = dict(zip(ni["node_idx"], ni["element_id"]))
        pool = pd.unique(pd.concat([assign["a_idx"], assign["b_idx"]]).map(m).dropna())
    pool = rng.choice(pool, size=min(POOL_SIZE, len(pool)), replace=False).tolist()

    neo = Neo()
    print("Finding depths ...")
    rows = neo.run("MATCH (n) WHERE elementId(n) IN $ids RETURN elementId(n) AS id, n.depth AS depth",
                   ids=pool)
    depth_of = {r["id"]: r["depth"] for r in rows}
    seeds = [r["id"] for r in neo.run("MATCH (n) WHERE n.depth = 0 RETURN elementId(n) AS id")]
    chosen = {0: seeds}
    for d in [1, 2]:
        ids = [i for i, dd in depth_of.items() if dd == d]
        chosen[d] = rng.choice(ids, size=min(PER_DEPTH, len(ids)), replace=False).tolist() if ids else []
    log("W DIAGNOSTIC -- sources of coverage > 1")
    log("Researchers analysed: " + ", ".join(f"depth {d}: {len(v)}" for d, v in chosen.items()))

    all_ids = [i for v in chosen.values() for i in v]
    print("Fetching node records ...")
    props = {}
    for i in range(0, len(all_ids), 500):
        for r in neo.run("MATCH (n) WHERE elementId(n) IN $ids RETURN elementId(n) AS id, properties(n) AS p",
                         ids=all_ids[i:i + 500]):
            props[r["id"]] = dict(r["p"])

    print("Fetching edges ...")
    edges = {i: [] for i in all_ids}
    q = (f"MATCH (n)-[e:{COAUTHOR_REL}]-(m) WHERE elementId(n) IN $ids "
         f"RETURN elementId(n) AS id, elementId(m) AS partner, e.{SHARED_WORKS_PROP} AS sw")
    for i in range(0, len(all_ids), EDGE_BATCH):
        for r in neo.run(q, ids=all_ids[i:i + EDGE_BATCH]):
            edges[r["id"]].append((r["partner"], r["sw"]))
        print(f"  edges fetched for {min(i + EDGE_BATCH, len(all_ids)):,} / {len(all_ids):,} researchers")
    neo.close()

    shared_keys = {}
    recs = []
    numeric_props = {}
    for d, ids in chosen.items():
        for eid in ids:
            p = props.get(eid, {})
            works = parse_works(p.get("works"))
            res = analyse_researcher(works, edges.get(eid, []), shared_keys)
            res["depth"] = d
            res["n_edges"] = len(edges.get(eid, []))
            for k, v in p.items():
                if k in ("works", "depth", "cs_relevance") or isinstance(v, bool):
                    continue
                if isinstance(v, (int, float)):
                    numeric_props.setdefault(k, 0)
                    numeric_props[k] += 1
                    res[f"prop:{k}"] = v
            recs.append(res)
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT_DIR, "w_diagnostic_researchers.csv"), index=False)

    log("\n=== 0. Fields ===")
    log("Fields in shared_works_json (count over sampled edges): " +
        ", ".join(f"{k}: {v:,}" for k, v in sorted(shared_keys.items(), key=lambda kv: -kv[1])))
    log("Numeric node properties found: " +
        (", ".join(f"{k} ({v})" for k, v in numeric_props.items()) or "none"))

    log("\n=== 1. Coverage (W rebuilt from the researcher's own edges / co-authored works in n.works) ===")
    agg = df.groupby("depth").agg(
        n=("coverage", "size"),
        median_coverage=("coverage", "median"),
        share_above_1=("coverage", lambda s: (s > 1.05).mean()),
        share_below_05=("coverage", lambda s: (s < 0.5).mean()),
        median_edges=("n_edges", "median"),
        median_works=("n_works", "median"))
    log(agg.round(3).to_string())

    log("\n=== 2. Where does the excess come from? (share of W_graph, mean over researchers) ===")
    df["Wg_pos"] = df["Wg"].where(df["Wg"] > 0)
    for col, label in [("dup_within", "B: same work repeated within one edge"),
                       ("over_edges", "C: more co-author edges than authors_count-1"),
                       ("unmatched_c", "A: shared works not found in n.works")]:
        df[f"sh_{col}"] = df[col] / df["Wg_pos"]
    over = df[df["coverage"] > 1.05]
    tab = pd.DataFrame({
        "all researchers": df.groupby("depth")[["sh_dup_within", "sh_over_edges", "sh_unmatched_c"]].mean().stack(),
        "coverage > 1 only": over.groupby("depth")[["sh_dup_within", "sh_over_edges", "sh_unmatched_c"]].mean().stack(),
    })
    tab = tab.rename(index={"sh_dup_within": "B: repeated within edge",
                            "sh_over_edges": "C: excess co-author edges",
                            "sh_unmatched_c": "A: not in n.works"}, level=1)
    log((tab * 100).round(1).to_string())
    log("Max number of in-graph co-author edges carrying one work (median over researchers): "
        + ", ".join(f"depth {d}: {g['max_partners_per_work'].median():.0f}" for d, g in df.groupby("depth")))

    log("\n=== 3. Is n.works complete? ===")
    log("Share of shared works found in n.works (by id, else title): " +
        ", ".join(f"depth {d}: {(g['matched_n'].sum() / max(g['shared_works'].sum(), 1)) * 100:.1f}%"
                  for d, g in df.groupby("depth")))
    for k in numeric_props:
        col = f"prop:{k}"
        if col in df.columns:
            ratio = df["n_works"] / df[col].replace(0, np.nan)
            log(f"len(n.works) / {k}: " + ", ".join(
                f"depth {d}: median {ratio[df['depth'] == d].median():.3f}, "
                f"share < 0.9: {(ratio[df['depth'] == d] < 0.9).mean() * 100:.0f}%"
                for d in sorted(df["depth"].unique())))

    log("\n=== 4. Duplicates inside n.works and year mismatches ===")
    log("Share of researchers with duplicate work ids in n.works: " +
        ", ".join(f"depth {d}: {(g['dup_ids'] > 0).mean() * 100:.1f}%" for d, g in df.groupby("depth")))
    log("Share of matched shared works whose year differs between the edge and n.works: " +
        ", ".join(f"depth {d}: {(g['year_mismatch'].sum() / max(g['matched_n'].sum(), 1)) * 100:.1f}%"
                  for d, g in df.groupby("depth")))

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()