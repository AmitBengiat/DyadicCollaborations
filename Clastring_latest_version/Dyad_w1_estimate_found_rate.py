#!/usr/bin/env python3
"""
Stage W1 -- estimate how complete n.works is, by publication period and
BFS depth, from a NETWORK-WIDE sample (not only researchers in clustered
dyads), so that the correction can be applied to all researchers.

Method: for each sampled researcher, take up to 20 random co-authorship
edges and check, for every joint work stored on those edges, whether it
appears in the researcher's own n.works (by OpenAlex id, or by normalized
title of at least 15 characters). The share found, p(period, depth),
estimates the probability that a co-authored work of that researcher is
present in n.works.

Sample: all BFS-depth-0 seeds, a random sample of depth-1 researchers,
and a random sample of depth-2 researchers.

Outputs (in w_correction/):
  found_rate_table.csv   -- p and its sample size per (period, depth),
                            plus the weight 1/p used by Stage W2
  stage_w1_report.txt    -- the report to send back

Weight rules (applied here, used in Stage W2):
  - cells with fewer than MIN_CELL checks use the period's value pooled
    over all depths;
  - p is floored at P_FLOOR so that no single work gets a weight above
    1 / P_FLOOR.

Requires Neo4j. Just press Run in PyCharm (takes minutes, not hours).
"""

import os
import re
import json
import time

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Folder of the clustering pipeline (where dyad_events/ lives) -- READ only.
# Everything this script writes goes next to the script itself.
PIPELINE_DIR = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\Clastring_latest_version"
NODE_INDEX = os.path.join(PIPELINE_DIR, "dyad_events", "node_index.csv")
OUT_DIR    = os.path.join(SCRIPT_DIR, "w_correction")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")
COAUTHOR_REL      = "COLLABORATED_WITH"
SHARED_WORKS_PROP = "shared_works_json"

N_DEPTH1       = 3_000
N_DEPTH2       = 10_000
EDGES_PER_NODE = 20
MIN_TITLE_LEN  = 15
MIN_CELL       = 200
P_FLOOR        = 0.25
RANDOM_STATE   = 42

YEAR_BINS   = [0, 1989, 1999, 2004, 2009, 2014, 2019, 2100]
YEAR_LABELS = ["<1990", "1990-99", "2000-04", "2005-09", "2010-14", "2015-19", "2020+"]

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
    s = re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()
    return s if len(s) >= MIN_TITLE_LEN else None


def year_bin(y):
    for lo, hi, lab in zip(YEAR_BINS[:-1], YEAR_BINS[1:], YEAR_LABELS):
        if lo < y <= hi:
            return lab
    return None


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
def build_table(checks):
    """checks: DataFrame with period, depth, found. Returns the p / weight table."""
    cell = checks.groupby(["period", "depth"]).agg(p_raw=("found", "mean"), n=("found", "size")).reset_index()
    pooled = checks.groupby("period")["found"].mean().rename("p_pooled").reset_index()
    t = cell.merge(pooled, on="period", how="left")
    t["p"] = np.where(t["n"] >= MIN_CELL, t["p_raw"], t["p_pooled"])
    t["p"] = t["p"].clip(lower=P_FLOOR)
    t["weight"] = 1.0 / t["p"]
    # make sure every (period, depth) combination exists
    full = pd.MultiIndex.from_product([YEAR_LABELS, [0, 1, 2]], names=["period", "depth"]).to_frame(index=False)
    t = full.merge(t, on=["period", "depth"], how="left").merge(pooled, on="period", how="left",
                                                               suffixes=("", "_p2"))
    missing = t["p"].isna()
    t.loc[missing, "p"] = t.loc[missing, "p_pooled_p2"].clip(lower=P_FLOOR)
    t["p"] = t["p"].fillna(checks["found"].mean())
    t["weight"] = 1.0 / t["p"]
    t["n"] = t["n"].fillna(0).astype(int)
    return t[["period", "depth", "n", "p_raw", "p", "weight"]]


def main():
    if not os.path.exists(NODE_INDEX):
        raise FileNotFoundError(f"{NODE_INDEX} not found -- check PIPELINE_DIR at the top of this script.")
    os.makedirs(OUT_DIR, exist_ok=True)
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    rng = np.random.default_rng(RANDOM_STATE)
    neo = Neo()

    print("Listing depth-0 and depth-1 researchers ...")
    d0 = [r["id"] for r in neo.run("MATCH (n) WHERE n.depth = 0 RETURN elementId(n) AS id")]
    d1_all = [r["id"] for r in neo.run("MATCH (n) WHERE n.depth = 1 RETURN elementId(n) AS id")]
    d1 = rng.choice(d1_all, size=min(N_DEPTH1, len(d1_all)), replace=False).tolist()

    print("Sampling depth-2 researchers ...")
    ni = pd.read_csv(NODE_INDEX, usecols=["element_id"])
    exclude = set(d0) | set(d1_all)
    cand = rng.choice(ni["element_id"].to_numpy(), size=min(int(N_DEPTH2 * 1.3), len(ni)), replace=False)
    cand = [c for c in cand if c not in exclude]
    rows = []
    for i in range(0, len(cand), 5_000):
        rows += neo.run("MATCH (n) WHERE elementId(n) IN $ids RETURN elementId(n) AS id, n.depth AS depth",
                        ids=cand[i:i + 5_000])
    d2 = [r["id"] for r in rows if r["depth"] == 2][:N_DEPTH2]
    sample = {0: d0, 1: d1, 2: d2}
    log("STAGE W1 -- completeness of n.works, network-wide sample")
    log("Researchers sampled: " + ", ".join(f"depth {d}: {len(v):,}" for d, v in sample.items())
        + f"  (depth-1 population: {len(d1_all):,})")

    print("Fetching researchers ...")
    own = {}
    all_ids = [i for v in sample.values() for i in v]
    depth_of = {i: d for d, v in sample.items() for i in v}
    for i in range(0, len(all_ids), 2_000):
        for r in neo.run("MATCH (n) WHERE elementId(n) IN $ids RETURN elementId(n) AS id, n.works AS works",
                         ids=all_ids[i:i + 2_000]):
            ids, titles = set(), set()
            for w in parse_works(r["works"]):
                if isinstance(w, dict):
                    if w.get("id"):
                        ids.add(norm_id(w.get("id")))
                    t = norm_title(w.get("title"))
                    if t:
                        titles.add(t)
            own[r["id"]] = (ids, titles)
        print(f"  {min(i + 2_000, len(all_ids)):,} / {len(all_ids):,}")

    print("Fetching edges ...")
    q = (f"MATCH (n) WHERE elementId(n) IN $ids "
         f"CALL {{ WITH n MATCH (n)-[e:{COAUTHOR_REL}]-() RETURN e ORDER BY rand() LIMIT {EDGES_PER_NODE} }} "
         f"RETURN elementId(n) AS id, e.{SHARED_WORKS_PROP} AS sw")
    checks = []
    for i in range(0, len(all_ids), 200):
        for r in neo.run(q, ids=all_ids[i:i + 200]):
            if r["id"] not in own:
                continue
            ids, titles = own[r["id"]]
            for w in parse_works(r["sw"]):
                if not isinstance(w, dict):
                    continue
                y = extract_year(w.get("publication_date"))
                wid, wt = norm_id(w.get("id")), norm_title(w.get("title"))
                if y is None or (wid is None and wt is None):
                    continue
                b = year_bin(y)
                if b is None:
                    continue
                found = (wid is not None and wid in ids) or (wt is not None and wt in titles)
                checks.append((b, depth_of[r["id"]], found))
        print(f"  {min(i + 200, len(all_ids)):,} / {len(all_ids):,}")
    neo.close()

    ch = pd.DataFrame(checks, columns=["period", "depth", "found"])
    log(f"Joint-work checks: {len(ch):,}; overall found: {ch['found'].mean() * 100:.1f}%")

    log("\nShare found (%), by period and depth:")
    log((ch.pivot_table(index="period", columns="depth", values="found", aggfunc="mean")
           .reindex(YEAR_LABELS) * 100).round(1).to_string())
    log("\nNumber of checks per cell:")
    log(ch.pivot_table(index="period", columns="depth", values="found", aggfunc="size")
          .reindex(YEAR_LABELS).fillna(0).astype(int).to_string())

    table = build_table(ch)
    table.to_csv(os.path.join(OUT_DIR, "found_rate_table.csv"), index=False)
    log(f"\nWeights used by Stage W2 (1/p; cells with n < {MIN_CELL} use the pooled period value; "
        f"p floored at {P_FLOOR}):")
    log(table.pivot(index="period", columns="depth", values="weight").reindex(YEAR_LABELS)
             .round(3).to_string())

    with open(os.path.join(OUT_DIR, "stage_w1_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved {os.path.join(OUT_DIR, 'found_rate_table.csv')} and the report.")


if __name__ == "__main__":
    main()