#!/usr/bin/env python3
"""
W check -- are the works "missing" from n.works really missing, or present
under a DIFFERENT OpenAlex id (duplicate records of the same paper)?

The previous check matched joint works to n.works by id only, and found a
trough in 2000-2009 (as low as 33% found). OpenAlex is known to contain
duplicate records of the same paper, so part of that gap may be id
mismatches rather than missing works. This matters for choosing W:

  - If most id-misses are found by TITLE, n.works is more complete than it
    looked, and OpenAlex's collaborative_publications is likely inflated
    by duplicates -> the uncorrected full W (from n.works) is the better W.
  - If they are not found by title either, the works are truly missing ->
    the corrected W (rescaled to collaborative_publications) is better.

For a sample of dyads (same seed as before, fewer per cluster) the script
reports:
  1. Share of joint works found in each partner's n.works by id, and by
     id OR normalized title, per publication year and BFS depth.
  2. Among id-misses, the share recovered by title, per year.
  3. The same by career stage, with works dated BEFORE the partner's
     first observed publication shown separately.
  4. Title duplicates inside n.works (same title, different ids), and how
     n.works counts compare with OpenAlex totals after de-duplicating by
     title.
Titles shorter than 15 characters are not used for matching (to avoid
false matches such as "Introduction" or "Editorial").

Fetched data are cached in w_title_check/cache.pkl, so re-running is fast.
Requires Neo4j (first run only). Just press Run in PyCharm.
Output: w_title_check/w_title_check_report.txt
"""

import os
import re
import json
import time
import pickle

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_SUFFIX = "_min5_age15"
ASSIGN     = os.path.join(SCRIPT_DIR, f"run{RUN_SUFFIX}", f"dyad_cluster_assignments{RUN_SUFFIX}.csv")
NODE_INDEX = os.path.join(SCRIPT_DIR, "dyad_events", "node_index.csv")
OUT_DIR    = os.path.join(SCRIPT_DIR, "w_title_check")
CACHE      = os.path.join(OUT_DIR, "cache.pkl")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")
COAUTHOR_REL      = "COLLABORATED_WITH"
SHARED_WORKS_PROP = "shared_works_json"

PER_CLUSTER      = 2_000
MIN_TITLE_LEN    = 15
RANDOM_STATE     = 42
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


def is_solo(w):
    s = w.get("is_solo")
    if isinstance(s, str):
        return s.strip().lower() == "true"
    return bool(s)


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


def fetch_all(pairs, eids):
    neo = Neo()
    researchers = {}
    q = ("MATCH (n) WHERE elementId(n) IN $ids RETURN elementId(n) AS id, n.works AS works, "
         "n.collaborative_publications AS collab, n.depth AS depth")
    for i in range(0, len(eids), 2_000):
        for r in neo.run(q, ids=eids[i:i + 2_000]):
            ws = []
            for w in parse_works(r["works"]):
                if isinstance(w, dict):
                    ws.append((norm_id(w.get("id")), norm_title(w.get("title")),
                               extract_year(w.get("publication_date")), is_solo(w)))
            researchers[r["id"]] = {"works": ws, "collab": r["collab"], "depth": r["depth"]}
        print(f"  researchers: {min(i + 2_000, len(eids)):,} / {len(eids):,}")
    edges = {}
    q = (f"UNWIND $pairs AS p MATCH (a)-[e:{COAUTHOR_REL}]-(b) "
         f"WHERE elementId(a) = p[0] AND elementId(b) = p[1] "
         f"RETURN p[0] AS a, p[1] AS b, e.{SHARED_WORKS_PROP} AS sw")
    for i in range(0, len(pairs), 500):
        for r in neo.run(q, pairs=pairs[i:i + 500]):
            lst = edges.setdefault((r["a"], r["b"]), [])
            for w in parse_works(r["sw"]):
                if isinstance(w, dict):
                    lst.append((norm_id(w.get("id")), norm_title(w.get("title")),
                                extract_year(w.get("publication_date"))))
        print(f"  edges: {min(i + 500, len(pairs)):,} / {len(pairs):,}")
    neo.close()
    return researchers, edges


# ----------------------------------------------------------------------
def build_checks(researchers, edges):
    """One row per (joint work on the edge, partner)."""
    idx = {}
    for e, rec in researchers.items():
        ids = {w[0] for w in rec["works"] if w[0]}
        titles = {w[1] for w in rec["works"] if w[1]}
        years = [w[2] for w in rec["works"] if w[2] is not None]
        idx[e] = (ids, titles, min(years) if years else None, rec["depth"])
    rows = []
    for (a, b), lst in edges.items():
        for wid, wt, y in lst:
            if y is None or (wid is None and wt is None):
                continue
            for e in (a, b):
                if e not in idx:
                    continue
                ids, titles, fy, depth = idx[e]
                by_id = wid is not None and wid in ids
                by_title = wt is not None and wt in titles
                rows.append({"year": y, "depth": depth, "career": (y - fy) if fy is not None else np.nan,
                             "by_id": by_id, "by_any": by_id or by_title,
                             "title_usable": wt is not None})
    df = pd.DataFrame(rows)
    df["year_bin"] = pd.cut(df["year"], YEAR_BINS, labels=YEAR_LABELS)
    df["career_bin"] = pd.cut(df["career"], [-1000, -1, 4, 9, 19, 29, 1000],
                              labels=["before first obs. pub", "0-4", "5-9", "10-19", "20-29", "30+"])
    return df


def dedup_stats(researchers):
    rows = []
    for e, rec in researchers.items():
        ws = rec["works"]
        titled = [w for w in ws if w[1]]
        n_titled = len(titled)
        n_unique = len({w[1] for w in titled})
        co = [w for w in ws if not w[3]]
        co_titled = {w[1] for w in co if w[1]}
        co_untitled = sum(1 for w in co if not w[1])
        collab = rec["collab"] if isinstance(rec["collab"], (int, float)) and rec["collab"] > 0 else np.nan
        rows.append({"depth": rec["depth"], "n_works": len(ws),
                     "dup_share": (1 - n_unique / n_titled) if n_titled else np.nan,
                     "has_dup": n_unique < n_titled,
                     "co_raw": len(co), "co_dedup": len(co_titled) + co_untitled,
                     "collab": collab})
    d = pd.DataFrame(rows)
    d["raw_over_collab"] = d["co_raw"] / d["collab"]
    d["dedup_over_collab"] = d["co_dedup"] / d["collab"]
    return d


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, "w_title_check_report.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    if os.path.exists(CACHE):
        print(f"Loading cached data from {CACHE} ...")
        with open(CACHE, "rb") as fh:
            researchers, edges = pickle.load(fh)
    else:
        assign = pd.read_csv(ASSIGN)
        parts = [g.sample(n=min(len(g), PER_CLUSTER), random_state=RANDOM_STATE)
                 for _, g in assign.groupby("cluster")]
        assign = pd.concat(parts, ignore_index=True)
        if "a_element_id" not in assign.columns or assign["a_element_id"].isna().any():
            ni = pd.read_csv(NODE_INDEX)
            m = dict(zip(ni["node_idx"], ni["element_id"]))
            assign["a_element_id"] = assign["a_idx"].map(m)
            assign["b_element_id"] = assign["b_idx"].map(m)
        assign = assign.dropna(subset=["a_element_id", "b_element_id"])
        pairs = [[a, b] for a, b in zip(assign["a_element_id"], assign["b_element_id"])]
        eids = pd.unique(pd.concat([assign["a_element_id"], assign["b_element_id"]])).tolist()
        print(f"Fetching {len(eids):,} researchers and {len(pairs):,} edges ...")
        researchers, edges = fetch_all(pairs, eids)
        with open(CACHE, "wb") as fh:
            pickle.dump((researchers, edges), fh)

    df = build_checks(researchers, edges)
    log("W TITLE CHECK -- missing works vs. duplicate ids")
    log(f"Dyads: {len(edges):,}; researchers: {len(researchers):,}; "
        f"joint work x partner checks: {len(df):,}")
    log(f"Joint works with a usable title (>= {MIN_TITLE_LEN} chars): {df['title_usable'].mean() * 100:.1f}%")
    log(f"Overall found -- by id: {df['by_id'].mean() * 100:.1f}%;  "
        f"by id or title: {df['by_any'].mean() * 100:.1f}%")

    log("\n=== 1. Share found (%), by publication year and BFS depth ===")
    log("By id:")
    log((df.pivot_table(index="year_bin", columns="depth", values="by_id", aggfunc="mean",
                        observed=False) * 100).round(1).to_string())
    log("\nBy id OR title:")
    log((df.pivot_table(index="year_bin", columns="depth", values="by_any", aggfunc="mean",
                        observed=False) * 100).round(1).to_string())

    log("\n=== 2. Among works NOT found by id: share recovered by title (%) ===")
    miss = df[~df["by_id"]]
    t = miss.groupby("year_bin", observed=False).agg(
        n_missing_by_id=("by_any", "size"),
        recovered_by_title=("by_any", "mean"),
        title_usable=("title_usable", "mean"))
    t["recovered_by_title"] = (t["recovered_by_title"] * 100).round(1)
    t["title_usable"] = (t["title_usable"] * 100).round(1)
    log(t.to_string())

    log("\n=== 3. By career stage of the partner (years since first observed publication) ===")
    c = df.groupby("career_bin", observed=False).agg(
        n=("by_id", "size"), by_id=("by_id", "mean"), by_any=("by_any", "mean"))
    c[["by_id", "by_any"]] = (c[["by_id", "by_any"]] * 100).round(1)
    log(c.to_string())
    log("('before first obs. pub' = joint works dated earlier than anything in the partner's n.works;"
        " these cannot be found by construction)")

    log("\n=== 4. Duplicates inside n.works, and counts vs OpenAlex totals ===")
    d = dedup_stats(researchers)
    s = d.groupby("depth").agg(
        n=("n_works", "size"),
        share_with_title_dups=("has_dup", "mean"),
        median_dup_share=("dup_share", "median"),
        median_raw_over_collab=("raw_over_collab", "median"),
        median_dedup_over_collab=("dedup_over_collab", "median"))
    s["share_with_title_dups"] = (s["share_with_title_dups"] * 100).round(1)
    log(s.round(3).to_string())
    log("(raw/dedup_over_collab = co-authored works in n.works, before/after removing title"
        " duplicates, divided by OpenAlex collaborative_publications)")

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()