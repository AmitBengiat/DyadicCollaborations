#!/usr/bin/env python3
"""
Stage W2 -- build CORRECTED collaborative output W for ALL researchers.

For every researcher in the network (every node that appears in
dyad_events/node_index.csv), this script reads n.works from Neo4j and
builds a corrected, year-by-year count of co-authored works:

  1. Co-authored works only (is_solo = False), dated.
  2. De-duplicated: works with the same normalized title (>= 15 chars)
     count once (OpenAlex holds duplicate records of the same paper);
     works without a usable title are de-duplicated by id.
  3. Each work is weighted by 1 / p(period, depth) from Stage W1, where p
     is the estimated share of a researcher's co-authored works present
     in n.works for that publication period and BFS depth. This corrects
     for works missing from n.works, including the 2000-2009 trough.

The output has exactly the same format as dyad_events/node_events
(node_idx, year, contrib), so every pipeline script can use it in place of
the original in-graph W. All outputs are written NEXT TO THIS SCRIPT
(the pipeline folder, PIPELINE_DIR, is only read):

  node_events_corrected/part-*.parquet
  node_summary_corrected/part-*.parquet
      (per researcher: depth, works in n.works, co-authored works before
       and after de-duplication, corrected total W, OpenAlex
       collaborative_publications)
  w_correction/stage_w2_report.txt

This is a LONG run (all ~3M researchers). It is resumable: progress is
checkpointed after every page of node ids, and re-running continues where
it stopped. Parsing runs in parallel on (CPU count - 1) processes.

Requires: Stage W1 output (w_correction/found_rate_table.csv), Neo4j.
Just press Run in PyCharm.
"""

import os
import re
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
# Folder of the clustering pipeline (where dyad_events/ lives) -- READ only.
# Everything this script writes goes next to the script itself.
PIPELINE_DIR = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\Clastring_latest_version"
NODE_INDEX  = os.path.join(PIPELINE_DIR, "dyad_events", "node_index.csv")
OUT_EVENTS  = os.path.join(SCRIPT_DIR, "node_events_corrected")
OUT_SUMMARY = os.path.join(SCRIPT_DIR, "node_summary_corrected")
W_DIR       = os.path.join(SCRIPT_DIR, "w_correction")
TABLE       = os.path.join(W_DIR, "found_rate_table.csv")
CHECKPOINT  = os.path.join(W_DIR, "stage_w2_checkpoint.txt")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

RANGE_SIZE    = 5_000      # node ids per page
MIN_TITLE_LEN = 15
N_PROC        = max(1, (os.cpu_count() or 2) - 1)

YEAR_BINS   = [0, 1989, 1999, 2004, 2009, 2014, 2019, 2100]
YEAR_LABELS = ["<1990", "1990-99", "2000-04", "2005-09", "2010-14", "2015-19", "2020+"]

EVENT_SCHEMA = pa.schema([("node_idx", pa.int32()), ("year", pa.int16()), ("contrib", pa.float32())])
SUMMARY_SCHEMA = pa.schema([("node_idx", pa.int32()), ("depth", pa.int8()), ("n_works", pa.int32()),
                            ("n_co_raw", pa.int32()), ("n_co_dedup", pa.int32()),
                            ("W_total", pa.float32()), ("collab", pa.float32())])


# ----------------------------------------------------------------------
# Parsing (module level, so worker processes can use it)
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


def year_bin(y):
    for lo, hi, lab in zip(YEAR_BINS[:-1], YEAR_BINS[1:], YEAR_LABELS):
        if lo < y <= hi:
            return lab
    return None


_WEIGHTS = None


def init_worker(weights):
    global _WEIGHTS
    _WEIGHTS = weights


def process_node(args):
    """Returns (node_idx, {year: corrected contribution}, summary tuple)."""
    node_idx, works_raw, depth, collab = args
    d = depth if depth in (0, 1, 2) else 2
    first_year = {}
    n_works = n_co_raw = 0
    for i, w in enumerate(parse_works(works_raw)):
        if not isinstance(w, dict):
            continue
        n_works += 1
        if is_solo(w):
            continue
        y = extract_year(w.get("publication_date"))
        if y is None:
            continue
        n_co_raw += 1
        t = norm_title(w.get("title"))
        wid = norm_id(w.get("id"))
        key = ("t", t) if t else (("i", wid) if wid else ("r", i))
        if key not in first_year or y < first_year[key]:
            first_year[key] = y
    per_year = {}
    for y in first_year.values():
        b = year_bin(y)
        if b is None:
            continue
        per_year[y] = per_year.get(y, 0.0) + _WEIGHTS[(b, d)]
    collab_v = float(collab) if isinstance(collab, (int, float)) else float("nan")
    summary = (node_idx, d, n_works, n_co_raw, len(first_year), float(sum(per_year.values())), collab_v)
    return node_idx, per_year, summary


# ----------------------------------------------------------------------
class Neo:
    def __init__(self):
        from neo4j import GraphDatabase
        self.GD = GraphDatabase
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def run(self, query, **params):
        for attempt in range(1, 6):
            try:
                with self.driver.session(database=NEO4J_DATABASE) as s:
                    return list(s.run(query, **params))
            except Exception as e:
                print(f"  WARNING: query failed (attempt {attempt}/5): {type(e).__name__}: {e}")
                if attempt == 5:
                    raise
                try:
                    self.driver.close()
                except Exception:
                    pass
                time.sleep(5 * attempt)
                self.driver = self.GD.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def close(self):
        self.driver.close()


def write_page(low, results):
    ev_nodes, ev_years, ev_contrib = [], [], []
    summaries = []
    for node_idx, per_year, summ in results:
        for y, c in per_year.items():
            ev_nodes.append(node_idx)
            ev_years.append(y)
            ev_contrib.append(c)
        summaries.append(summ)
    name = f"part-{low:012d}.parquet"
    ev = pa.table({"node_idx": pa.array(ev_nodes, pa.int32()),
                   "year": pa.array(ev_years, pa.int16()),
                   "contrib": pa.array(ev_contrib, pa.float32())}, schema=EVENT_SCHEMA)
    pq.write_table(ev, os.path.join(OUT_EVENTS, name))
    cols = list(zip(*summaries)) if summaries else [[] for _ in range(7)]
    sm = pa.table({"node_idx": pa.array(cols[0], pa.int32()), "depth": pa.array(cols[1], pa.int8()),
                   "n_works": pa.array(cols[2], pa.int32()), "n_co_raw": pa.array(cols[3], pa.int32()),
                   "n_co_dedup": pa.array(cols[4], pa.int32()), "W_total": pa.array(cols[5], pa.float32()),
                   "collab": pa.array(cols[6], pa.float32())}, schema=SUMMARY_SCHEMA)
    pq.write_table(sm, os.path.join(OUT_SUMMARY, name))
    return len(ev_nodes), len(summaries)


def final_report():
    s = pd.read_parquet(OUT_SUMMARY)
    rep = ["STAGE W2 -- corrected collaborative output W, all researchers",
           f"Researchers processed: {len(s):,}"]
    s["dedup_share"] = 1 - s["n_co_dedup"] / s["n_co_raw"].where(s["n_co_raw"] > 0)
    s["W_over_collab"] = s["W_total"] / s["collab"].where(s["collab"] > 0)
    s["dedup_over_collab"] = s["n_co_dedup"] / s["collab"].where(s["collab"] > 0)
    t = s.groupby("depth").agg(
        n=("node_idx", "size"),
        median_coauthored_raw=("n_co_raw", "median"),
        median_dup_share=("dedup_share", "median"),
        median_dedup_over_collab=("dedup_over_collab", "median"),
        median_Wcorr_over_collab=("W_over_collab", "median"),
        share_no_coauthored=("n_co_dedup", lambda x: (x == 0).mean()))
    rep.append("\nBy BFS depth:")
    rep.append(t.round(3).to_string())
    rep.append("\nW_corr / collaborative_publications is expected to be below 1 where OpenAlex's own")
    rep.append("count includes duplicate records, and close to 1 otherwise.")
    text = "\n".join(rep)
    print("\n" + text)
    with open(os.path.join(W_DIR, "stage_w2_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


# ----------------------------------------------------------------------
def main():
    if not os.path.exists(NODE_INDEX):
        raise FileNotFoundError(f"{NODE_INDEX} not found -- check PIPELINE_DIR at the top of this script.")
    if not os.path.exists(TABLE):
        raise FileNotFoundError(f"{TABLE} not found -- run Stage W1 (Dyad_W1_estimate_found_rate.py) first.")
    os.makedirs(OUT_EVENTS, exist_ok=True)
    os.makedirs(OUT_SUMMARY, exist_ok=True)

    tab = pd.read_csv(TABLE)
    weights = {(r.period, int(r.depth)): float(r.weight) for r in tab.itertuples()}

    print("Loading node index ...")
    ni = pd.read_csv(NODE_INDEX)
    idx_of = dict(zip(ni["element_id"], ni["node_idx"].astype(int)))
    del ni

    neo = Neo()
    max_id = neo.run("MATCH (n) RETURN max(id(n)) AS m")[0]["m"]
    low = 0
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT) as fh:
            low = int(fh.read().strip())
        print(f"Resuming from node id {low:,}")
    n_pages = (max_id + RANGE_SIZE) // RANGE_SIZE
    print(f"Node ids 0..{max_id:,}: {n_pages:,} pages of {RANGE_SIZE:,}; {N_PROC} worker processes.")

    q = ("MATCH (n) WHERE id(n) >= $low AND id(n) < $high "
         "RETURN elementId(n) AS eid, n.works AS works, n.depth AS depth, "
         "n.collaborative_publications AS collab")
    t_start, pages_done, researchers_done = time.time(), 0, 0
    with Pool(N_PROC, initializer=init_worker, initargs=(weights,)) as pool:
        while low <= max_id:
            high = low + RANGE_SIZE
            rows = neo.run(q, low=low, high=high)
            tasks = [(idx_of[r["eid"]], r["works"], r["depth"], r["collab"])
                     for r in rows if r["eid"] in idx_of]
            results = pool.map(process_node, tasks, chunksize=50) if tasks else []
            if results:
                write_page(low, results)
            with open(CHECKPOINT, "w") as fh:
                fh.write(str(high))
            pages_done += 1
            researchers_done += len(results)
            low = high
            elapsed = time.time() - t_start
            remaining = (max_id - low) / RANGE_SIZE * (elapsed / pages_done) if pages_done else 0
            print(f"  page {low // RANGE_SIZE:,}/{n_pages:,} | researchers this run: {researchers_done:,} | "
                  f"elapsed {elapsed / 60:.1f} min | est. remaining {remaining / 3600:.1f} h")
    neo.close()
    final_report()


if __name__ == "__main__":
    main()