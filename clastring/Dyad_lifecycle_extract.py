#!/usr/bin/env python3
"""
Stage 1 of the dyad-lifecycle-clustering pipeline.

For every co-authorship edge, this reads `shared_works_json` (the same
field used in dyadic_intensity_distribution.py) and expands it into two
long-format event tables:

    node_events(node_idx, year, contrib)      -- feeds W_i(t) per researcher
    dyad_events(a_idx, b_idx, year, contrib)  -- feeds w_ij(t) per dyad

where contrib = 1 / (authors_count - 1) for each dated shared work
(the Newman 2001 fractional-counting scheme used in the Methods section).

Node ids are Neo4j elementId() STRINGS (not the deprecated integer id()).
They are remapped here to compact int32 indices -- saved to
node_index.csv -- to keep the parquet files small and joins in Stage 2
fast.

Run:
    pip install neo4j pyarrow --break-system-packages
    python dyad_lifecycle_extract.py
"""

import os
import re
import json
import csv

import pyarrow as pa
import pyarrow.parquet as pq
from neo4j import GraphDatabase

# ----------------------------------------------------------------------
# CONFIGURATION -- match dyadic_intensity_distribution.py's settings
# ----------------------------------------------------------------------
NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

COAUTHOR_REL       = "COLLABORATED_WITH"
SHARED_WORKS_PROP  = "shared_works_json"

SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
OUT_DIR         = os.path.join(SCRIPT_DIR, "dyad_events")
NODE_EVENTS_DIR = os.path.join(OUT_DIR, "node_events")
DYAD_EVENTS_DIR = os.path.join(OUT_DIR, "dyad_events")
NODE_INDEX_PATH = os.path.join(OUT_DIR, "node_index.csv")

BATCH_ROWS = 500_000   # flush a new parquet part file after this many rows

# Set to an int (e.g. 200_000) for a quick first pass over a subset of
# edges, or None to scan the whole graph.
EDGE_LIMIT = 200_000

_query_body = f"""
MATCH (a)-[e:{COAUTHOR_REL}]-(b)
WHERE elementId(a) < elementId(b)
  AND e.{SHARED_WORKS_PROP} IS NOT NULL
RETURN elementId(a) AS a_id, elementId(b) AS b_id,
       e.{SHARED_WORKS_PROP} AS shared_works_json
"""
EDGE_QUERY = _query_body + (f"\nLIMIT {EDGE_LIMIT}" if EDGE_LIMIT else "")


def parse_shared_works(raw):
    """`shared_works_json` comes back from the neo4j driver as a Python
    LIST (the property is stored as LIST<STRING> / LIST<MAP> in the
    graph, one entry per shared work), NOT as a single JSON string.
    Handle every shape we might realistically see:
      - list of dicts                       -> already usable
      - list of JSON-object strings          -> parse each individually,
                                                 falling back to a regex
                                                 scan per-string on failure
      - a single string (older / different
        export) of the form `{...}, {...}`   -> wrap in [ ] and parse
    """
    if raw is None:
        return []

    if isinstance(raw, list):
        if len(raw) == 0:
            return []
        if isinstance(raw[0], dict):
            return raw
        # list of strings: parse each element separately
        works = []
        for item in raw:
            works.extend(_parse_one_works_string(str(item)))
        return works

    # fallback: single concatenated string
    return _parse_one_works_string(str(raw))


def _parse_one_works_string(raw):
    """Parse a single string that is either one JSON object, or several
    JSON objects concatenated with commas and no enclosing [ ]."""
    candidate = raw.strip()
    if not candidate:
        return []
    if not candidate.startswith("["):
        candidate = "[" + candidate + "]"
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        dates = re.findall(r'"publication_date":\s*"(\d{4})-\d{2}-\d{2}"', raw)
        counts = re.findall(r'"authors_count":\s*(\d+)', raw)
        works = []
        for i, d in enumerate(dates):
            n = int(counts[i]) if i < len(counts) else 2
            works.append({"publication_date": f"{d}-01-01", "authors_count": n})
        return works


def extract_year(date_str):
    if not date_str:
        return None
    m = re.match(r"(\d{4})", date_str)
    return int(m.group(1)) if m else None


class ParquetBatchWriter:
    """Accumulates dict rows in memory and flushes to numbered parquet
    part files, so we never have to hold the full event table in RAM."""

    def __init__(self, out_dir, schema, batch_rows=BATCH_ROWS):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.schema = schema
        self.batch_rows = batch_rows
        self.buffer = {name: [] for name in schema.names}
        self.part_idx = 0

    def add(self, row):
        for k, v in row.items():
            self.buffer[k].append(v)
        if len(self.buffer[self.schema.names[0]]) >= self.batch_rows:
            self.flush()

    def flush(self):
        n = len(self.buffer[self.schema.names[0]])
        if n == 0:
            return
        table = pa.table(self.buffer, schema=self.schema)
        path = os.path.join(self.out_dir, f"part-{self.part_idx:05d}.parquet")
        pq.write_table(table, path)
        self.part_idx += 1
        self.buffer = {name: [] for name in self.schema.names}
        print(f"  wrote {path} ({n:,} rows)")


def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    os.makedirs(OUT_DIR, exist_ok=True)

    node_index = {}  # elementId string -> compact int32

    def idx(eid):
        k = node_index.get(eid)
        if k is None:
            k = len(node_index)
            node_index[eid] = k
        return k

    node_schema = pa.schema([
        ("node_idx", pa.int32()), ("year", pa.int16()), ("contrib", pa.float32()),
    ])
    dyad_schema = pa.schema([
        ("a_idx", pa.int32()), ("b_idx", pa.int32()),
        ("year", pa.int16()), ("contrib", pa.float32()),
    ])

    node_writer = ParquetBatchWriter(NODE_EVENTS_DIR, node_schema)
    dyad_writer = ParquetBatchWriter(DYAD_EVENTS_DIR, dyad_schema)

    n_edges, n_works = 0, 0
    with driver.session(database=NEO4J_DATABASE) as session:
        print("Querying Neo4j and streaming results (this is the slow step) ...")
        for rec in session.run(EDGE_QUERY):
            a_idx = idx(rec["a_id"])
            b_idx = idx(rec["b_id"])
            works = parse_shared_works(rec["shared_works_json"])
            for w in works:
                year = extract_year(w.get("publication_date"))
                n_authors = w.get("authors_count")
                if year is None or not n_authors or n_authors <= 1:
                    continue
                contrib = 1.0 / (n_authors - 1)

                node_writer.add({"node_idx": a_idx, "year": year, "contrib": contrib})
                node_writer.add({"node_idx": b_idx, "year": year, "contrib": contrib})
                dyad_writer.add({"a_idx": a_idx, "b_idx": b_idx, "year": year, "contrib": contrib})
                n_works += 1

            n_edges += 1
            if n_edges % 50_000 == 0:
                print(f"  processed {n_edges:,} edges, {n_works:,} dated works so far ...")

    driver.close()
    node_writer.flush()
    dyad_writer.flush()

    with open(NODE_INDEX_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["node_idx", "element_id"])
        for eid, i in node_index.items():
            w.writerow([i, eid])

    print(f"\nDone. {n_edges:,} edges, {n_works:,} dated shared works, "
          f"{len(node_index):,} distinct researchers.")
    print(f"node_events -> {NODE_EVENTS_DIR}/")
    print(f"dyad_events -> {DYAD_EVENTS_DIR}/")
    print(f"id map      -> {NODE_INDEX_PATH}")
    print("\nSet EDGE_LIMIT = None and re-run for the full graph once this looks right.")


if __name__ == "__main__":
    main()