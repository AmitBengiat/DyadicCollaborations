#!/usr/bin/env python3
"""
Stage 1 (v2) of the dyad-lifecycle-clustering pipeline.

Same event-table extraction as v1, but resilient to the long-running
single Cypher stream dropping partway through (observed: a
neo4j.exceptions.ServiceUnavailable / "defunct connection" error after
~30% of a ~6.18M-edge scan). Instead of one continuous
`session.run(EDGE_QUERY)` over the whole graph, this pages through the
edges with ORDER BY + SKIP/LIMIT, and after every page that completes
successfully:

  1. Flushes any full parquet batches (as before).
  2. Overwrites node_index.csv with the full node_idx <-> elementId
     mapping built so far (so a crash never leaves parquet data whose
     integer node_idx values can't be traced back to a real researcher).
  3. Writes the number of edges processed so far to a checkpoint file.

If the script is re-run after a crash, it reads the checkpoint and
node_index.csv back in and resumes from that offset -- SKIPping the
already-processed prefix -- instead of starting over from edge zero.
Within a single run, a dropped connection is retried automatically
(reconnecting and re-issuing the query with an updated SKIP) up to
MAX_RETRIES times before giving up.

Node ids are Neo4j elementId() STRINGS (not the deprecated integer id()).
They are remapped here to compact int32 indices.

Run:
    pip install neo4j pyarrow --break-system-packages
    python dyad_lifecycle_extract.py
"""

import os
import re
import json
import csv
import time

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
CHECKPOINT_PATH = os.path.join(OUT_DIR, "extract_checkpoint.txt")

BATCH_ROWS = 500_000    # flush a new parquet part file after this many rows
NODE_RANGE_SIZE = 50_000   # nodes per id() range scanned per page (no global sort needed)
CHECKPOINT_EVERY_PAGES = 10
MAX_RETRIES = 5             # retries per page before giving up entirely
# Checkpoint (and flush the parquet buffers) every this many pages. A
# checkpoint is ONLY ever written immediately after a flush, so the
# checkpoint can never claim progress for rows that are still sitting in
# an unwritten in-memory buffer. Lower = less work redone after a crash,
# but more (smaller) part files.

# Set to an int (e.g. 200_000) for a quick first pass over a subset of
# edges (paging/resume is disabled in this mode -- it's just a quick
# single-shot sanity check), or None to scan the whole graph with full
# paging + resume support.
EDGE_LIMIT = None

# NOTE: paging is done over NODE ID RANGES (id(a) in [low, high)), not
# over a globally SKIP/LIMIT'd, ORDER BY'd edge list. An ORDER BY over
# the full ~6M-edge match forces Neo4j to sort the entire result set in
# memory before returning anything, which overflows the transaction
# memory pool on large graphs -- this was tried and failed with
# MemoryPoolOutOfMemoryError. Filtering by an id() range instead needs
# no sort at all: each page is an independent, cheap range scan. Every
# edge is still returned exactly once, in the page whose range contains
# the id() of whichever endpoint has the smaller elementId (that's what
# the elementId(a) < elementId(b) de-duplication condition guarantees).
_query_body = f"""
MATCH (a)-[e:{COAUTHOR_REL}]-(b)
WHERE id(a) >= $low AND id(a) < $high
  AND elementId(a) < elementId(b)
  AND e.{SHARED_WORKS_PROP} IS NOT NULL
RETURN elementId(a) AS a_id, elementId(b) AS b_id,
       e.{SHARED_WORKS_PROP} AS shared_works_json
"""
_max_id_query = "MATCH (n) RETURN max(id(n)) AS max_id"

# Quick sanity-check mode (EDGE_LIMIT set): one shot, no id-range filter.
_sanity_query = f"""
MATCH (a)-[e:{COAUTHOR_REL}]-(b)
WHERE elementId(a) < elementId(b)
  AND e.{SHARED_WORKS_PROP} IS NOT NULL
RETURN elementId(a) AS a_id, elementId(b) AS b_id,
       e.{SHARED_WORKS_PROP} AS shared_works_json
LIMIT $limit
"""

# Bugs in the program itself (a typo'd name, a bad call signature) are not
# transient and must NOT be retried five times with backoff -- they should
# surface immediately.
NON_RETRYABLE = (NameError, TypeError, AttributeError, KeyError,
                 IndexError, ImportError, SyntaxError)


def parse_shared_works(raw):
    if raw is None:
        return []
    if isinstance(raw, list):
        if len(raw) == 0:
            return []
        if isinstance(raw[0], dict):
            return raw
        works = []
        for item in raw:
            works.extend(_parse_one_works_string(str(item)))
        return works
    return _parse_one_works_string(str(raw))


def _parse_one_works_string(raw):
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
    part files. Detects already-existing part files at init (so a
    resumed run appends new parts instead of overwriting old ones)."""

    def __init__(self, out_dir, schema, batch_rows=BATCH_ROWS):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.schema = schema
        self.batch_rows = batch_rows
        self.buffer = {name: [] for name in schema.names}
        existing = [f for f in os.listdir(out_dir) if f.startswith("part-") and f.endswith(".parquet")]
        self.part_idx = (max(int(f[5:10]) for f in existing) + 1) if existing else 0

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


def save_node_index(node_index):
    with open(NODE_INDEX_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["node_idx", "element_id"])
        for eid, i in node_index.items():
            w.writerow([i, eid])


def load_node_index():
    node_index = {}
    if os.path.exists(NODE_INDEX_PATH):
        with open(NODE_INDEX_PATH, "r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                node_index[row["element_id"]] = int(row["node_idx"])
    return node_index


def load_checkpoint():
    """Returns the next node-id range start (`low`) to resume from -- NOT
    an edge count. 0 if no checkpoint exists yet."""
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as fh:
            return int(fh.read().strip())
    return 0


def save_checkpoint(next_low):
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as fh:
        fh.write(str(next_low))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    node_index = load_node_index()
    resume_low = load_checkpoint()
    if resume_low > 0:
        print(f"Resuming from checkpoint: node-id ranges below {resume_low:,} "
              f"already scanned ({len(node_index):,} researchers already indexed).")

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

    stats = {"n_edges": 0, "n_works": 0}
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def consume(rows):
        """Turn one page of edge records into node/dyad event rows."""
        for rec in rows:
            a_idx = idx(rec["a_id"])
            b_idx = idx(rec["b_id"])
            for w in parse_shared_works(rec["shared_works_json"]):
                year = extract_year(w.get("publication_date"))
                n_authors = w.get("authors_count")
                if year is None or not n_authors or n_authors <= 1:
                    continue
                contrib = 1.0 / (n_authors - 1)
                node_writer.add({"node_idx": a_idx, "year": year, "contrib": contrib})
                node_writer.add({"node_idx": b_idx, "year": year, "contrib": contrib})
                dyad_writer.add({"a_idx": a_idx, "b_idx": b_idx,
                                 "year": year, "contrib": contrib})
                stats["n_works"] += 1
            stats["n_edges"] += 1

    def run_with_retry(query, label, **params):
        """Run one query, reconnecting on transient (connection) failures.
        Programming errors are re-raised immediately, not retried."""
        nonlocal driver
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                with driver.session(database=NEO4J_DATABASE) as session:
                    return list(session.run(query, **params))
            except NON_RETRYABLE:
                driver.close()
                raise
            except Exception as e:
                print(f"  WARNING: {label} failed on attempt "
                      f"{attempt}/{MAX_RETRIES} ({type(e).__name__}: {e}).")
                if attempt == MAX_RETRIES:
                    driver.close()
                    raise
                wait_s = 5 * attempt
                print(f"  Reconnecting and retrying in {wait_s}s ...")
                try:
                    driver.close()
                except Exception:
                    pass
                time.sleep(wait_s)
                driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    if EDGE_LIMIT:
        # Quick single-shot sanity-check mode: no paging, no resume.
        print(f"SANITY-CHECK MODE: reading at most {EDGE_LIMIT:,} edges "
              f"(no paging, no checkpointing).")
        consume(run_with_retry(_sanity_query, "sanity query", limit=EDGE_LIMIT))
    else:
        max_id_rows = run_with_retry(_max_id_query, "max(id(n)) query")
        max_id = max_id_rows[0]["max_id"] if max_id_rows else None
        if max_id is None:
            print("Graph appears to be empty (no nodes). Nothing to extract.")
            driver.close()
            return

        n_pages_total = (max_id + 1 + NODE_RANGE_SIZE - 1) // NODE_RANGE_SIZE
        print(f"Scanning node-id space 0..{max_id:,} in {n_pages_total:,} ranges "
              f"of {NODE_RANGE_SIZE:,} ids each (this is the slow step) ...")

        low = resume_low
        while low <= max_id:
            high = low + NODE_RANGE_SIZE
            page_rows = run_with_retry(
                _query_body, f"page id(a) in [{low:,}, {high:,})",
                low=low, high=high,
            )

            # NOTE: an empty page does NOT mean we are done -- id() ranges
            # are sparse (deleted nodes, nodes with no COLLABORATED_WITH
            # edge). The loop is bounded by max_id, never by an empty page.
            consume(page_rows)

            low = high
            pages_done = (low + NODE_RANGE_SIZE - 1) // NODE_RANGE_SIZE

            # CRITICAL ORDERING: flush buffered rows to parquet FIRST, then
            # persist the id map, and only then advance the checkpoint. If we
            # checkpointed while rows were still buffered, a crash would skip
            # those ranges on resume and silently lose their events.
            checkpointed = False
            if pages_done % CHECKPOINT_EVERY_PAGES == 0 or low > max_id:
                node_writer.flush()
                dyad_writer.flush()
                save_node_index(node_index)
                save_checkpoint(low)
                checkpointed = True

            print(f"  [{pages_done:,}/{n_pages_total:,}] id(a) < {low:,}: "
                  f"{stats['n_edges']:,} edges, {stats['n_works']:,} dated works, "
                  f"{len(node_index):,} researchers so far"
                  + (" (checkpoint saved) ..." if checkpointed else " ..."))

    driver.close()
    node_writer.flush()
    dyad_writer.flush()
    save_node_index(node_index)

    print(f"\nDone. {stats['n_edges']:,} edges, {stats['n_works']:,} dated shared works, "
          f"{len(node_index):,} distinct researchers.")
    print(f"node_events -> {NODE_EVENTS_DIR}/")
    print(f"dyad_events -> {DYAD_EVENTS_DIR}/")
    print(f"id map      -> {NODE_INDEX_PATH}")
    if os.path.exists(CHECKPOINT_PATH) and not EDGE_LIMIT:
        os.remove(CHECKPOINT_PATH)
        print("Checkpoint cleared (extraction completed in full).")


if __name__ == "__main__":
    main()