#!/usr/bin/env python3
r"""
Stage0_inspect_truth.py
=======================
Step 0 of the TPFG validation: look at what we have before writing the
linking code.

  1. Downloads the four small files of the MENTORSHIP dataset (Ke et al. 2022,
     Zenodo 10.5281/zenodo.4917086) that are needed for linking -- about
     450 MB in total; the 70 GB of embeddings are NOT downloaded:
        mentorship.csv.gz   mentor-mentee pairs (AFT person ids)
        researcher.csv.gz   AFT researchers (names, fields, ...)
        authorship.csv.gz   AFT person id <-> MAG paper id
        paper.csv.gz        MAG papers (year, DOI?, ...)
  2. Prints the columns, a few rows and the row count of each file.
  3. Prints the columns of our own tables (dyad_events, node_events_final).
  4. Prints the properties stored on a few Neo4j nodes and edges, to see
     whether we keep researcher names and OpenAlex work ids / DOIs.

Nothing is changed anywhere. Place this file in Analysis_results (or any
project folder) and press Run. Paste the whole output into the chat.

REQUIREMENTS: pandas, pyarrow, neo4j (only for step 4)
"""

import gzip
import os
import sys

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT_OVERRIDE = r""     # e.g. C:\Users\AMIT\PycharmProjects\DyadicCollaborations
PROJECT_MARKERS = ("Clastring_latest_version", "Analysis_results")


def project_root():
    """The first folder above this script that contains the project's main folders."""
    if PROJECT_ROOT_OVERRIDE:
        return PROJECT_ROOT_OVERRIDE
    d = SCRIPT_DIR
    while True:
        if any(os.path.isdir(os.path.join(d, m)) for m in PROJECT_MARKERS):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return os.path.dirname(SCRIPT_DIR)
        d = parent


PROJECT_ROOT = project_root()
OUT_DIR = os.path.join(SCRIPT_DIR, "truth_mentorship")

ZENODO = "https://zenodo.org/records/4917086/files/{}?download=1"
FILES = ["mentorship.csv.gz", "researcher.csv.gz", "authorship.csv.gz", "paper.csv.gz"]

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

INSPECT_NEO4J = False          # already inspected; set True to print again
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules"}
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)


def header(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78, flush=True)


# ----------------------------------------------------------------------
def download(name):
    path = os.path.join(OUT_DIR, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"  {name}: already downloaded ({os.path.getsize(path) / 1e6:.1f} MB)")
        return path
    import urllib.request                      # standard library, no install needed
    url = ZENODO.format(name)
    print(f"  downloading {name} ...", flush=True)
    tmp = path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    os.replace(tmp, path)
    return path


def count_lines(path):
    n = 0
    with gzip.open(path, "rb") as fh:
        for _ in fh:
            n += 1
    return max(n - 1, 0)          # minus the header


def inspect_csv(path):
    name = os.path.basename(path)
    try:
        head = pd.read_csv(path, nrows=5)
    except Exception as e:                       # e.g. a different separator
        print(f"  could not read {name} as CSV: {e}")
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            for _ in range(3):
                print("   ", fh.readline().rstrip())
        return
    print(f"\n--- {name}: {count_lines(path):,} rows")
    print("columns:", list(head.columns))
    print(head.to_string(index=False))


# ----------------------------------------------------------------------
def find_dirs():
    out = {}
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        base = os.path.basename(dirpath)
        par = os.path.basename(os.path.dirname(dirpath))
        has_pq = any(f.endswith(".parquet") for f in filenames)
        if base == "dyad_events" and par == "dyad_events" and has_pq:
            out.setdefault("dyad_events", dirpath)
        if base == "node_events_final" and has_pq:
            out.setdefault("node_events_final", dirpath)
        if "node_index.csv" in filenames:
            out.setdefault("node_index.csv", os.path.join(dirpath, "node_index.csv"))
    return out


def inspect_ours():
    found = find_dirs()
    for key in ("dyad_events", "node_events_final"):
        p = found.get(key)
        if not p:
            print(f"\n--- {key}: not found under {PROJECT_ROOT}")
            continue
        import pyarrow.dataset as ds
        d = ds.dataset(p, format="parquet")
        print(f"\n--- {key}: {p}")
        print("columns:", d.schema.names)
        print(d.head(5).to_pandas().to_string(index=False))
    p = found.get("node_index.csv")
    if p:
        h = pd.read_csv(p, nrows=5)
        print(f"\n--- node_index.csv: {p}")
        print("columns:", list(h.columns))
        print(h.to_string(index=False))
    else:
        print("\n--- node_index.csv: not found")


# ----------------------------------------------------------------------
def short(v, n=120):
    s = repr(v)
    return s if len(s) <= n else s[:n] + f"... (len {len(v) if hasattr(v, '__len__') else '?'})"


def inspect_neo4j():
    try:
        from neo4j import GraphDatabase
    except ImportError:
        print("neo4j driver not installed (pip install neo4j) -- skipped")
        return
    try:
        drv = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with drv.session(database=NEO4J_DATABASE) as s:
            print("node labels:", [r[0] for r in s.run("CALL db.labels()")])
            print("relationship types:", [r[0] for r in s.run("CALL db.relationshipTypes()")])
            for r in s.run("MATCH (n) RETURN labels(n) AS l, properties(n) AS p LIMIT 3"):
                print("\nNODE", r["l"])
                for k, v in r["p"].items():
                    print(f"   {k}: {short(v)}")
            for r in s.run("MATCH ()-[e]->() RETURN type(e) AS t, properties(e) AS p LIMIT 3"):
                print("\nEDGE", r["t"])
                for k, v in r["p"].items():
                    print(f"   {k}: {short(v)}")
        drv.close()
    except Exception as e:
        print(f"Neo4j not reachable ({e}). Start Neo4j and run again, or skip this part.")


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"project root: {PROJECT_ROOT}")
    header("1. MENTORSHIP dataset (Ke et al. 2022) -- download")
    paths = []
    for f in FILES:
        try:
            paths.append(download(f))
        except Exception as e:
            print(f"  FAILED to download {f}: {e}")
            print(f"  You can download it by hand from {ZENODO.format(f)} into {OUT_DIR}")

    header("2. MENTORSHIP dataset -- contents")
    for p in paths:
        inspect_csv(p)

    header("3. Our tables")
    inspect_ours()

    if INSPECT_NEO4J:
        header("4. Neo4j: what is stored on nodes and edges")
        inspect_neo4j()
    print("\nDone. Paste everything above into the chat.")


if __name__ == "__main__":
    sys.exit(main())