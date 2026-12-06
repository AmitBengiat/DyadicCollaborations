"""
Dyad Longevity Diagnostic
==========================

Purpose: before investing in a full dyad-lifecycle clustering pipeline
(time-series k-means / DTW over r_ij(t)), we need to know how many dyads
in the co-authorship graph actually have enough temporal depth to make a
"lifecycle" analysis meaningful.

This script connects to the local Neo4j instance, pulls every edge's
`shared_works_json` field, and computes for each dyad:
    - first_year, last_year
    - span_years  = last_year - first_year
    - n_active_years = number of distinct years with >=1 shared work
    - shared_works_count

It then prints summary statistics and a rough histogram so you can decide
on a sensible longevity threshold (e.g. "keep dyads with span_years >= 8"
or "keep dyads with n_active_years >= 6") before building the full
extraction + clustering pipeline.

Requirements:
    pip install neo4j pandas --break-system-packages

Usage:
    Edit NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD below, then:
    python dyad_longevity_diagnostic.py
"""

import json
import re
from collections import Counter

import pandas as pd
from neo4j import GraphDatabase

# ---------------------------------------------------------------------
# Connection settings -- EDIT THESE to match your local Neo4j instance
# ---------------------------------------------------------------------
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = ""

# Optional: cap the number of edges pulled, for a quick first pass.
# Set to None to scan the entire graph (recommended once the quick pass
# looks reasonable -- with ~6.18M edges this may take a while and a lot
# of RAM if you keep everything in memory; see the streaming note below).
EDGE_LIMIT = 200_000


def parse_shared_works(raw_json_field):
    """
    The `shared_works_json` property comes back from the neo4j driver as
    a Python LIST (the underlying property is LIST<STRING> / LIST<MAP>),
    one entry per shared work -- NOT as a single JSON string. Handle:
      - list of dicts               -> already usable
      - list of JSON-object strings -> parse each one individually
      - a single string             -> wrap in [ ] and parse
    falling back to a regex-based date extractor if any piece is
    malformed JSON (e.g. an unescaped quote inside a title).
    """
    if raw_json_field is None:
        return []

    if isinstance(raw_json_field, list):
        if len(raw_json_field) == 0:
            return []
        if isinstance(raw_json_field[0], dict):
            return raw_json_field
        works = []
        for item in raw_json_field:
            works.extend(_parse_one_works_string(str(item)))
        return works

    return _parse_one_works_string(str(raw_json_field))


def _parse_one_works_string(raw_json_field):
    candidate = raw_json_field.strip()
    if not candidate:
        return []
    if not candidate.startswith("["):
        candidate = "[" + candidate + "]"
    try:
        works = json.loads(candidate)
        return works if isinstance(works, list) else [works]
    except json.JSONDecodeError:
        dates = re.findall(r'"publication_date":\s*"(\d{4})-\d{2}-\d{2}"', raw_json_field)
        return [{"publication_date": f"{y}-01-01"} for y in dates]


def extract_year(publication_date):
    if not publication_date:
        return None
    m = re.match(r"(\d{4})", publication_date)
    return int(m.group(1)) if m else None


def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    query = """
    MATCH (a)-[r:COLLABORATED_WITH]-(b)
    WHERE elementId(a) < elementId(b)
    RETURN elementId(a) AS a_id, elementId(b) AS b_id,
           r.shared_works_json AS shared_works_json,
           r.shared_works_count AS shared_works_count,
           r.Fractional_collaboration_weight AS frac_weight
    """
    if EDGE_LIMIT:
        query += f"\nLIMIT {EDGE_LIMIT}"

    rows = []
    with driver.session() as session:
        result = session.run(query)
        for record in result:
            works = parse_shared_works(record["shared_works_json"])
            years = sorted(
                y for y in (extract_year(w.get("publication_date")) for w in works)
                if y is not None
            )
            if not years:
                continue

            rows.append({
                "a_id": record["a_id"],
                "b_id": record["b_id"],
                "shared_works_count": record["shared_works_count"],
                "frac_weight": record["frac_weight"],
                "first_year": years[0],
                "last_year": years[-1],
                "span_years": years[-1] - years[0],
                "n_active_years": len(set(years)),
                "n_parsed_works": len(years),
            })

    driver.close()

    df = pd.DataFrame(rows)
    if df.empty:
        print("No edges parsed -- check the Cypher query / field names against your schema.")
        return

    print(f"Total dyads scanned: {len(df):,}\n")

    print("=== span_years (last shared work year - first shared work year) ===")
    print(df["span_years"].describe())
    print()

    print("=== n_active_years (distinct years with >=1 shared publication) ===")
    print(df["n_active_years"].describe())
    print()

    print("=== shared_works_count ===")
    print(df["shared_works_count"].describe())
    print()

    # Feasibility check for a few candidate thresholds
    print("=== Feasibility at candidate thresholds ===")
    for thresh in [3, 5, 8, 10, 15]:
        n_span = (df["span_years"] >= thresh).sum()
        n_active = (df["n_active_years"] >= thresh).sum()
        print(f"span_years >= {thresh:>2}: {n_span:>8,} dyads ({n_span / len(df):.2%})"
              f"   |   n_active_years >= {thresh:>2}: {n_active:>8,} dyads ({n_active / len(df):.2%})")

    df.to_csv("dyad_longevity_diagnostic_sample.csv", index=False)
    print("\nSaved per-dyad sample to dyad_longevity_diagnostic_sample.csv for further inspection.")


if __name__ == "__main__":
    main()