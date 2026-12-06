"""
compute_collaboration_weight.py
================================
Compute the Newman (2001) weighted-collaboration score for every
COLLABORATED_WITH edge in a Neo4j graph and write it back as a NEW field.

Formula  (Newman, Phys. Rev. E 64, 016132 – Eq. 2):

        w_ij = sum_k  1 / (n_k - 1)

    where the sum runs over every paper k that the pair (i, j) co-authored,
    and n_k is the TOTAL number of authors on paper k.
    In this graph n_k == the `authors_count` field stored inside each work
    object of `shared_works_json`.

Example (your edge): 3 papers, each with authors_count = 5
        w = 1/(5-1) * 3 = 0.25 * 3 = 0.75

What this script does
---------------------
1. Streams ALL COLLABORATED_WITH edges (designed for ~7M edges).
2. For each edge: parses shared_works_json, sums 1/(authors_count-1)
   over every work whose authors_count >= 2.
3. Writes the result to a NEW edge property  (default: collaboration_weight).
   It ONLY sets this one property – nothing else in the graph is touched.
4. Writes two output files:
     - <STATS_FILE>      : statistics + the TOP_N edges (with author info)
     - <ALL_SCORES_FILE> : the full list of every score, sorted high -> low

Safety
------
* SET r.collaboration_weight = ...  only adds/overwrites THIS property.
* The operation is idempotent: re-running just recomputes the same value,
  so a crash simply means "restart from the beginning" with no harm.
* Set WRITE_TO_NEO4J = False to do a completely read-only dry run first.
* Set TEST_LIMIT to a small number to test on a handful of edges.

Requires:  pip install neo4j
"""

import json
import math
import heapq
import time
import sys
from array import array
from datetime import datetime, timedelta

from neo4j import GraphDatabase   # pip install neo4j

# ── Configuration ─────────────────────────────────────────────────────────────

NEO4J_URI       = "bolt://localhost:7687"
NEO4J_USER      = "neo4j"
NEO4J_PASSWORD  = ""        # ← change if needed
NEO4J_DATABASE  = "neo4j"            # default DB name

REL_TYPE        = "COLLABORATED_WITH"
SCORE_FIELD     = "collaboration_weight"   # the NEW property added to each edge

READ_FETCH_SIZE = 5_000     # records pulled per Neo4j round-trip (read)
WRITE_BATCH     = 1_000     # edges per write transaction

WRITE_TO_NEO4J  = True      # ← set False for a safe READ-ONLY dry run
TEST_LIMIT      = None      # ← set e.g. 10_000 to test; None = all 7M edges
RESUME          = False     # if True, only process edges missing the field
                            # (slower at scale – adds  WHERE r.<field> IS NULL)

TOP_N           = 10_000    # how many top edges to detail (with author info)
FETCH_TOP_AUTHORS = True    # fetch author node properties for the TOP_N edges
HIST_BINS       = 50        # number of histogram bins in the stats output

STATS_FILE      = "collaboration_scores_stats.json"
ALL_SCORES_FILE = "collaboration_scores_all.json"
WRITE_ALL_SCORES = True     # the full sorted list can be large (~100MB for 7M)
SCORE_ROUND     = 6         # round scores to this many decimals in the output

LOG_EVERY       = 100_000   # progress log frequency


# ── Helpers ───────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')}  {msg}", flush=True)


def parse_works(raw):
    """
    shared_works_json is stored (per your enrich script) as a LIST of
    JSON strings, one per work. Be robust to a few shapes just in case.
    Returns a list of dicts.
    """
    if raw is None:
        return []
    works = []
    if isinstance(raw, list):
        for el in raw:
            if isinstance(el, dict):
                works.append(el)
            elif isinstance(el, str):
                try:
                    works.append(json.loads(el))
                except (json.JSONDecodeError, TypeError):
                    pass
        return works
    if isinstance(raw, str):
        s = raw.strip()
        # try a JSON array, then a single object, then comma-separated objects
        for candidate in (s, f"[{s}]"):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, list):
                    return [w for w in parsed if isinstance(w, dict)]
                if isinstance(parsed, dict):
                    return [parsed]
            except (json.JSONDecodeError, TypeError):
                continue
    return works


def score_edge(works):
    """
    Returns (score, n_used, n_missing, n_single)
      n_used    – works that contributed to the score (authors_count >= 2)
      n_missing – works with no usable authors_count
      n_single  – works with authors_count < 2 (skipped, Newman excludes these)
    """
    score = 0.0
    n_used = n_missing = n_single = 0
    for w in works:
        ac = w.get("authors_count")
        if ac is None:
            n_missing += 1
            continue
        try:
            ac = int(ac)
        except (ValueError, TypeError):
            n_missing += 1
            continue
        if ac < 2:
            n_single += 1
            continue
        score += 1.0 / (ac - 1)
        n_used += 1
    return score, n_used, n_missing, n_single


def percentile(sorted_asc, p):
    """Linear-interpolation percentile from an ascending sorted list."""
    n = len(sorted_asc)
    if n == 0:
        return None
    if n == 1:
        return sorted_asc[0]
    k = (n - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_asc[int(k)]
    return sorted_asc[f] * (c - k) + sorted_asc[c] * (k - f)


# ── Neo4j write helper ────────────────────────────────────────────────────────

def _write_batch(tx, batch, rel_type, field):
    tx.run(
        f"""
        UNWIND $batch AS row
        MATCH ()-[r:{rel_type}]->()
        WHERE elementId(r) = row.eid
        SET r.`{field}` = row.score
        """,
        batch=batch,
    )


# ── Main ────────────────────────────────────────────────────────────────────--

def main():
    log("=== compute_collaboration_weight – start ===")
    log(f"Formula: w_ij = sum 1/(authors_count-1)   |   field = '{SCORE_FIELD}'")
    log(f"WRITE_TO_NEO4J={WRITE_TO_NEO4J}  TEST_LIMIT={TEST_LIMIT}  RESUME={RESUME}")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    read_query = f"""
    MATCH ()-[r:{REL_TYPE}]->()
    WHERE r.shared_works_json IS NOT NULL
    {"AND r." + SCORE_FIELD + " IS NULL" if RESUME else ""}
    RETURN elementId(r) AS eid,
           r.shared_works_count AS swc,
           r.shared_works_json  AS works
    """

    # --- accumulators ---------------------------------------------------------
    all_scores = array("d")          # every score (compact: 8 bytes each)
    top_heap = []                    # min-heap of (score, eid, swc) keeping TOP_N
    write_buffer = []

    n_edges = 0
    n_no_works = 0                   # edges whose json parsed to 0 works
    n_partial = 0                    # edges with >=1 missing authors_count work
    n_fully_missing = 0              # edges where NO work had authors_count
    n_swc_mismatch = 0               # parsed work count != shared_works_count
    works_total = works_missing = works_single = 0
    sum_score = sum_sq = 0.0
    min_score = float("inf")
    max_score = float("-inf")

    t0 = time.time()

    with driver.session(database=NEO4J_DATABASE) as read_sess, \
         driver.session(database=NEO4J_DATABASE) as write_sess:

        result = read_sess.run(read_query, fetch_size=READ_FETCH_SIZE)

        for record in result:
            eid = record["eid"]
            swc = record["swc"]
            works = parse_works(record["works"])

            if not works:
                n_no_works += 1
                continue

            score, n_used, n_missing, n_single = score_edge(works)

            works_total += len(works)
            works_missing += n_missing
            works_single += n_single
            if n_missing > 0:
                n_partial += 1
            if n_used == 0:
                n_fully_missing += 1
            if swc is not None and len(works) != swc:
                n_swc_mismatch += 1

            # stats
            n_edges += 1
            sum_score += score
            sum_sq += score * score
            if score < min_score:
                min_score = score
            if score > max_score:
                max_score = score

            all_scores.append(score)

            # keep TOP_N highest
            if TOP_N > 0:
                if len(top_heap) < TOP_N:
                    heapq.heappush(top_heap, (score, eid, swc))
                elif score > top_heap[0][0]:
                    heapq.heapreplace(top_heap, (score, eid, swc))

            # queue write
            if WRITE_TO_NEO4J:
                write_buffer.append({"eid": eid, "score": score})
                if len(write_buffer) >= WRITE_BATCH:
                    write_sess.execute_write(
                        _write_batch, write_buffer, REL_TYPE, SCORE_FIELD)
                    write_buffer = []

            if n_edges % LOG_EVERY == 0:
                elapsed = time.time() - t0
                rate = n_edges / elapsed if elapsed else 0
                log(f"  processed {n_edges:,} edges  "
                    f"({rate:,.0f}/s)  current score≈{score:.4f}")

            if TEST_LIMIT and n_edges >= TEST_LIMIT:
                log(f"  TEST_LIMIT reached ({TEST_LIMIT:,}). Stopping read.")
                break

        # final flush
        if WRITE_TO_NEO4J and write_buffer:
            write_sess.execute_write(
                _write_batch, write_buffer, REL_TYPE, SCORE_FIELD)
            write_buffer = []

    log(f"Pass done: {n_edges:,} edges scored in {time.time()-t0:,.0f}s.")

    if n_edges == 0:
        log("No edges scored – nothing to write. Check your data / config.")
        driver.close()
        return

    # --- statistics -----------------------------------------------------------
    log("Sorting scores and computing statistics …")
    asc = sorted(all_scores)                     # ascending list
    mean = sum_score / n_edges
    var = max(sum_sq / n_edges - mean * mean, 0.0)
    std = math.sqrt(var)

    stats = {
        "edges_scored":                 n_edges,
        "edges_skipped_empty_json":     n_no_works,
        "edges_with_some_missing_works": n_partial,
        "edges_fully_missing_authors_count": n_fully_missing,
        "edges_count_mismatch_vs_swc":  n_swc_mismatch,
        "works_total":                  works_total,
        "works_missing_authors_count":  works_missing,
        "works_single_author_skipped":  works_single,
        "score_min":   round(min_score, SCORE_ROUND),
        "score_max":   round(max_score, SCORE_ROUND),
        "score_mean":  round(mean, SCORE_ROUND),
        "score_std":   round(std, SCORE_ROUND),
        "score_sum":   round(sum_score, SCORE_ROUND),
        "score_median": round(percentile(asc, 50), SCORE_ROUND),
        "percentiles": {
            f"p{p}": round(percentile(asc, p), SCORE_ROUND)
            for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)
        },
    }

    # histogram
    if max_score > min_score:
        width = (max_score - min_score) / HIST_BINS
        counts = [0] * HIST_BINS
        for s in all_scores:
            idx = int((s - min_score) / width)
            if idx >= HIST_BINS:
                idx = HIST_BINS - 1
            counts[idx] += 1
        stats["histogram"] = {
            "bins": HIST_BINS,
            "bin_width": round(width, SCORE_ROUND),
            "range": [round(min_score, SCORE_ROUND), round(max_score, SCORE_ROUND)],
            "edges": [round(min_score + i * width, SCORE_ROUND)
                      for i in range(HIST_BINS + 1)],
            "counts": counts,
        }

    # --- top edges (with author info) -----------------------------------------
    top_sorted = sorted(top_heap, key=lambda x: x[0], reverse=True)
    top_eids = [eid for (_s, eid, _swc) in top_sorted]

    author_info = {}
    if FETCH_TOP_AUTHORS and top_eids:
        log(f"Fetching author info for top {len(top_eids):,} edges …")
        fetch_q = f"""
        UNWIND $eids AS eid
        MATCH (a)-[r:{REL_TYPE}]->(b)
        WHERE elementId(r) = eid
        RETURN eid AS eid,
               elementId(a) AS a_id, elementId(b) AS b_id,
               properties(a) AS a_props, properties(b) AS b_props
        """
        with driver.session(database=NEO4J_DATABASE) as s:
            for rec in s.run(fetch_q, eids=top_eids):
                author_info[rec["eid"]] = {
                    "from_id": rec["a_id"], "to_id": rec["b_id"],
                    "from": rec["a_props"], "to": rec["b_props"],
                }

    top_edges = []
    for rank, (score, eid, swc) in enumerate(top_sorted, 1):
        entry = {
            "rank": rank,
            "score": round(score, SCORE_ROUND),
            "shared_works_count": swc,
            "edge_elementId": eid,
        }
        if eid in author_info:
            entry.update(author_info[eid])
        top_edges.append(entry)

    # --- write output files ---------------------------------------------------
    out = {
        "generated_at": datetime.now().isoformat(),
        "field_name": SCORE_FIELD,
        "formula": "Newman 2001 Eq.2:  w_ij = sum_k 1/(authors_count_k - 1)",
        "wrote_to_neo4j": WRITE_TO_NEO4J,
        "statistics": stats,
        "top_n": TOP_N,
        "top_edges": top_edges,
    }
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log(f"Wrote statistics + top {len(top_edges):,} edges -> {STATS_FILE}")

    if WRITE_ALL_SCORES:
        desc = [round(s, SCORE_ROUND) for s in reversed(asc)]  # high -> low
        with open(ALL_SCORES_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "field_name": SCORE_FIELD,
                "count": len(desc),
                "scores_desc": desc,
            }, f, ensure_ascii=False)
        log(f"Wrote {len(desc):,} sorted scores -> {ALL_SCORES_FILE}")

    driver.close()
    log("=== All done. ===")
    if not WRITE_TO_NEO4J:
        log("NOTE: this was a DRY RUN – the graph was NOT modified.")


if __name__ == "__main__":
    main()