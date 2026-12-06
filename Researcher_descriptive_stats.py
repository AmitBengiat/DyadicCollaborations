#!/usr/bin/env python3
"""
Descriptive statistics of ALL researchers (:Researcher nodes) in the Neo4j
collaboration graph -- academic age, research field, number of partners,
output, impact, institutions, countries, data quality.

Research field: the graph has no field property (checked automatically in
stage 1). The field of every researcher is therefore taken from OpenAlex
(author.topics -> topic / subfield / field / domain), using the OpenAlex
author id stored in n.id.

Stages (each one is cached in OUT_DIR/cache and resumes after a crash or
Ctrl+C -- just run the script again):
  1. SCHEMA     labels, relationship types, property keys, field-like keys.
  2. NEO4J      one row per researcher: node properties, parsed n.works
                (first/last publication year, team size, work types ...),
                and partner statistics from COLLABORATED_WITH edges.
                Plus an edge pass (shared works / fractional weight per edge).
  3. OPENALEX   topics of every researcher -> field / domain / subfield.
                Uses list requests (50 authors per call, $0.0001 each) while
                the daily budget lasts, then free single-author requests.
  4. ANALYSIS   report.txt (readable), summary.json (all numbers),
                researchers_table.parquet (one row per researcher, for your
                own analyses: pd.read_parquet(...)).

Academic age: there is no birth year. Two measures are computed from the
publication dates in n.works:
  career_span   = last_year - first_year
  academic_age  = REF_YEAR - first_year   (REF_YEAR = latest valid year in data)
Dates of exactly "1970-01-01" are treated as placeholders and ignored.

Number of partners: distinct neighbours over COLLABORATED_WITH (either
direction). NOTE: nodes at crawl depth 2 were reached as co-authors of
depth-1 nodes, so their partner list in the graph may be truncated -- every
table is also reported by depth.

OpenAlex API key (free, strongly recommended): set the environment variable
OPENALEX_API_KEY or fill OPENALEX_API_KEY below. Without a key the script still
works, using free single-author requests at ~10/s (about 3.5 days for 3M).

Run:   python Researcher_descriptive_stats.py
Test:  python Researcher_descriptive_stats.py --limit 5000
Only Neo4j part / no fields:  --skip-openalex
"""

import os
import re
import json
import time
import math
import argparse
import threading
import urllib.parse
import urllib.request
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

LABEL      = "Researcher"
REL        = "COLLABORATED_WITH"
WEIGHT_KEY = "Fractional_collaboration_weight"   # edge property (Newman weight)

OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY")
OPENALEX_MAILTO  = os.environ.get("OPENALEX_MAILTO", "")    # optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(SCRIPT_DIR, "researcher_stats")

NEO4J_BATCH      = 2_000      # researchers per Neo4j query
OPENALEX_CHUNK   = 2_000      # researchers written to the cache per round
MIN_VALID_YEAR   = 1900
PLACEHOLDER_DATE = "1970-01-01"
FIELD_LIKE_RE    = re.compile(r"field|topic|concept|domain|discipline|subject|area", re.I)

PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]

# Partner columns computed from COLLABORATED_WITH edges. They are NOT valid for
# depth-2 researchers (99% of nodes): the crawl stored only their edges to
# depth 0/1 researchers, never edges between two depth-2 researchers. They are
# therefore dropped from the final table and the report.
GRAPH_COLS = ["n_edges", "n_partners", "partners_depth01", "shared_works_sum",
              "shared_works_max", "weight_sum"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=0,
                   help="test run on the first N researchers only (separate output folder)")
    p.add_argument("--skip-openalex", action="store_true", help="do not fetch fields")
    p.add_argument("--skip-edges", action="store_true", help="skip the edge-level pass")
    p.add_argument("--retry-status", type=str, default="",
                   help="re-fetch researchers whose cached OpenAlex status is one of these, "
                        "e.g. 'error' or 'error,not_found'")
    p.add_argument("--openalex-only", action="store_true",
                   help="only fetch fields (ids read straight from Neo4j); can run in parallel with the Neo4j stage")
    p.add_argument("--rps", type=float, default=0,
                   help="OpenAlex requests per second (default 25 with key, 9 without)")
    p.add_argument("--workers", type=int, default=16, help="parallel OpenAlex requests")
    p.add_argument("--no-list-requests", action="store_true",
                   help="use only free single-author OpenAlex requests")
    return p.parse_args()


def log(msg):
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


def fmt_dur(sec):
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def get_driver():
    from neo4j import GraphDatabase
    if not NEO4J_PASSWORD:
        raise SystemExit("NEO4J_PASSWORD is not set. Set the environment variable NEO4J_PASSWORD "
                         "(e.g. in PowerShell: $env:NEO4J_PASSWORD = '...') and run again.")
    d = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD),
                             notifications_min_severity="OFF")
    try:
        d.verify_connectivity()
    except Exception as e:
        raise SystemExit(f"Neo4j is NOT reachable at {NEO4J_URI} ({type(e).__name__}). Start it and re-run.")
    return d


# ======================================================================
# 1. SCHEMA
# ======================================================================
def stage_schema(driver, paths):
    if os.path.exists(paths["schema"]):
        with open(paths["schema"], encoding="utf-8") as f:
            return json.load(f)
    log("Stage 1: schema check ...")
    with driver.session(database=NEO4J_DATABASE) as s:
        labels = [r["label"] for r in s.run("CALL db.labels() YIELD label RETURN label")]
        rels = [r["t"] for r in s.run("CALL db.relationshipTypes() YIELD relationshipType AS t RETURN t")]
        label_counts = {l: s.run(f"MATCH (n:`{l}`) RETURN count(n) AS c").single()["c"] for l in labels}
        rel_counts = {t: s.run(f"MATCH ()-[r:`{t}`]->() RETURN count(r) AS c").single()["c"] for t in rels}
        node_props = {}
        for r in s.run("CALL db.schema.nodeTypeProperties()"):
            node_props[r["propertyName"]] = r["propertyTypes"]
        rel_props = {}
        for r in s.run("CALL db.schema.relTypeProperties()"):
            if r["propertyName"]:
                rel_props[r["propertyName"]] = r["propertyTypes"]
        depth = {str(r["d"]): r["c"] for r in
                 s.run(f"MATCH (n:{LABEL}) RETURN n.depth AS d, count(*) AS c ORDER BY d")}
    field_like = [k for k in node_props if FIELD_LIKE_RE.search(k)]
    schema = {"labels": label_counts, "relationship_types": rel_counts,
              "node_properties": node_props, "relationship_properties": rel_props,
              "field_like_node_properties": field_like, "nodes_by_depth": depth}
    with open(paths["schema"], "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    return schema


# ======================================================================
# 2. NEO4J -- node pass
# ======================================================================
NODE_QUERY = f"""
UNWIND $ids AS eid
MATCH (n:{LABEL}) WHERE elementId(n) = eid
CALL (n) {{
    OPTIONAL MATCH (n)-[r:{REL}]-(m)
    RETURN count(r) AS n_edges, count(DISTINCT m) AS n_partners,
           sum(coalesce(r.shared_works_count, 0)) AS shared_works_sum,
           max(r.shared_works_count) AS shared_works_max,
           sum(coalesce(r.{WEIGHT_KEY}, 0.0)) AS weight_sum,
           count(DISTINCT CASE WHEN m.depth <= 1 THEN m END) AS partners_depth01
}}
RETURN eid, n.id AS openalex_id, n.name AS name, n.country AS country,
       n.institution AS institution, size(coalesce(n.past_institutions, [])) AS n_past_institutions,
       n.total_publications AS total_publications, n.solo_publications AS solo_publications,
       n.collaborative_publications AS collaborative_publications,
       n.total_citations AS total_citations, n.h_index AS h_index, n.i10_index AS i10_index,
       n.cs_relevance AS cs_relevance, n.depth AS depth, n.works AS works,
       n_edges, n_partners, shared_works_sum, shared_works_max, weight_sum, partners_depth01
"""


def parse_works(works, max_year, type_counter, quality):
    """Summary of one researcher's n.works list."""
    years, team, cites, journals = [], [], [], set()
    n_listed = n_placeholder = n_bad = n_unparsed = n_solo = 0
    for w in works or []:
        n_listed += 1
        try:
            d = json.loads(w) if isinstance(w, str) else w
        except (json.JSONDecodeError, TypeError):
            n_unparsed += 1
            continue
        if not isinstance(d, dict):
            n_unparsed += 1
            continue
        date = d.get("publication_date") or ""
        if date.startswith(PLACEHOLDER_DATE):
            n_placeholder += 1
        else:
            try:
                y = int(date[:4])
                if MIN_VALID_YEAR <= y <= max_year:
                    years.append(y)
                else:
                    n_bad += 1
            except ValueError:
                n_bad += 1
        type_counter[d.get("type") or "unknown"] += 1
        cc = d.get("coauthors_count")
        if isinstance(cc, (int, float)):
            team.append(cc)
        c = d.get("citations")
        if isinstance(c, (int, float)):
            cites.append(c)
        if d.get("journal"):
            journals.add(d["journal"])
        if d.get("is_solo") is True:
            n_solo += 1
    quality["works_listed"] += n_listed
    quality["works_placeholder_1970"] += n_placeholder
    quality["works_bad_or_missing_date"] += n_bad
    quality["works_unparsable_json"] += n_unparsed
    out = {"n_works_listed": n_listed, "n_works_dated": len(years), "n_works_solo_flag": n_solo,
           "n_distinct_journals": len(journals),
           "first_year": min(years) if years else np.nan,
           "last_year": max(years) if years else np.nan,
           "n_active_years": len(set(years)),
           "mean_team_size": float(np.mean(team)) if team else np.nan,
           "median_team_size": float(np.median(team)) if team else np.nan,
           "max_team_size": max(team) if team else np.nan,
           "works_citations_sum": float(sum(cites)) if cites else np.nan}
    return out


def stage_neo4j_nodes(driver, paths, limit):
    nodes_dir = paths["nodes_dir"]
    os.makedirs(nodes_dir, exist_ok=True)
    if os.path.exists(paths["nodes_done"]):
        return
    if os.path.exists(paths["eids"]):
        eids = pd.read_parquet(paths["eids"])["eid"].tolist()
    else:
        log("Stage 2: listing all researcher ids ...")
        with driver.session(database=NEO4J_DATABASE) as s:
            eids = [r["eid"] for r in s.run(f"MATCH (n:{LABEL}) RETURN elementId(n) AS eid", fetch_size=50_000)]
        if limit:
            eids = eids[:limit]
        pd.DataFrame({"eid": eids}).to_parquet(paths["eids"], index=False)
    max_year = time.localtime().tm_year + 1
    n_batches = math.ceil(len(eids) / NEO4J_BATCH)
    log(f"Stage 2: {len(eids):,} researchers in {n_batches:,} batches of {NEO4J_BATCH:,}")
    t0, done_now = time.time(), 0
    for b in range(n_batches):
        part = os.path.join(nodes_dir, f"part_{b:05d}.parquet")
        if os.path.exists(part):
            continue
        ids = eids[b * NEO4J_BATCH:(b + 1) * NEO4J_BATCH]
        for attempt in range(1, 7):
            try:
                with driver.session(database=NEO4J_DATABASE) as s:
                    recs = list(s.run(NODE_QUERY, ids=ids))
                break
            except Exception as e:
                if attempt == 6:
                    raise
                wait = min(30 * attempt, 180)
                log(f"  batch {b} failed ({type(e).__name__}: {str(e)[:120]}); retry in {wait}s")
                time.sleep(wait)
        rows, types, quality = [], Counter(), Counter()
        for r in recs:
            row = dict(r)
            works = row.pop("works")
            row.update(parse_works(works, max_year, types, quality))
            rows.append(row)
        pd.DataFrame(rows).to_parquet(part, index=False)
        with open(part.replace(".parquet", ".json"), "w", encoding="utf-8") as f:
            json.dump({"types": types, "quality": quality}, f)
        done_now += 1
        if done_now % 10 == 0 or b == n_batches - 1:
            el = time.time() - t0
            left = sum(1 for k in range(b + 1, n_batches)
                       if not os.path.exists(os.path.join(nodes_dir, f"part_{k:05d}.parquet")))
            log(f"  Neo4j batch {b + 1:,}/{n_batches:,}  ({el / done_now:.1f}s/batch, ETA {fmt_dur(el / done_now * left)})")
    open(paths["nodes_done"], "w").close()


def stage_neo4j_edges(driver, paths, limit):
    if os.path.exists(paths["edges"]):
        return
    log("Stage 2b: edge pass (shared works / weight per edge) ...")
    q = (f"MATCH ()-[r:{REL}]->() RETURN r.shared_works_count AS sw, r.{WEIGHT_KEY} AS w"
         + (f" LIMIT {limit * 5}" if limit else ""))
    for attempt in range(1, 4):
        try:
            sw, w = [], []
            with driver.session(database=NEO4J_DATABASE) as s:
                for i, r in enumerate(s.run(q, fetch_size=20_000)):
                    sw.append(r["sw"])
                    w.append(r["w"])
                    if i and i % 1_000_000 == 0:
                        log(f"  {i:,} edges")
            break
        except Exception as e:
            if attempt == 3:
                raise
            log(f"  edge pass failed ({type(e).__name__}); retry in 60s")
            time.sleep(60)
    pd.DataFrame({"shared_works_count": pd.array(sw, dtype="Int64"),
                  "fractional_weight": pd.array(w, dtype="Float64")}).to_parquet(paths["edges"], index=False)


# ======================================================================
# 3. OPENALEX -- research field
# ======================================================================
class BudgetExhausted(Exception):
    pass


class RateLimiter:
    def __init__(self, rps):
        self.interval = 1.0 / rps
        self.lock = threading.Lock()
        self.next_t = time.monotonic()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(self.next_t, now)
            self.next_t = t + self.interval
        if t > now:
            time.sleep(t - now)


class OpenAlexClient:
    BASE = "https://api.openalex.org"

    def __init__(self, rps, use_lists):
        self.limiter = RateLimiter(rps)
        self.use_lists = use_lists
        self.lists_off_until = 0.0      # list budget exhausted until this time (resets daily)
        self.stats = Counter()
        self.lock = threading.Lock()

    def _url(self, path, params):
        params = dict(params)
        if OPENALEX_API_KEY:
            params["api_key"] = OPENALEX_API_KEY
        if OPENALEX_MAILTO:
            params["mailto"] = OPENALEX_MAILTO
        return f"{self.BASE}{path}?{urllib.parse.urlencode(params, safe='|:,')}"

    def _get(self, url, is_list):
        for attempt in range(1, 9):
            self.limiter.wait()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "researcher-descriptive-stats/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                body = {}
                try:
                    body = json.loads(e.read().decode("utf-8", "replace"))
                except Exception:
                    pass
                if e.code == 429 and body.get("reason") == "daily_budget":
                    if is_list:
                        raise BudgetExhausted(float(body.get("retryAfter", 3600)))
                    wait = min(float(body.get("retryAfter", 600)), 3600)
                    log(f"  OpenAlex daily budget exhausted even for single requests; sleeping {fmt_dur(wait)}")
                    time.sleep(wait)
                    continue
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(2 ** attempt, 120))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                time.sleep(min(2 ** attempt, 120))
        raise RuntimeError(f"OpenAlex did not respond: {url[:120]}")

    def fetch_batch(self, short_ids):
        """short_ids: up to 50 ids like 'A5000296607'. Returns {short_id: author_json or None}."""
        out = {}
        if self.use_lists and len(short_ids) > 1 and time.time() >= self.lists_off_until:
            try:
                self._list_call(short_ids, out)
            except BudgetExhausted as be:
                with self.lock:
                    if time.time() >= self.lists_off_until:
                        wait = be.args[0] if be.args else 3600
                        log(f"  List-request budget used up -> free single requests for {fmt_dur(wait)} "
                            f"(until the daily reset)")
                        self.lists_off_until = time.time() + wait + 60
            except Exception as e:      # list call failed for another reason -> fall back to singles
                with self.lock:
                    self.stats["list_failures"] += 1
        for sid in short_ids:          # missing from the list call (merged ids) or list mode off
            if sid not in out:
                try:
                    out[sid] = self._get(self._url(f"/authors/{sid}", {"select": "id,topics"}), False)
                except Exception as e:  # mark it and go on; re-fetch later with --retry-status error
                    out[sid] = {"__error__": f"{type(e).__name__}: {str(e)[:200]}"}
                    with self.lock:
                        self.stats["errors"] += 1
                with self.lock:
                    self.stats["single_requests"] += 1
        return out

    def _list_call(self, short_ids, out):
        data = self._get(self._url("/authors", {"filter": "openalex_id:" + "|".join(short_ids),
                                                "per-page": 50, "select": "id,topics"}), True)
        for a in (data or {}).get("results", []):
            out[a["id"].rsplit("/", 1)[-1]] = a
        with self.lock:
            self.stats["list_requests"] += 1


def summarise_topics(author):
    """Compact field description of one OpenAlex author."""
    if author is None:
        return {"oa_status": "not_found"}
    if "__error__" in author:
        return {"oa_status": "error", "oa_error": author["__error__"]}
    topics = author.get("topics") or []
    if not topics:
        return {"oa_status": "no_topics", "oa_id_returned": author.get("id")}
    top = max(topics, key=lambda t: t.get("count") or 0)

    def name(t, level):
        return ((t.get(level) or {}).get("display_name")) if level else t.get("display_name")

    field_c, dom_c, sub_c = Counter(), Counter(), Counter()
    for t in topics:
        c = t.get("count") or 0
        field_c[name(t, "field")] += c
        dom_c[name(t, "domain")] += c
        sub_c[name(t, "subfield")] += c
    tot = sum(field_c.values()) or 1
    dom_field, dom_field_n = field_c.most_common(1)[0]
    return {"oa_status": "ok", "oa_id_returned": author.get("id"),
            "primary_topic": name(top, None), "primary_topic_subfield": name(top, "subfield"),
            "primary_topic_field": name(top, "field"), "primary_topic_domain": name(top, "domain"),
            "field": dom_field, "field_share": dom_field_n / tot,
            "subfield": sub_c.most_common(1)[0][0], "domain": dom_c.most_common(1)[0][0],
            "n_topics": len(topics), "n_fields": len(field_c), "n_domains": len(dom_c),
            "field_counts": dict(field_c)}


def openalex_ids_from_neo4j(driver, paths, limit):
    if not os.path.exists(paths["oa_ids"]):
        log("Listing OpenAlex ids from Neo4j ...")
        with driver.session(database=NEO4J_DATABASE) as s:
            ids = [r["id"] for r in s.run(f"MATCH (n:{LABEL}) RETURN n.id AS id", fetch_size=50_000)]
        if limit:
            ids = ids[:limit]
        pd.DataFrame({"openalex_id": ids}).to_parquet(paths["oa_ids"], index=False)
    return pd.read_parquet(paths["oa_ids"])["openalex_id"].tolist()


def stage_openalex(paths, args, ids=None):
    if ids is None:
        ids = []
        for f in sorted(os.listdir(paths["nodes_dir"])):
            if f.endswith(".parquet"):
                ids.extend(pd.read_parquet(os.path.join(paths["nodes_dir"], f), columns=["openalex_id"])["openalex_id"])
    ids = [i for i in pd.unique(pd.Series(ids).dropna())]
    status = {}                     # last record per researcher wins
    if os.path.exists(paths["openalex"]):
        with open(paths["openalex"], encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    status[r["openalex_id"]] = r.get("oa_status")
                except (json.JSONDecodeError, KeyError):
                    pass        # e.g. a half-written last line after a crash
    retry = {s.strip() for s in (args.retry_status or "").split(",") if s.strip()}
    done = {i for i, s in status.items() if s not in retry}
    todo = [i for i in ids if i not in done]
    sc = Counter(status.values())
    log(f"Stage 3: OpenAlex fields -- {len(ids):,} researchers, {len(done):,} cached, {len(todo):,} to fetch"
        f"   (cached status: {dict(sc)}" + (f"; re-fetching status {sorted(retry)}" if retry else "") + ")")
    if not todo:
        return
    rps = args.rps or (25 if OPENALEX_API_KEY else 9)
    if not OPENALEX_API_KEY:
        log("  NOTE: OPENALEX_API_KEY is not set (environment variable) -- running keyless (slower). "
            "Set it with $env:OPENALEX_API_KEY = '...' . Get a free key: https://openalex.org/")
    client = OpenAlexClient(rps, use_lists=not args.no_list_requests)
    t0, n_done = time.time(), 0
    with open(paths["openalex"], "a", encoding="utf-8") as fout, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        for c in range(0, len(todo), OPENALEX_CHUNK):
            chunk = todo[c:c + OPENALEX_CHUNK]
            batches = [chunk[i:i + 50] for i in range(0, len(chunk), 50)]
            short = [[x.rsplit("/", 1)[-1] for x in b] for b in batches]
            for full_ids, res in zip(batches, pool.map(client.fetch_batch, short)):
                for fid in full_ids:
                    rec = summarise_topics(res.get(fid.rsplit("/", 1)[-1]))
                    rec["openalex_id"] = fid
                    rec["oa_fetched_at"] = time.strftime("%Y-%m-%d %H:%M")
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n_done += len(chunk)
            el = time.time() - t0
            rate = n_done / el
            log(f"  OpenAlex {len(done) + n_done:,}/{len(ids):,}  ({rate:,.0f} researchers/s, "
                f"ETA {fmt_dur((len(todo) - n_done) / rate)})  "
                f"list={client.stats['list_requests']:,} single={client.stats['single_requests']:,} "
                f"errors={client.stats['errors']:,}")


# ======================================================================
# 4. ANALYSIS
# ======================================================================
def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if x is pd.NA or x is None:
        return None
    return x


def describe(s):
    s = pd.to_numeric(s, errors="coerce").astype("float64")
    v = s.dropna()
    d = {"n": int(v.size), "missing": int(s.size - v.size)}
    if v.size:
        d.update({"mean": v.mean(), "std": v.std(), "min": v.min(), "max": v.max(),
                  "skew": v.skew() if v.size > 2 else np.nan,
                  **{f"p{p}": np.percentile(v, p) for p in PCTS}})
    return d


def int_hist(s, cap):
    v = pd.to_numeric(s, errors="coerce").dropna().astype(int).clip(upper=cap)
    vc = v.value_counts().sort_index()
    return {"values": vc.index.tolist(), "counts": vc.tolist(), "note": f"last value = {cap} or more"}


def log_hist(s):
    v = pd.to_numeric(s, errors="coerce").dropna()
    edges = [0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10_000, np.inf]
    c = pd.cut(v, edges, right=False).value_counts().sort_index()
    return {"bins": [str(i) for i in c.index], "counts": c.tolist()}


def counts_table(s, top=None):
    vc = s.fillna("(missing)").replace("", "(empty)").value_counts()
    total = vc.sum()
    if top:
        other = vc.iloc[top:].sum()
        vc = vc.iloc[:top]
        if other:
            vc["(other)"] = other
    return pd.DataFrame({"n": vc, "%": vc / total * 100})


NUMERIC = {
    "academic_age": "academic age (REF_YEAR - first year)",
    "career_span": "career span (last - first year)",
    "first_year": "first publication year",
    "n_active_years": "years with >=1 publication",
    "total_publications": "total publications",
    "solo_publications": "solo publications",
    "collaborative_publications": "collaborative publications",
    "solo_share": "solo share of publications",
    "total_citations": "total citations",
    "citations_per_pub": "citations per publication",
    "h_index": "h-index",
    "i10_index": "i10-index",
    "mean_team_size": "mean authors per work (coauthors_count)",
    "n_works_listed": "works listed in n.works",
    "n_distinct_journals": "distinct journals",
    "n_past_institutions": "past institutions",
    "cs_relevance": "cs_relevance",
    "n_topics": "OpenAlex topics",
    "n_fields": "OpenAlex fields spanned",
    "field_share": "share of topic count in main field",
}

GROUP_COLS = ["academic_age", "total_publications", "total_citations", "h_index",
              "mean_team_size", "solo_share"]


def group_table(df, by, min_n=1):
    g = df.groupby(by, observed=True, dropna=False)
    t = g.size().to_frame("n")
    t["%"] = t["n"] / len(df) * 100
    for c in GROUP_COLS:
        t[f"median {c}"] = g[c].median()
    return t[t["n"] >= min_n].sort_values("n", ascending=False)


def stage_analysis(paths, schema, args):
    log("Stage 4: loading cached data ...")
    parts = sorted(f for f in os.listdir(paths["nodes_dir"]) if f.endswith(".parquet"))
    df = pd.concat([pd.read_parquet(os.path.join(paths["nodes_dir"], f)) for f in parts], ignore_index=True)
    df = df.drop(columns=[c for c in GRAPH_COLS if c in df])
    df["cs_relevance"] = pd.to_numeric(df["cs_relevance"], errors="coerce")
    n_cs_missing = int((df["cs_relevance"] == -1).sum())
    df.loc[df["cs_relevance"] == -1, "cs_relevance"] = np.nan     # -1 = not computed
    types, quality = Counter(), Counter()
    for f in parts:
        with open(os.path.join(paths["nodes_dir"], f.replace(".parquet", ".json")), encoding="utf-8") as fh:
            j = json.load(fh)
        types.update(j["types"])
        quality.update(j["quality"])

    has_fields = os.path.exists(paths["openalex"]) and not args.skip_openalex
    if has_fields:
        recs = []
        with open(paths["openalex"], encoding="utf-8") as fh:
            for line in fh:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        oa = pd.DataFrame(recs).drop_duplicates("openalex_id", keep="last")   # latest fetch wins
        df = df.merge(oa.drop(columns=["field_counts"], errors="ignore"), on="openalex_id", how="left")
        df["oa_status"] = df["oa_status"].fillna("not_fetched")
        for c in ["field", "domain", "subfield", "primary_topic",
                  "primary_topic_field", "primary_topic_domain", "primary_topic_subfield"]:
            if c not in df:
                df[c] = np.nan
            df[c] = df[c].fillna("(unknown)")

    ref_year = int(df["last_year"].max())
    df["academic_age"] = ref_year - df["first_year"]
    df["career_span"] = df["last_year"] - df["first_year"]
    tp = pd.to_numeric(df["total_publications"], errors="coerce")
    df["solo_share"] = pd.to_numeric(df["solo_publications"], errors="coerce") / tp.where(tp > 0)
    df["citations_per_pub"] = pd.to_numeric(df["total_citations"], errors="coerce") / tp.where(tp > 0)
    df["works_coverage"] = df["n_works_listed"] / tp.where(tp > 0)
    df["age_bin"] = pd.cut(df["academic_age"], [-1, 4, 9, 14, 19, 29, 39, 200],
                           labels=["0-4", "5-9", "10-14", "15-19", "20-29", "30-39", "40+"])
    cs_ok = df["cs_relevance"].notna()
    df["cs_quartile"] = pd.Series(pd.NA, index=df.index, dtype="object")
    if cs_ok.sum() > 4:
        df.loc[cs_ok, "cs_quartile"] = pd.qcut(df.loc[cs_ok, "cs_relevance"], 4, duplicates="drop",
                                               labels=False).map(lambda q: f"Q{int(q) + 1}")

    df.drop(columns=["eid"]).to_parquet(paths["table"], index=False)
    log(f"Saved per-researcher table: {paths['table']}")

    # ------------------------------------------------------------------
    summary = {"generated_at": time.strftime("%Y-%m-%d %H:%M"), "n_researchers": len(df),
               "ref_year": ref_year, "schema": schema,
               "definitions": {
                   "academic_age": f"{ref_year} (latest valid year in data) - first publication year in n.works",
                   "career_span": "last - first publication year in n.works",
                   "partner columns": "removed -- graph edges of depth-2 researchers are truncated",
                   "cs_relevance": "-1 (not computed) set to missing",
                   "primary_topic_field/domain/subfield": "LEADING classification: field / domain / "
                            "subfield of the author's top OpenAlex topic (largest count), as given by OpenAlex",
                   "field/domain/subfield": "secondary: level with the largest summed count over the "
                            "author's top-5 OpenAlex topics",
                   "placeholder dates": f"'{PLACEHOLDER_DATE}' dates are ignored"}}
    rep = []

    def out(line=""):
        rep.append(line)

    def section(title):
        out("")
        out("=" * 100)
        out(title)
        out("=" * 100)

    def table(t, digits=1):
        out(t.round(digits).to_string())

    out(f"DESCRIPTIVE STATISTICS OF RESEARCHERS -- Neo4j graph ({NEO4J_URI}, db '{NEO4J_DATABASE}')")
    out(f"Generated {summary['generated_at']}" + (f"   [TEST RUN: first {args.limit:,} researchers]" if args.limit else ""))
    out(f"Researchers analysed: {len(df):,}")

    # 0. schema ----------------------------------------------------------
    section("0. GRAPH SCHEMA")
    out("Node labels: " + ", ".join(f"{k} ({v:,})" for k, v in schema["labels"].items()))
    out("Relationships: " + ", ".join(f"{k} ({v:,})" for k, v in schema["relationship_types"].items()))
    out("Node properties: " + ", ".join(schema["node_properties"]))
    out("Edge properties: " + ", ".join(schema["relationship_properties"]))
    out("Field-like node properties: " + (", ".join(schema["field_like_node_properties"]) or
                                          "NONE -> research field taken from OpenAlex"))
    out("Researchers by crawl depth: " + ", ".join(f"depth {k}: {v:,}" for k, v in schema["nodes_by_depth"].items()))

    # 1. numeric ---------------------------------------------------------
    section("1. NUMERIC VARIABLES (all researchers)")
    num = {k: describe(df[k]) for k in NUMERIC if k in df}
    summary["numeric"] = num
    t = pd.DataFrame(num).T[["n", "missing", "mean", "std", "min", "p10", "p25", "p50", "p75", "p90", "p99", "max"]]
    t.index = [f"{k:28s} {NUMERIC[k][:40]}" for k in t.index]
    table(t, 2)

    # 2. age -------------------------------------------------------------
    section(f"2. ACADEMIC AGE  (= {ref_year} - first publication year)")
    ages = counts_table(df["age_bin"].astype(object))
    table(ages)
    dec = counts_table((df["first_year"] // 10 * 10).astype("Int64").astype(str) + "s")
    dec = dec.sort_index()
    out("\nFirst publication year, by decade:")
    table(dec)
    summary["age"] = {"academic_age_bins": ages["n"].to_dict(),
                      "academic_age_hist": int_hist(df["academic_age"], 60),
                      "career_span_hist": int_hist(df["career_span"], 60),
                      "first_year_by_decade": dec["n"].to_dict()}

    # 3. partners: removed ------------------------------------------------
    section("3. NUMBER OF PARTNERS -- removed")
    out("Partner counts from the graph are not valid for depth-2 researchers (99% of nodes): the crawl")
    out("stored only their edges to depth 0/1 researchers. All partner columns were dropped.")

    # 4. fields ----------------------------------------------------------
    if has_fields:
        section("4. RESEARCH FIELD (OpenAlex)")
        st = counts_table(df["oa_status"])
        out("OpenAlex lookup status:")
        table(st)
        known = df[df["oa_status"] == "ok"]
        # Leading classification: the hierarchy of the author's top OpenAlex topic (taken directly
        # from OpenAlex). The summed-topics columns (field/domain/subfield) are secondary.
        PD, PF, PS = "primary_topic_domain", "primary_topic_field", "primary_topic_subfield"
        out(f"\nClassification = hierarchy of the author's top OpenAlex topic "
            f"(primary_topic_*), {len(known):,} researchers with topics.")
        out("\nDomain (primary_topic_domain):")
        dom = counts_table(known[PD])
        table(dom)
        out("\nField (primary_topic_field, 26 OpenAlex fields):")
        fld = counts_table(known[PF])
        table(fld)
        out("\nSubfield (primary_topic_subfield), top 40:")
        sub = counts_table(known[PS], top=40)
        table(sub)
        out("\nPrimary topic, top 30:")
        top = counts_table(known["primary_topic"], top=30)
        table(top)
        out("\nStatistics by field (primary_topic_field, medians):")
        gf = group_table(known, PF)
        table(gf, 2)
        out("\nStatistics by domain (primary_topic_domain, medians):")
        gd = group_table(known, PD)
        table(gd, 2)
        out("\nField x crawl depth (primary_topic_field, % of each depth):")
        fx = pd.crosstab(known[PF], known["depth"], normalize="columns") * 100
        table(fx)
        out("\nMean cs_relevance by field (primary_topic_field):")
        cf = known.groupby(PF)["cs_relevance"].agg(["mean", "median"]).sort_values("mean", ascending=False)
        table(cf)
        out("\n--- Secondary: classification by summed counts of the top-5 topics (field/domain) ---")
        agree = (known["field"] == known[PF]).mean() * 100
        agree_d = (known["domain"] == known[PD]).mean() * 100
        out(f"Agreement with primary_topic: field {agree:.1f}%, domain {agree_d:.1f}%")
        dom_sum = counts_table(known["domain"])
        table(dom_sum)
        fld_sum = counts_table(known["field"])
        table(fld_sum)
        summary["fields"] = {"classification": "primary_topic_* (hierarchy of the author's top OpenAlex topic)",
                             "status": st["n"].to_dict(), "domain": dom["n"].to_dict(),
                             "field": fld["n"].to_dict(), "subfield_top40": sub["n"].to_dict(),
                             "primary_topic_top30": top["n"].to_dict(),
                             "summed_topics_domain": dom_sum["n"].to_dict(),
                             "summed_topics_field": fld_sum["n"].to_dict(),
                             "field_equals_top_topic_field_pct": agree,
                             "domain_equals_top_topic_domain_pct": agree_d,
                             "by_field": gf.to_dict(orient="index"), "by_domain": gd.to_dict(orient="index"),
                             "field_by_depth_pct": fx.to_dict(), "cs_relevance_by_field": cf.to_dict(orient="index")}
    else:
        section("4. RESEARCH FIELD -- skipped (no OpenAlex data)")

    # 5. groups ----------------------------------------------------------
    section("5. STATISTICS BY GROUP (medians)")
    for by, label in [("depth", "crawl depth"), ("age_bin", "academic age"),
                      ("cs_quartile", "cs_relevance quartile")]:
        out(f"\nBy {label}:")
        g = group_table(df, by).sort_index()
        table(g, 2)
        summary.setdefault("groups", {})[by] = g.to_dict(orient="index")

    # 6. geography / institutions ---------------------------------------
    section("6. COUNTRIES AND INSTITUTIONS")
    ct = counts_table(df["country"], top=30)
    out("Country (top 30):")
    table(ct)
    it = counts_table(df["institution"], top=30)
    out("\nCurrent institution (top 30):")
    table(it)
    summary["countries_top30"] = ct["n"].to_dict()
    summary["n_countries"] = int(df["country"].replace("", np.nan).nunique())
    summary["institutions_top30"] = it["n"].to_dict()
    summary["n_institutions"] = int(df["institution"].replace("", np.nan).nunique())
    out(f"\nDistinct countries: {summary['n_countries']:,}; distinct institutions: {summary['n_institutions']:,}")

    # 7. works -----------------------------------------------------------
    section("7. PUBLICATIONS IN n.works")
    wt = pd.Series(types).sort_values(ascending=False)
    wt = pd.DataFrame({"n": wt, "%": wt / wt.sum() * 100})
    out("Work types:")
    table(wt)
    summary["work_types"] = wt["n"].to_dict()

    # 8. edges -----------------------------------------------------------
    if os.path.exists(paths["edges"]):
        section(f"8. EDGES ({REL})")
        e = pd.read_parquet(paths["edges"])
        ed = {"shared_works_count": describe(e["shared_works_count"]),
              "fractional_weight": describe(e["fractional_weight"])}
        t = pd.DataFrame(ed).T[["n", "missing", "mean", "std", "min", "p25", "p50", "p75", "p90", "p99", "max"]]
        table(t, 3)
        out("\nJoint works per edge:")
        sw = counts_table(pd.cut(e["shared_works_count"].astype("float"), [0, 1, 2, 3, 5, 10, 20, 50, 1e9],
                                 labels=["1", "2", "3", "4-5", "6-10", "11-20", "21-50", "50+"]).astype(object))
        table(sw)
        summary["edges"] = {"n_edges": len(e), "describe": ed, "shared_works_bins": sw["n"].to_dict()}

    # 9. correlations ----------------------------------------------------
    section("9. SPEARMAN CORRELATIONS")
    cc = [c for c in ["academic_age", "total_publications", "total_citations",
                      "h_index", "solo_share", "mean_team_size", "n_past_institutions", "cs_relevance",
                      "n_fields"] if c in df]
    corr = df[cc].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    table(corr, 2)
    summary["spearman"] = corr.to_dict()

    # 10. data quality ---------------------------------------------------
    section("10. DATA QUALITY")
    q = dict(quality)
    q.update({"cs_relevance_minus1_set_missing": n_cs_missing,
              "cs_relevance_above_100": int((df["cs_relevance"] > 100).sum()),
              "researchers_without_works": int((df["n_works_listed"] == 0).sum()),
              "researchers_without_valid_year": int(df["first_year"].isna().sum()),
              "researchers_missing_openalex_id": int(df["openalex_id"].isna().sum()),
              "works_coverage_median(listed/total_publications)": float(df["works_coverage"].median()),
              "researchers_with_works_listed_lt_total_pubs": int((df["works_coverage"] < 1).sum())})
    for k, v in q.items():
        out(f"  {k:55s} {v:,.3f}" if isinstance(v, float) else f"  {k:55s} {v:,}")
    out("  NOTE: when n.works holds fewer works than total_publications, age/team-size measures are based")
    out("        on the listed works only.")
    summary["data_quality"] = q

    with open(paths["report"], "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    with open(paths["summary"], "w", encoding="utf-8") as f:
        json.dump(jsonable(summary), f, ensure_ascii=False, indent=2)
    print("\n".join(rep[:60]))
    log(f"Saved report:  {paths['report']}")
    log(f"Saved summary: {paths['summary']}")


# ======================================================================
def main():
    args = parse_args()
    out_dir = OUT_DIR + (f"_test{args.limit}" if args.limit else "")
    cache = os.path.join(out_dir, "cache")
    os.makedirs(cache, exist_ok=True)
    paths = {"schema": os.path.join(cache, "schema.json"),
             "eids": os.path.join(cache, "element_ids.parquet"),
             "nodes_dir": os.path.join(cache, "nodes"),
             "nodes_done": os.path.join(cache, "nodes", "DONE"),
             "edges": os.path.join(cache, "edges.parquet"),
             "openalex": os.path.join(cache, "openalex_fields.jsonl"),
             "oa_ids": os.path.join(cache, "openalex_ids.parquet"),
             "table": os.path.join(out_dir, "researchers_table.parquet"),
             "report": os.path.join(out_dir, "report.txt"),
             "summary": os.path.join(out_dir, "summary.json")}

    driver = get_driver()
    if args.openalex_only:
        ids = openalex_ids_from_neo4j(driver, paths, args.limit)
        driver.close()
        stage_openalex(paths, args, ids)
        log("OpenAlex stage done. Run the script without flags to build the report with fields.")
        return
    schema = stage_schema(driver, paths)
    if schema["field_like_node_properties"]:
        log(f"Field-like properties found in the graph: {schema['field_like_node_properties']} "
            f"(listed in the report; field still taken from OpenAlex)")
    stage_neo4j_nodes(driver, paths, args.limit)
    if not args.skip_edges:
        stage_neo4j_edges(driver, paths, args.limit)
    driver.close()
    if not args.skip_openalex:
        stage_openalex(paths, args)
    stage_analysis(paths, schema, args)


if __name__ == "__main__":
    main()
