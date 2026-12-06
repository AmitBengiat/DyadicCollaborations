#!/usr/bin/env python3
r"""
Stage1_link_truth.py
====================
Links the known mentor-mentee pairs of the MENTORSHIP dataset (Ke et al. 2022;
Academic Family Tree matched to MAG) to the dyads of our OpenAlex network, so
that TPFG can be validated against them (Advisor_TPFG.py --truth).

HOW A PAIR IS LINKED
  1. The joint papers of the mentor and the mentee in MENTORSHIP are the MAG
     papers that both of them authored (authorship.csv.gz).
  2. These papers are found among the joint works stored on the edges of our
     Neo4j graph (shared_works_json), by OpenAlex work number = MAG paper id
     (works that OpenAlex took over from MAG kept their MAG number) or, if
     that fails, by DOI (paper.csv.gz).
  3. Every edge of our graph that holds one of these works is a candidate
     dyad. It is accepted only if the last names of BOTH researchers match the
     mentor's and the mentee's (accents, case and punctuation ignored), in the
     right direction. If several dyads qualify, the one sharing the most of the
     pair's joint papers is kept (ties are flagged).

CHECKS
  - node_index.csv: if several copies exist they are compared; a sample of the
    clustered dyads is mapped to Neo4j and every mapped pair must be an edge.
  - The share of MENTORSHIP joint papers found in our graph by MAG number and
    by DOI is reported, so the MAG-number assumption is tested, not assumed.

INPUTS (found automatically under the project folder)
  truth_mentorship/   the four files downloaded by Stage0_inspect_truth.py
  node_index.csv      node_idx <-> Neo4j element id
  dyad_cluster_assignments_min5_age15_Wcorr.csv   (for coverage by cluster)
  Neo4j must be running.

OUTPUT (truth_linked/ next to this script)
  link_report.txt         <- paste this into the chat
  truth_pairs_linked.csv  one row per linked pair, with AFT fields
  truth_for_tpfg.csv      advisee, advisor (node_idx) -> Advisor_TPFG.py --truth
  cache/                  Neo4j exports (reused on the next run)

REQUIREMENTS: numpy, pandas, pyarrow, neo4j
"""

import glob
import hashlib
import os
import re
import time
import unicodedata

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT_OVERRIDE = r""
PROJECT_MARKERS = ("Clastring_latest_version", "Analysis_results")
TRUTH_DIR = os.path.join(SCRIPT_DIR, "truth_mentorship")
OUT_DIR = os.path.join(SCRIPT_DIR, "truth_linked")
CACHE = os.path.join(OUT_DIR, "cache")

NODE_INDEX = r""          # empty = search; prefers the copy under Clastring_latest_version
CLUSTERS = r""            # empty = search for CLUSTER_FILE
CLUSTER_FILE = "dyad_cluster_assignments_min5_age15_Wcorr.csv"

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")
FETCH = 20_000
PART_ROWS = 2_000_000
N_CHECK = 500

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules", "cache"}
RE_W = re.compile(r'"id"\s*:\s*"https://openalex\.org/W(\d+)"')
RE_DOI = re.compile(r'"doi"\s*:\s*"(?:https?://doi\.org/)?([^"]+)"', re.I)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
REP = []


def log(*lines):
    for line in lines:
        print(line, flush=True)
        REP.append(str(line))


def header(t):
    log("", "=" * 78, t, "=" * 78)


def project_root():
    if PROJECT_ROOT_OVERRIDE:
        return PROJECT_ROOT_OVERRIDE
    d = SCRIPT_DIR
    while True:
        if any(os.path.isdir(os.path.join(d, m)) for m in PROJECT_MARKERS):
            return d
        p = os.path.dirname(d)
        if p == d:
            return os.path.dirname(SCRIPT_DIR)
        d = p


def find_files(root, name):
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if name in filenames:
            hits.append(os.path.join(dirpath, name))
    return hits


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------
# Names
# ----------------------------------------------------------------------
def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def last_ok(aft_last, oa_name):
    """AFT last name matches the OpenAlex display name (last token, or contained)."""
    a, o = norm(aft_last), norm(oa_name)
    if not a or not o:
        return False
    toks = o.split()
    if a.replace(" ", "") == toks[-1]:
        return True
    return (" " + a + " ") in (" " + o + " ")        # compound / reordered names


def initial_ok(aft_first, oa_name):
    a, o = norm(aft_first), norm(oa_name)
    return bool(a) and bool(o) and a[0] == o[0]


# ----------------------------------------------------------------------
# Neo4j exports (cached)
# ----------------------------------------------------------------------
def driver():
    from neo4j import GraphDatabase
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def export_nodes(drv, node_index):
    path = os.path.join(CACHE, "nodes.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    log("exporting researcher names from Neo4j ...")
    rows = []
    with drv.session(database=NEO4J_DATABASE, fetch_size=FETCH) as s:
        for r in s.run("MATCH (n:Researcher) RETURN elementId(n) AS eid, n.id AS oa, n.name AS name"):
            rows.append((r["eid"], r["oa"], r["name"]))
    nodes = pd.DataFrame(rows, columns=["element_id", "oa_id", "name"])
    nodes = node_index.merge(nodes, on="element_id", how="left")
    nodes.to_parquet(path, index=False)
    log(f"  {len(nodes):,} nodes; without a Neo4j match: {nodes.oa_id.isna().sum():,}")
    return nodes


def export_edge_works(drv, eid2idx):
    parts = sorted(glob.glob(os.path.join(CACHE, "edge_works_*.parquet")))
    done = os.path.join(CACHE, "edge_works.DONE")
    if parts and os.path.exists(done):
        return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    for p in parts:
        os.remove(p)
    log("exporting the joint works of every edge from Neo4j (once; takes a while) ...")
    t0 = time.time()
    buf_a, buf_b, buf_w, buf_d = [], [], [], []
    n_edges = n_part = 0
    q = ("MATCH (a:Researcher)-[e:COLLABORATED_WITH]->(b:Researcher) "
         "RETURN elementId(a) AS a, elementId(b) AS b, e.shared_works_json AS w")

    def flush():
        nonlocal n_part, buf_a, buf_b, buf_w, buf_d
        if not buf_a:
            return
        pd.DataFrame({"a": np.array(buf_a, np.int64), "b": np.array(buf_b, np.int64),
                      "work": np.array(buf_w, np.int64), "doi": buf_d}).to_parquet(
            os.path.join(CACHE, f"edge_works_{n_part:03d}.parquet"), index=False)
        n_part += 1
        buf_a, buf_b, buf_w, buf_d = [], [], [], []

    with drv.session(database=NEO4J_DATABASE, fetch_size=FETCH) as s:
        for r in s.run(q):
            n_edges += 1
            ia, ib = eid2idx.get(r["a"]), eid2idx.get(r["b"])
            if ia is None or ib is None or not r["w"]:
                continue
            lo, hi = (ia, ib) if ia < ib else (ib, ia)
            for item in r["w"]:
                m = RE_W.search(item)
                if not m:
                    continue
                d = RE_DOI.search(item)
                buf_a.append(lo); buf_b.append(hi); buf_w.append(int(m.group(1)))
                buf_d.append(d.group(1).lower() if d else None)
            if len(buf_a) >= PART_ROWS:
                flush()
            if n_edges % 500_000 == 0:
                print(f"  {n_edges:,} edges  [{(time.time() - t0) / 60:.0f} min]", flush=True)
    flush()
    open(done, "w").close()
    log(f"  {n_edges:,} edges exported in {(time.time() - t0) / 60:.0f} min")
    parts = sorted(glob.glob(os.path.join(CACHE, "edge_works_*.parquet")))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def check_mapping(drv, node_index, clusters):
    """Every sampled clustered dyad, mapped through node_index, must be an edge in Neo4j."""
    if clusters is None:
        log("(no cluster file: mapping check skipped)")
        return
    s_ = clusters.sample(min(N_CHECK, len(clusters)), random_state=0)
    e = node_index.set_index("node_idx").element_id
    pairs = [[e.get(int(a)), e.get(int(b))] for a, b in zip(s_.a_idx, s_.b_idx)]
    pairs = [p for p in pairs if p[0] and p[1]]
    q = ("UNWIND $pairs AS p MATCH (a) WHERE elementId(a) = p[0] "
         "MATCH (b) WHERE elementId(b) = p[1] "
         "RETURN count { (a)-[:COLLABORATED_WITH]-(b) } > 0 AS ok")
    with drv.session(database=NEO4J_DATABASE) as s:
        ok = [r["ok"] for r in s.run(q, pairs=pairs)]
    share = np.mean(ok) if ok else 0
    log(f"mapping check: {sum(ok)}/{len(ok)} sampled clustered dyads are edges in Neo4j "
        f"({100 * share:.1f}%) -> {'OK' if share > 0.99 else 'MISMATCH'}")
    if share <= 0.99:
        raise SystemExit("node_index.csv does not match the dyads of the clustering. "
                         "Set NODE_INDEX to the copy that belongs to the run, and send this output.")


# ----------------------------------------------------------------------
# Linking (pure pandas; tested on synthetic data)
# ----------------------------------------------------------------------
def link(ment, res, auth, paper, nodes, ew):
    """Return (linked DataFrame, step counts)."""
    steps = {"AFT pairs": len(ment)}
    our_works = pd.Index(pd.unique(ew.work))
    # AFT papers -> our work numbers, by MAG number, else by DOI
    auth = auth[auth.PID.isin(pd.unique(np.r_[ment.MenteeID.values, ment.MentorID.values]))]
    ap = pd.DataFrame({"MAGPaperID": pd.unique(auth.MAGPaperID)})
    ap["work"] = np.where(ap.MAGPaperID.isin(our_works), ap.MAGPaperID, -1).astype(np.int64)
    by_mag = int((ap.work >= 0).sum())
    doi_map = (ew.dropna(subset=["doi"]).drop_duplicates("doi").set_index("doi").work)
    if len(doi_map) and paper is not None:
        ap = ap.merge(paper[["MAGPaperID", "DOI"]], on="MAGPaperID", how="left")
        need = (ap.work < 0) & ap.DOI.notna()
        ap.loc[need, "work"] = ap.loc[need, "DOI"].str.lower().map(doi_map).fillna(-1).astype(np.int64)
    by_doi = int((ap.work >= 0).sum()) - by_mag
    steps["AFT papers of these researchers"] = len(ap)
    steps["  found in our graph by MAG number"] = by_mag
    steps["  found in our graph by DOI only"] = by_doi
    ap = ap[ap.work >= 0][["MAGPaperID", "work"]]
    auth = auth.merge(ap, on="MAGPaperID")[["PID", "work"]].drop_duplicates()

    # joint works of every pair that are in our graph
    m = ment[["CID", "MenteeID", "MentorID"]]
    x = m.merge(auth.rename(columns={"PID": "MenteeID"}), on="MenteeID")
    x = x.merge(auth.rename(columns={"PID": "MentorID"}), on=["MentorID", "work"])
    x = x[["CID", "work"]].drop_duplicates()
    steps["pairs with a joint paper in our graph"] = x.CID.nunique()

    # candidate dyads: edges holding one of these works
    c = x.merge(ew[["a", "b", "work"]].drop_duplicates(), on="work")
    c = c.groupby(["CID", "a", "b"]).size().rename("n_shared").reset_index()

    # names, both orientations
    nm = nodes.set_index("node_idx").name
    rr = res.set_index("PID")
    c = c.merge(ment[["CID", "MenteeID", "MentorID"]], on="CID")
    c["name_a"] = c.a.map(nm)
    c["name_b"] = c.b.map(nm)
    for who in ("Mentee", "Mentor"):
        c[f"{who}_last"] = c[f"{who}ID"].map(rr.LastName)
        c[f"{who}_first"] = c[f"{who}ID"].map(rr.FirstName)
    f = np.vectorize(last_ok, otypes=[bool])
    g = np.vectorize(initial_ok, otypes=[bool])
    o1 = f(c.Mentee_last, c.name_a) & f(c.Mentor_last, c.name_b)      # a = mentee
    o2 = f(c.Mentee_last, c.name_b) & f(c.Mentor_last, c.name_a)      # b = mentee
    i1 = o1 & g(c.Mentee_first, c.name_a) & g(c.Mentor_first, c.name_b)
    i2 = o2 & g(c.Mentee_first, c.name_b) & g(c.Mentor_first, c.name_a)
    # both directions fit the last names (e.g. two Smiths): let the initials decide
    use1 = o1 & (~o2 | i1 | ~i2)
    use2 = o2 & ~use1
    c["advisee"] = np.where(use1, c.a, np.where(use2, c.b, -1))
    c["advisor"] = np.where(use1, c.b, np.where(use2, c.a, -1))
    c["initials_ok"] = np.where(use1, i1, i2)
    c["direction_unsure"] = o1 & o2 & (i1 == i2)
    c = c[c.advisee >= 0].copy()
    steps["pairs with a name-matched dyad"] = c.CID.nunique()

    # best dyad per pair: most shared works, then initials
    c = c.sort_values(["CID", "n_shared", "initials_ok"], ascending=[True, False, False])
    top = c.groupby("CID").head(2)
    tie = top.groupby("CID").apply(
        lambda d: len(d) == 2 and d.n_shared.iloc[0] == d.n_shared.iloc[1]
        and d.initials_ok.iloc[0] == d.initials_ok.iloc[1])
    best = c.groupby("CID").head(1).copy()
    best["ambiguous"] = best.CID.map(tie).fillna(False).astype(bool) | best.direction_unsure
    best = best.merge(ment, on=["CID", "MenteeID", "MentorID"], how="left")
    steps["linked pairs"] = len(best)
    steps["  of which ambiguous (tie)"] = int(best.ambiguous.sum())
    return best, steps


# ----------------------------------------------------------------------
def main():
    os.makedirs(CACHE, exist_ok=True)
    T0 = time.time()
    root = project_root()
    header("Linking MENTORSHIP (Ke et al. 2022) to our OpenAlex network")
    log(f"project root: {root}")

    # ---- node_index ----
    if NODE_INDEX:
        ni_path = NODE_INDEX
    else:
        hits = find_files(root, "node_index.csv")
        if not hits:
            raise SystemExit("node_index.csv not found; set NODE_INDEX.")
        log("node_index.csv copies:", *[f"  {h}  ({os.path.getsize(h):,} bytes, md5 {md5(h)[:10]})"
                                         for h in hits])
        pref = [h for h in hits if "Clastring_latest_version" in h]
        ni_path = (pref or hits)[0]
        if len({md5(h) for h in hits}) > 1:
            log("  WARNING: the copies differ; using the one under Clastring_latest_version. "
                "The mapping check below decides whether it is the right one.")
    log(f"using node_index: {ni_path}")
    node_index = pd.read_csv(ni_path)
    eid2idx = dict(zip(node_index.element_id, node_index.node_idx.astype(np.int64)))

    # ---- clusters (coverage + mapping check) ----
    cl_path = CLUSTERS or next(iter(find_files(root, CLUSTER_FILE)), None)
    clusters = None
    if cl_path:
        clusters = pd.read_csv(cl_path, usecols=["a_idx", "b_idx", "cluster"])
        a, b = clusters.a_idx.values, clusters.b_idx.values
        clusters["a_idx"], clusters["b_idx"] = np.minimum(a, b), np.maximum(a, b)
        sizes = clusters.cluster.value_counts()
        names = {sizes.index[0]: "LS", sizes.index[1]: "MR", sizes.index[2]: "HD"}
        clusters["cluster"] = clusters.cluster.map(names)
        log(f"clusters: {cl_path}  (named by size: {names})")

    drv = driver()
    check_mapping(drv, node_index, clusters)
    nodes = export_nodes(drv, node_index)
    ew = export_edge_works(drv, eid2idx)
    drv.close()
    log(f"joint-work rows in our graph: {len(ew):,}; distinct works: {ew.work.nunique():,}; "
        f"with a DOI: {ew.doi.notna().mean() * 100:.1f}%")

    # ---- MENTORSHIP ----
    header("MENTORSHIP files")
    rd = lambda n, **k: pd.read_csv(os.path.join(TRUTH_DIR, n), **k)
    ment = rd("mentorship.csv.gz")
    res = rd("researcher.csv.gz", usecols=["PID", "FirstName", "LastName", "ResearchArea"])
    auth = rd("authorship.csv.gz", dtype={"PID": np.int64, "MAGPaperID": np.int64})
    paper = rd("paper.csv.gz", usecols=["MAGPaperID", "DOI"]) if ew.doi.notna().any() else None
    log(f"pairs {len(ment):,}; researchers {len(res):,}; authorships {len(auth):,}")
    log("MentorshipType counts:", ment.MentorshipType.value_counts().sort_index().to_string())

    header("Linking")
    best, steps = link(ment, res, auth, paper, nodes, ew)
    for k, v in steps.items():
        log(f"  {k:<42s} {v:>12,}")

    # ---- coverage ----
    header("Coverage")
    best["a"], best["b"] = np.minimum(best.advisee, best.advisor), np.maximum(best.advisee, best.advisor)
    log("linked pairs by MentorshipType:", best.MentorshipType.value_counts().sort_index().to_string())
    area = best.MenteeID.map(res.set_index("PID").ResearchArea).fillna("").str.split(",").str[0]
    log("linked pairs by the mentee's first research area (top 15):",
        area.value_counts().head(15).to_string())
    if clusters is not None:
        cov = clusters.merge(best[["a", "b"]].drop_duplicates().assign(known=True),
                             left_on=["a_idx", "b_idx"], right_on=["a", "b"], how="left")
        cov["known"] = cov.known.fillna(False).astype(bool)
        t = cov.groupby("cluster").known.agg(["size", "sum", "mean"])
        t.columns = ["dyads", "known advisor pairs", "share"]
        t["share"] = (100 * t.share).round(2)
        log("tau = 5 dyads with a known advisor-advisee link, by cluster:",
            t.reindex(["LS", "MR", "HD"]).to_string())

    # ---- save ----
    keep = ["CID", "MenteeID", "MentorID", "MentorshipType", "StartYear", "StopYear",
            "advisee", "advisor", "name_a", "name_b", "n_shared", "initials_ok",
            "direction_unsure", "ambiguous"]
    best[[c for c in keep if c in best.columns]].to_csv(
        os.path.join(OUT_DIR, "truth_pairs_linked.csv"), index=False)
    tp = best[~best.ambiguous][["advisee", "advisor"]].drop_duplicates()
    tp.to_csv(os.path.join(OUT_DIR, "truth_for_tpfg.csv"), index=False)
    log("", f"saved {len(tp):,} unambiguous pairs to truth_for_tpfg.csv  "
            f"[{(time.time() - T0) / 60:.0f} min]")
    with open(os.path.join(OUT_DIR, "link_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(REP) + "\n")


if __name__ == "__main__":
    main()