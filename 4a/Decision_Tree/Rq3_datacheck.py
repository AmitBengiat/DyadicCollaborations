#!/usr/bin/env python3
"""
Paper 4a -- RQ3 DATA CHECK (before the decision-tree script).

Checks, on a sample of the 145,604 no-advisor dyads (tau = 5), whether the
partners' characteristics before the collaboration (up to t0 - 1) can be
computed reliably from the data:

  1. the sample: dyads, clusters, unique researchers, formation-year cohorts
     (for the percentiles relative to peers of the same period);
  2. Neo4j: the n.works property of each researcher -- parsing, dates, types,
     duplicates (same id; same normalized title, e.g. a preprint and its
     published version), solo works, coauthors_count;
  3. per dyad, at t0 - 1: publications (raw and de-duplicated), academic age,
     newcomers, ties between the partners, the corrected output W
     (node_events_final) against the record, and whether the joint work at t0
     appears in each partner's record;
  4. distinct collaborators: available only from the network's edges, so they
     are incomplete for depth-2 researchers -- how incomplete, by depth;
  5. the time a full fetch from Neo4j would take.

Nothing here is used in the paper; it decides how the features are built.
Neo4j must be running. Put this file in the 4a folder and press Run.
Takes about 5-10 minutes.

Output (folder rq3_datacheck/ next to this script):
  rq3_datacheck_report.txt   <- send this
"""

import os
import re
import json
import time

import numpy as np
import pandas as pd

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))


def _project_root(start):
    """Walk up from the script folder to the project folder (the one holding Analysis_results or .venv)."""
    d = start
    while True:
        if any(os.path.isdir(os.path.join(d, m)) for m in ("Analysis_results", ".venv", "Clastring_latest_version")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return os.path.dirname(start)
        d = parent


PROJECT_ROOT = _project_root(SCRIPT_DIR)
OUT_DIR      = os.path.join(SCRIPT_DIR, "rq3_datacheck")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

# Leave empty to search the project
ASSIGN_CSV        = r""   # noadvisor_sweep_age15_Wcorr\min05\dyad_cluster_assignments.csv
RUN_ASSIGN        = r""   # dyad_cluster_assignments_min5_age15_Wcorr.csv (first_year)
EVENTS_DIR        = r""   # dyad_events folder with node_index.csv and dyad_events\
NODE_EVENTS_FINAL = r""   # node_events_final
SUMMARY_DIR       = r""   # node_summary_corrected (depth)
CS_CACHE          = r""   # cs_relevance_nodes.csv

SAMPLE_PER_CLUSTER = {"LS": 400, "MR": 300, "HD": 300}   # dyads in the sample
RANDOM_STATE = 42
BATCH = 500
MIN_TITLE_LEN = 15          # as in the completeness check (Appendix A)
COHORT_MIN = 500            # partner-instances needed for a one-year cohort

GROUPS = ["LS", "MR", "HD"]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules",
             "node_events", "node_events_corrected", "node_summary_corrected", "node_events_final"}
REP = []


def log(*lines):
    for line in lines:
        print(line, flush=True)
        REP.append(str(line))


def header(t):
    log("", "=" * 90, t, "=" * 90)


# ----------------------------------------------------------------------
# Locating inputs
# ----------------------------------------------------------------------
def find_file(name, must_contain=None):
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if name in filenames and (must_contain is None or must_contain in dirpath):
            hits.append(os.path.join(dirpath, name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {PROJECT_ROOT}; set its path at the top.")
    return sorted(hits, key=os.path.getmtime, reverse=True)[0]


def find_dir(name, must_have=None):
    hits = []
    for dirpath, dirnames, _ in os.walk(PROJECT_ROOT):
        if os.path.basename(dirpath) == name and (must_have is None
                                                  or os.path.exists(os.path.join(dirpath, must_have))):
            hits.append(dirpath)
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d == name or (d not in SKIP_DIRS and not d.startswith("run_"))]
    if not hits:
        raise FileNotFoundError(f"folder {name} not found under {PROJECT_ROOT}; set it at the top.")
    return sorted(hits, key=os.path.getmtime, reverse=True)[0]


def key(a, b):
    a, b = int(a), int(b)
    return (a, b) if a < b else (b, a)


# ----------------------------------------------------------------------
# Parsing n.works (as in Dyad_population_figures_Wcorr_noadvisor.py)
# ----------------------------------------------------------------------
PARSE_FALLBACK = [0]


def parse_works(raw):
    if raw is None:
        return []
    if isinstance(raw, list):
        items = []
        for el in raw:
            if isinstance(el, dict):
                items.append(el)
            elif isinstance(el, str) and el.strip():
                items.extend(_parse_one(el))
        return items
    return _parse_one(str(raw))


def _parse_one(raw):
    c = raw.strip()
    if not c:
        return []
    if not c.startswith("["):
        c = "[" + c + "]"
    try:
        parsed = json.loads(c)
        return parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        PARSE_FALLBACK[0] += 1
        return [{"publication_date": f"{y}-01-01"}
                for y in re.findall(r'"publication_date":\s*"(\d{4})-\d{2}-\d{2}"', raw)]


def norm_title(t):
    t = re.sub(r"[^a-z0-9]", "", str(t or "").lower())
    return t if len(t) >= MIN_TITLE_LEN else None


def works_table(eid, works):
    rows = []
    for w in works:
        if not isinstance(w, dict):
            continue
        d = w.get("publication_date")
        m = re.match(r"(\d{4})", str(d)) if d else None
        rows.append({"eid": eid, "wid": w.get("id"), "title": norm_title(w.get("title")),
                     "year": int(m.group(1)) if m else np.nan, "type": w.get("type"),
                     "is_solo": w.get("is_solo"), "n_coauthors": w.get("coauthors_count")})
    return rows


def dedup(df):
    """One row per work: same OpenAlex id, then same normalized title (earliest year kept)."""
    df = df.sort_values("year")
    df = df.drop_duplicates(["eid", "wid"])
    with_t = df[df["title"].notna()].drop_duplicates(["eid", "title"])
    return pd.concat([with_t, df[df["title"].isna()]])


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)
    try:
        header("1. THE SAMPLE")
        log(f"project root: {PROJECT_ROOT}")
        apath = ASSIGN_CSV or find_file("dyad_cluster_assignments.csv",
                                        must_contain=os.path.join("noadvisor_sweep_age15_Wcorr", "min05"))
        rpath = RUN_ASSIGN or find_file("dyad_cluster_assignments_min5_age15_Wcorr.csv")
        events_dir = EVENTS_DIR or find_dir("dyad_events", must_have="node_index.csv")
        log(f"assignments: {apath}", f"first years: {rpath}", f"events:      {events_dir}")

        asg = pd.read_csv(apath)
        name_col = "cluster_name" if "cluster_name" in asg.columns else "cluster"
        asg["k"] = [key(a, b) for a, b in zip(asg.a_idx, asg.b_idx)]
        fy = pd.read_csv(rpath, usecols=["a_idx", "b_idx", "first_year"])
        fy_map = {key(a, b): int(y) for a, b, y in zip(fy.a_idx, fy.b_idx, fy.first_year)}
        asg["t0"] = asg["k"].map(fy_map)
        if asg["t0"].isna().any():
            log(f"WARNING: {int(asg['t0'].isna().sum()):,} dyads without first_year")
        asg["u"] = [k[0] for k in asg["k"]]
        asg["v"] = [k[1] for k in asg["k"]]
        if asg[name_col].dtype != object:
            log(f"NOTE: column '{name_col}' is numeric -- clusters named by order of the codes, check below")
        asg["cl"] = asg[name_col].astype(str)
        log(f"dyads: {len(asg):,}; cluster column: {name_col}",
            "cluster shares (%): " + ", ".join(f"{c} {v:.1f}" for c, v in
                                              (asg['cl'].value_counts(normalize=True) * 100).items()))
        nodes_all = pd.unique(np.concatenate([asg["u"].to_numpy(), asg["v"].to_numpy()]))
        log(f"unique researchers in the sample: {len(nodes_all):,}")
        per_node = pd.Series(np.concatenate([asg["u"], asg["v"]])).value_counts()
        log(f"dyads per researcher: median {per_node.median():.0f}, p90 {per_node.quantile(.9):.0f}, "
            f"max {per_node.max():,}; researchers in >= 10 dyads: {(per_node >= 10).sum():,}")

        coh = asg["t0"].value_counts().sort_index() * 2
        small = coh[coh < COHORT_MIN]
        log(f"formation years: {int(asg['t0'].min())}-{int(asg['t0'].max())}; partner-instances per year: "
            f"median {coh.median():,.0f}; years with fewer than {COHORT_MIN}: {len(small)} "
            f"(up to {int(small.index.max()) if len(small) else '-'}; {int(small.sum()):,} instances)")
        log("partner-instances by decade: " + ", ".join(
            f"{d}s {n:,}" for d, n in (asg.assign(d=asg['t0'] // 10 * 10).groupby('d').size() * 2).items()))

        ni = pd.read_csv(os.path.join(events_dir, "node_index.csv"), usecols=["node_idx", "element_id"])
        eid_of = dict(zip(ni["node_idx"].astype("int64"), ni["element_id"]))
        miss = sum(n not in eid_of for n in nodes_all)
        log(f"researchers without an element_id in node_index.csv: {miss:,}")

        depth = None
        try:
            sdir = SUMMARY_DIR or find_dir("node_summary_corrected")
            dd = pd.read_parquet(sdir, columns=["node_idx", "depth"])
            depth = dict(zip(dd["node_idx"].astype("int64"), dd["depth"].astype(int)))
            dpairs = pd.Series([f"{min(depth.get(a, -1), depth.get(b, -1))}-{max(depth.get(a, -1), depth.get(b, -1))}"
                                for a, b in zip(asg.u, asg.v)]).value_counts()
            log("depth pairs (min-max): " + ", ".join(f"{k} {v:,}" for k, v in dpairs.items()))
        except FileNotFoundError as e:
            log(f"depth not loaded: {e}")
        try:
            cs = pd.read_csv(CS_CACHE or find_file("cs_relevance_nodes.csv"))
            cs = dict(zip(cs["node_idx"].astype("int64"), cs["cs"]))
            log(f"CS relevance missing for {np.mean([n not in cs for n in nodes_all]) * 100:.2f}% of researchers")
        except FileNotFoundError as e:
            log(f"CS relevance not loaded: {e}")

        # ---- stratified dyad sample ----
        parts = []
        for c, n in SAMPLE_PER_CLUSTER.items():
            s = asg[asg["cl"] == c]
            if len(s):
                parts.append(s.sample(min(n, len(s)), random_state=RANDOM_STATE))
        samp = pd.concat(parts).reset_index(drop=True)
        snodes = pd.unique(np.concatenate([samp["u"].to_numpy(), samp["v"].to_numpy()]))
        log(f"\ncheck sample: {len(samp):,} dyads ({', '.join(f'{c} {n}' for c, n in samp['cl'].value_counts().items())}), "
            f"{len(snodes):,} researchers")

        # ==================== 2. Neo4j ====================
        header("2. NEO4J: n.works OF THE SAMPLE RESEARCHERS")
        from neo4j import GraphDatabase
        log(f"connecting to {NEO4J_URI} as {NEO4J_USER} (database {NEO4J_DATABASE}) ...")
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        ids = [eid_of[n] for n in snodes if n in eid_of]
        props, rows = {}, []
        t0 = time.time()
        with driver.session(database=NEO4J_DATABASE) as s:
            for i in range(0, len(ids), BATCH):
                res = s.run("MATCH (n) WHERE elementId(n) IN $ids RETURN elementId(n) AS eid, n.works AS works, "
                            "n.depth AS depth, n.cs_relevance AS cs, n.total_publications AS tp, "
                            "n.collaborative_publications AS cp, n.solo_publications AS sp", ids=ids[i:i + BATCH])
                for r in res:
                    props[r["eid"]] = {"depth": r["depth"], "cs": r["cs"], "tp": r["tp"], "cp": r["cp"], "sp": r["sp"]}
                    rows.extend(works_table(r["eid"], parse_works(r["works"])))
        driver.close()
        dt = time.time() - t0
        log(f"fetched {len(props):,} of {len(ids):,} researchers in {dt:.0f}s; "
            f"estimated time for all {len(nodes_all):,}: {dt / max(len(props), 1) * len(nodes_all) / 60:.0f} min")
        log(f"works parsed: {len(rows):,}; records parsed with the regex fallback (broken JSON): {PARSE_FALLBACK[0]:,}")
        W = pd.DataFrame(rows)
        node_of = {v: k for k, v in eid_of.items()}
        W["node"] = W["eid"].map(node_of)

        log(f"works without a valid year: {W['year'].isna().mean() * 100:.2f}%; "
            f"year range {int(W['year'].min())}-{int(W['year'].max())}")
        log("types (%): " + ", ".join(f"{k} {v:.1f}" for k, v in (W["type"].value_counts(normalize=True) * 100).head(8).items()))
        log(f"is_solo: True {np.mean(W['is_solo'] == True) * 100:.1f}%, False {np.mean(W['is_solo'] == False) * 100:.1f}%, "
            f"missing {W['is_solo'].isna().mean() * 100:.1f}%")
        nc = pd.to_numeric(W["n_coauthors"], errors="coerce")
        log(f"coauthors_count: missing {nc.isna().mean() * 100:.1f}%; median {nc.median():.0f}, p90 {nc.quantile(.9):.0f}, "
            f"max {nc.max():.0f}")
        log(f"titles shorter than {MIN_TITLE_LEN} characters after normalization (no title matching): "
            f"{W['title'].isna().mean() * 100:.2f}%")

        per = W.groupby("eid").size()
        tp = pd.Series({e: p["tp"] for e, p in props.items()}, dtype=float)
        ratio = (per / tp).replace([np.inf], np.nan).dropna()
        log(f"works parsed / total_publications property: median {ratio.median():.2f}, "
            f"p10 {ratio.quantile(.1):.2f}, p90 {ratio.quantile(.9):.2f}")

        dup_id = W.duplicated(["eid", "wid"]).mean() * 100
        Wt = W[W["title"].notna()]
        dup_t = Wt.duplicated(["eid", "title"], keep=False)
        log(f"\nDUPLICATES: same OpenAlex id within a record: {dup_id:.2f}% of works")
        log(f"same normalized title within a record: {Wt.duplicated(['eid', 'title']).mean() * 100:.2f}% of works "
            f"are extra copies; {np.mean(Wt.groupby('eid').apply(lambda g: g.duplicated('title').any())) * 100:.1f}% "
            "of researchers have at least one")
        grp = Wt[dup_t].groupby(["eid", "title"])
        multi_year = grp["year"].nunique().gt(1).mean() * 100 if len(grp) else 0
        log(f"title groups whose copies have different years: {multi_year:.1f}%")
        pre = grp["type"].apply(lambda s: ("preprint" in set(s)) and (len(set(s)) > 1)).mean() * 100 if len(grp) else 0
        log(f"title groups that pair a preprint with another type: {pre:.1f}%")
        if depth is not None:
            W["depth"] = W["node"].map(depth)
            dd2 = W[W["title"].notna()].groupby("depth").apply(lambda g: g.duplicated(["eid", "title"]).mean() * 100)
            log("extra copies by depth (%): " + ", ".join(f"depth {int(k)} {v:.1f}" for k, v in dd2.items()))
        Wd = dedup(W)
        log(f"after de-duplication (id, then title, earliest year kept): {len(Wd):,} of {len(W):,} works "
            f"({(1 - len(Wd) / len(W)) * 100:.1f}% removed)")

        # ==================== 3. per dyad at t0 - 1 ====================
        header("3. FEATURES AT t0 - 1 ON THE CHECK SAMPLE")
        print("Loading node_events_final for the sample researchers ...")
        ne_dir = NODE_EVENTS_FINAL or find_dir("node_events_final")
        ne = pd.read_parquet(ne_dir, columns=["node_idx", "year", "contrib"])
        ne = ne[ne["node_idx"].astype("int64").isin(snodes)]
        ne = ne.groupby(["node_idx", "year"])["contrib"].sum().reset_index()

        def W_before(n, t):
            x = ne[(ne.node_idx == n) & (ne.year < t)]["contrib"].sum()
            return float(x)

        g_raw = {n: g for n, g in W.groupby("node")}
        g_ded = {n: g for n, g in Wd.groupby("node")}
        rec = []
        for _, d in samp.iterrows():
            t = int(d["t0"])
            out = {"cl": d["cl"], "t0": t}
            for side, n in [("a", d["u"]), ("b", d["v"])]:
                raw = g_raw.get(n)
                ded = g_ded.get(n)
                if raw is None:
                    out[f"{side}_found"] = False
                    continue
                out[f"{side}_found"] = True
                out[f"{side}_raw"] = int((raw["year"] < t).sum())
                before = ded[ded["year"] < t]
                out[f"{side}_pubs"] = len(before)
                out[f"{side}_coauth"] = int((before["is_solo"] == False).sum())
                out[f"{side}_first"] = float(ded["year"].min())
                out[f"{side}_age"] = t - float(before["year"].min()) if len(before) else 0.0
                out[f"{side}_has_t0"] = bool((ded["year"] == t).any())
                out[f"{side}_W"] = W_before(n, t)
                out[f"{side}_depth"] = depth.get(n) if depth is not None else np.nan
            rec.append(out)
        R = pd.DataFrame(rec)
        ok = R["a_found"] & R["b_found"]
        log(f"dyads with both records found in Neo4j: {ok.sum():,} of {len(R):,}")
        R = R[ok].copy()

        log(f"partners whose record has a work in the year t0 (the joint work): "
            f"{np.mean(np.r_[R['a_has_t0'], R['b_has_t0']]) * 100:.1f}%")
        log(f"partners whose first work in the record is AFTER t0 (record starts later): "
            f"{np.mean(np.r_[R['a_first'] > R['t0'], R['b_first'] > R['t0']]) * 100:.1f}%")

        # senior / junior
        sen_is_a = (R["a_pubs"] > R["b_pubs"]) | ((R["a_pubs"] == R["b_pubs"]) & (R["a_age"] >= R["b_age"]))
        for f in ["pubs", "raw", "coauth", "age", "W", "depth"]:
            R[f"sen_{f}"] = np.where(sen_is_a, R[f"a_{f}"], R[f"b_{f}"])
            R[f"jun_{f}"] = np.where(sen_is_a, R[f"b_{f}"], R[f"a_{f}"])
        tie_p = np.mean(R["a_pubs"] == R["b_pubs"]) * 100
        tie_pa = np.mean((R["a_pubs"] == R["b_pubs"]) & (R["a_age"] == R["b_age"])) * 100
        log(f"ties in publications before t0: {tie_p:.1f}% of dyads; also tied in academic age: {tie_pa:.1f}%")

        tab = R.groupby("cl").agg(
            n=("t0", "size"),
            jun_pubs_med=("jun_pubs", "median"), sen_pubs_med=("sen_pubs", "median"),
            jun_age_med=("jun_age", "median"), sen_age_med=("sen_age", "median"),
            newcomer_pct=("jun_pubs", lambda x: np.mean(x == 0) * 100),
            jun_le1_pct=("jun_pubs", lambda x: np.mean(x <= 1) * 100),
            both_zero_pct=("sen_pubs", lambda x: np.mean(x == 0) * 100)).reindex(GROUPS)
        log("\nper cluster (medians; % of dyads):")
        log(tab.round(1).to_string())

        dif = (R["jun_raw"] - R["jun_pubs"]).clip(lower=0)
        log(f"\njunior: publications before t0 removed by de-duplication: mean {dif.mean():.2f}, "
            f"share of juniors affected {np.mean(dif > 0) * 100:.1f}%")

        both = np.r_[R["sen_coauth"], R["jun_coauth"]]
        Ws = np.r_[R["sen_W"], R["jun_W"]]
        dep = np.r_[R["sen_depth"], R["jun_depth"]]
        m = both > 0
        rr = pd.Series(Ws[m] / both[m])
        log(f"corrected W (node_events_final) / de-duplicated co-authored works, before t0: "
            f"median {rr.median():.2f}, p10 {rr.quantile(.1):.2f}, p90 {rr.quantile(.9):.2f}")
        if depth is not None:
            log("  by depth: " + ", ".join(f"depth {int(k)} {g.median():.2f} (n={len(g)})"
                                           for k, g in rr.groupby(pd.Series(dep[m])).__iter__()))
        log(f"partners with W = 0 but co-authored works > 0 before t0: {np.mean((Ws == 0) & (both > 0)) * 100:.1f}%")

        # ==================== 4. distinct collaborators ====================
        header("4. DISTINCT COLLABORATORS (from the network's edges) VS THE RECORD")
        print("Loading dyad_events for the sample researchers ...")
        ev = pd.read_parquet(os.path.join(events_dir, "dyad_events"), columns=["a_idx", "b_idx", "year"])
        ev = ev[ev["a_idx"].isin(snodes) | ev["b_idx"].isin(snodes)]
        first = ev.groupby(["a_idx", "b_idx"])["year"].min().reset_index()
        lst = pd.concat([first.rename(columns={"a_idx": "n", "b_idx": "p"}),
                         first.rename(columns={"b_idx": "n", "a_idx": "p"})])
        lst = {n: g["year"].to_numpy() for n, g in lst.groupby("n")}
        rows4 = []
        for _, d in samp.iterrows():
            t = int(d["t0"])
            for n in (d["u"], d["v"]):
                ys = lst.get(n, np.array([]))
                gw = g_ded.get(n)
                if gw is None:
                    continue
                b = gw[(gw["year"] < t) & (gw["is_solo"] == False)]
                coauth_sum = pd.to_numeric(b["n_coauthors"], errors="coerce").clip(lower=1).sub(1).sum()
                rows4.append({"depth": depth.get(n) if depth is not None else np.nan,
                              "distinct_ingraph": int((ys < t).sum()), "coauth_works": len(b),
                              "coauthor_slots": float(coauth_sum)})
        C = pd.DataFrame(rows4)
        C = C[C["coauth_works"] > 0]
        C["ratio"] = C["distinct_ingraph"] / C["coauthor_slots"].clip(lower=1)
        log("partners with co-authored works before t0; distinct in-graph collaborators before t0, and their "
            "ratio to the sum of co-author slots in the record (an upper bound on distinct collaborators):")
        log(C.groupby("depth").agg(n=("ratio", "size"), distinct_med=("distinct_ingraph", "median"),
                                   slots_med=("coauthor_slots", "median"),
                                   ratio_med=("ratio", "median")).round(2).to_string())
        log(f"partners with 0 in-graph collaborators before t0 despite co-authored works: "
            f"{np.mean(C['distinct_ingraph'] == 0) * 100:.1f}%")
    finally:
        with open(os.path.join(OUT_DIR, "rq3_datacheck_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()