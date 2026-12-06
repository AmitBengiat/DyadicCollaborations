#!/usr/bin/env python3
"""
Paper 4a -- RQ3, part 1: an interpretable decision tree (CART) that predicts the
lifecycle pattern (LS / MR / HD) of a dyad from the two partners'
characteristics before the collaboration began.

SAMPLE: the 145,604 dyads of the main clustering (tau = 5, advisor-advisee pairs
excluded), without the dyads formed before 1950 (erroneous dates).

FEATURES, per partner, up to t0 - 1 (t0 = year of the first joint publication):
  W        corrected collaborative output (node_events_final)
  pubs     publications in the partner's own record (Neo4j n.works), de-duplicated
           (same OpenAlex id; then same normalized title, earliest year kept),
           without datasets, paratexts, errata, retractions, peer reviews and
           supplementary materials
  age      academic age, t0 - first year (first year = earliest of the record
           and of node_events_final, so a missing joint work does not make a
           researcher look like a newcomer)
  team     mean team size of the co-authored works (coauthors_count + 1);
           0 if there is none
  solo     share of solo works among the publications (0 if none)
  cs       CS-relevance (static); depth: BFS depth
  *_pct    percentile of W, pubs, age and team among all partners of the dyads
           formed in the same year (consecutive years pooled until a cohort has
           at least 500 partners)
  The SENIOR partner has the larger W before t0 (ties: larger academic age).
  Relative: log W ratio, log publication ratio, age gap, CS gap (senior minus
  junior), newcomer (junior W = 0), both newcomers (senior W = 0).
  Context: year of formation.  Mechanical: log10 r(0).
  No citation-based measure is used (citation counts are 2025 totals).

TREES (sklearn DecisionTreeClassifier, class_weight = "balanced"):
  A    log10 r(0) only                         -- the mechanical link
  B    characteristics, percentiles (main)     -- who forms intensive collaborations
  C    B + log10 r(0)                          -- beyond the mechanical link
  B_raw  as B with raw counts instead of percentiles (sanity)
  D    B without the output-based features (W, its percentiles and ratio,
       newcomer flags) -- what is left when output is left out
  Train / test 80 / 20 with StratifiedGroupKFold grouped by the senior partner
  (the same senior never appears in both). Depth (2-5) and minimum leaf size
  (0.5%, 1%, 2% of the training set) chosen by 5-fold grouped CV on balanced
  accuracy: the shallowest tree within 0.01 of the best.
  Test metrics: balanced accuracy, macro F1, per-class recall, confusion matrix;
  permutation importance on the test set.

ALSO: the Kruskal-Wallis characterization of the features by cluster
(eta squared, pairwise Mann-Whitney with Bonferroni, rank-biserial r), and a
check that r(0) recomputed from the event tables equals the stored series.

Neo4j must be running for the first run only: the records are fetched once
(about 7 minutes) and cached in rq3_tree/records_by_year.parquet.
Put this file in 4a\\Decision_Tree and press Run (--force-fetch refetches).

Output (folder rq3_tree/ next to this script):
  rq3_tree_report.txt                   <- send this
  tree_B.png, tree_C.png, tree_D.png    <- send these (inspection only)
  rq3_features.csv                      dyad-level features (for later methods)
  leaves_*.csv, kw_table.csv, cv_grid.csv, importance_*.csv
"""

import os
import re
import json
import time
import pickle
import argparse
import itertools

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kruskal, mannwhitneyu
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.inspection import permutation_importance

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _project_root(start):
    d = start
    while True:
        if any(os.path.isdir(os.path.join(d, m)) for m in ("Analysis_results", ".venv", "Clastring_latest_version")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return os.path.dirname(start)
        d = parent


PROJECT_ROOT = _project_root(SCRIPT_DIR)
OUT_DIR = os.path.join(SCRIPT_DIR, "rq3_tree")
CACHE = os.path.join(OUT_DIR, "records_by_year.parquet")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

# Leave empty to search the project
ASSIGN_CSV        = r""   # noadvisor_sweep_age15_Wcorr\min05\dyad_cluster_assignments.csv
RUN_ASSIGN        = r""   # dyad_cluster_assignments_min5_age15_Wcorr.csv (first_year)
SERIES_PKL        = r""   # dyad_r_series_min5_age15_Wcorr.pkl (r(0))
EVENTS_DIR        = r""   # dyad_events folder with node_index.csv and dyad_events\
NODE_EVENTS_FINAL = r""   # node_events_final
SUMMARY_DIR       = r""   # node_summary_corrected (depth)
CS_CACHE          = r""   # cs_relevance_nodes.csv

MIN_YEAR = 1950
COHORT_MIN = 500
MIN_TITLE_LEN = 15
EXCLUDE_TYPES = {"dataset", "paratext", "erratum", "retraction", "peer-review", "supplementary-materials"}
BATCH = 500
RANDOM_STATE = 42
DEPTHS = [2, 3, 4, 5]
LEAF_FRACS = [0.005, 0.01, 0.02]
TOL = 0.01
KEY = 10 ** 8
GROUPS = ["LS", "MR", "HD"]

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules",
             "node_events", "node_events_corrected", "node_summary_corrected", "node_events_final"}
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)
REP = []


def log(*lines):
    for line in lines:
        print(line, flush=True)
        REP.append(str(line))


def header(t):
    log("", "=" * 90, t, "=" * 90)


def log_table(df, name, digits=3):
    df.to_csv(os.path.join(OUT_DIR, f"{name}.csv"))
    log(f"[{name}]")
    log(df.round(digits).to_string())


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
# Records from Neo4j
# ----------------------------------------------------------------------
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
        return [{"publication_date": f"{y}-01-01"}
                for y in re.findall(r'"publication_date":\s*"(\d{4})-\d{2}-\d{2}"', raw)]


def norm_title(t):
    t = re.sub(r"[^a-z0-9]", "", str(t or "").lower())
    return t if len(t) >= MIN_TITLE_LEN else None


def record_rows(node, works):
    """De-duplicated, filtered works of one researcher, aggregated by year:
    (node, year, n works, n solo, n co-authored, sum of coauthors_count over co-authored)."""
    kept, seen_ids, uniq = {}, set(), itertools.count()
    for w in works:
        if not isinstance(w, dict):
            continue
        if str(w.get("type") or "").lower() in EXCLUDE_TYPES:
            continue
        m = re.match(r"(\d{4})", str(w.get("publication_date") or ""))
        if not m:
            continue
        y = int(m.group(1))
        wid = w.get("id")
        if wid:
            if wid in seen_ids:
                continue
            seen_ids.add(wid)
        t = norm_title(w.get("title"))
        k = ("t", t) if t else ("u", next(uniq))
        try:
            nco = float(w.get("coauthors_count") or 0)
        except (TypeError, ValueError):
            nco = 0.0
        if k not in kept or y < kept[k][0]:
            kept[k] = (y, bool(w.get("is_solo")), nco)
    agg = {}
    for y, solo, nco in kept.values():
        a = agg.setdefault(y, [0, 0, 0, 0.0])
        a[0] += 1
        if solo:
            a[1] += 1
        else:
            a[2] += 1
            a[3] += nco
    return [(node, y, *v) for y, v in agg.items()]


def fetch_records(nodes, eid_of, force):
    if os.path.exists(CACHE) and not force:
        rec = pd.read_parquet(CACHE)
        log(f"records loaded from the cache {CACHE}: {rec['node_idx'].nunique():,} researchers")
        return rec
    from neo4j import GraphDatabase
    node_of = {eid_of[n]: n for n in nodes}
    ids = list(node_of)
    log(f"fetching the records of {len(ids):,} researchers from {NEO4J_URI} ...")
    rows, i, fails, t0 = [], 0, 0, time.time()
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    while i < len(ids):
        batch = ids[i:i + BATCH]
        try:
            part = []
            with driver.session(database=NEO4J_DATABASE) as s:
                for r in s.run("MATCH (n) WHERE elementId(n) IN $ids RETURN elementId(n) AS eid, n.works AS works",
                               ids=batch):
                    part.extend(record_rows(node_of[r["eid"]], parse_works(r["works"])))
            rows.extend(part)
            i += len(batch)
            fails = 0
            if (i // BATCH) % 20 == 0:
                print(f"  {i:,} / {len(ids):,} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            fails += 1
            if fails > 5:
                driver.close()
                raise
            print(f"  WARNING: {type(e).__name__}: {e}; retrying in {10 * fails}s", flush=True)
            time.sleep(10 * fails)
            try:
                driver.close()
            except Exception:  # noqa: BLE001
                pass
            driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    driver.close()
    rec = pd.DataFrame(rows, columns=["node_idx", "year", "n", "n_solo", "n_coauth", "sum_co"])
    rec = rec.astype({"node_idx": "int64", "year": "int64", "n": "int32", "n_solo": "int32",
                      "n_coauth": "int32", "sum_co": "float64"})
    rec.to_parquet(CACHE, index=False)
    log(f"fetched in {time.time() - t0:.0f}s; {rec['node_idx'].nunique():,} researchers with at least one "
        f"kept work; cached in {CACHE}")
    return rec


# ----------------------------------------------------------------------
# Cumulative values before a given year
# ----------------------------------------------------------------------
def cumulative(df, cols):
    df = df.groupby(["node_idx", "year"], as_index=False)[cols].sum().sort_values(["node_idx", "year"])
    for c in cols:
        df[c] = df.groupby("node_idx")[c].cumsum()
    return df


def asof(nodes, years, cum, cols):
    left = pd.DataFrame({"node_idx": np.asarray(nodes, dtype="int64"),
                         "year": np.asarray(years, dtype="int64"), "row": np.arange(len(nodes))})
    m = pd.merge_asof(left.sort_values("year"), cum.sort_values("year"), on="year", by="node_idx",
                      direction="backward").sort_values("row")
    return m[cols].fillna(0.0).to_numpy(dtype=float)


def cohorts(years):
    """Consecutive formation years pooled until each cohort has >= COHORT_MIN partners."""
    counts = pd.Series(years).value_counts().sort_index() * 2
    bins, cur, n = [], [], 0
    for y, c in counts.items():
        cur.append(y)
        n += c
        if n >= COHORT_MIN:
            bins.append(cur)
            cur, n = [], 0
    if cur:
        if bins:
            bins[-1].extend(cur)
        else:
            bins.append(cur)
    return {y: i for i, b in enumerate(bins) for y in b}, bins


def pct_within(cohort, a, b):
    """Percentile (0-100) of the senior and junior values among all partners of the same cohort."""
    df = pd.DataFrame({"c": np.r_[cohort, cohort], "v": np.r_[a, b]})
    p = df.groupby("c")["v"].rank(pct=True, method="average").to_numpy() * 100
    return p[:len(a)], p[len(a):]


# ----------------------------------------------------------------------
# Trees
# ----------------------------------------------------------------------
def leaf_rules(tree, names):
    t = tree.tree_
    rules = {}

    def walk(node, bounds):
        if t.children_left[node] == -1:
            parts = []
            for f, (lo, hi) in bounds.items():
                if lo is not None and hi is not None:
                    parts.append(f"{lo:.3g} < {f} <= {hi:.3g}")
                elif lo is not None:
                    parts.append(f"{f} > {lo:.3g}")
                else:
                    parts.append(f"{f} <= {hi:.3g}")
            rules[node] = " AND ".join(parts) if parts else "(all)"
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        lo, hi = bounds.get(f, (None, None))
        b = dict(bounds)
        b[f] = (lo, thr if hi is None else min(hi, thr))
        walk(t.children_left[node], b)
        b = dict(bounds)
        b[f] = (thr if lo is None else max(lo, thr), hi)
        walk(t.children_right[node], b)

    walk(0, {})
    return rules


def grouped_cv(X, y, groups, depth, leaf):
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    ba, f1 = [], []
    for tr, va in sg.split(X, y, groups):
        m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight="balanced",
                                   random_state=RANDOM_STATE).fit(X[tr], y[tr])
        p = m.predict(X[va])
        ba.append(balanced_accuracy_score(y[va], p))
        f1.append(f1_score(y[va], p, average="macro"))
    return float(np.mean(ba)), float(np.std(ba)), float(np.mean(f1))


def run_tree(tag, cols, F, y, groups, tr, te):
    header(f"TREE {tag}: {len(cols)} features")
    X = F[cols].to_numpy(dtype=float)
    Xtr, ytr, gtr = X[tr], y[tr], groups[tr]
    grid = []
    for d in DEPTHS:
        for fr in LEAF_FRACS:
            leaf = max(1, int(fr * len(tr)))
            ba, sd, f1 = grouped_cv(Xtr, ytr, gtr, d, leaf)
            grid.append({"tree": tag, "max_depth": d, "min_leaf_frac": fr, "min_leaf": leaf,
                         "cv_bal_acc": ba, "cv_bal_acc_sd": sd, "cv_macro_f1": f1})
    G = pd.DataFrame(grid)
    best = G["cv_bal_acc"].max()
    ok = G[G["cv_bal_acc"] >= best - TOL].sort_values(["max_depth", "min_leaf_frac"], ascending=[True, False])
    ch = ok.iloc[0]
    log(G.drop(columns="tree").round(4).to_string(index=False))
    log(f"best CV balanced accuracy {best:.4f}; chosen: depth {int(ch.max_depth)}, min leaf "
        f"{ch.min_leaf_frac:.1%} ({int(ch.min_leaf):,}), CV balanced accuracy {ch.cv_bal_acc:.4f}")

    m = DecisionTreeClassifier(max_depth=int(ch.max_depth), min_samples_leaf=int(ch.min_leaf),
                               class_weight="balanced", random_state=RANDOM_STATE).fit(Xtr, ytr)
    p = m.predict(X[te])
    res = {"tree": tag, "n_features": len(cols), "depth": int(ch.max_depth), "leaves": int(m.get_n_leaves()),
           "cv_bal_acc": ch.cv_bal_acc, "test_bal_acc": balanced_accuracy_score(y[te], p),
           "test_macro_f1": f1_score(y[te], p, average="macro"),
           **{f"recall_{g}": r for g, r in zip(GROUPS, recall_score(y[te], p, labels=GROUPS, average=None))}}
    log(f"TEST: balanced accuracy {res['test_bal_acc']:.4f}, macro F1 {res['test_macro_f1']:.4f}, recall "
        + ", ".join(f"{g} {res[f'recall_{g}']:.3f}" for g in GROUPS))
    cm = pd.DataFrame(confusion_matrix(y[te], p, labels=GROUPS), index=[f"true {g}" for g in GROUPS],
                      columns=[f"pred {g}" for g in GROUPS])
    log_table(cm, f"confusion_{tag}", 0)
    log("rules:")
    log(export_text(m, feature_names=list(cols), decimals=3, show_weights=False))

    # leaves, described on all dyads with the actual (unweighted) cluster shares
    rules = leaf_rules(m, list(cols))
    leaf = m.apply(X)
    rows = []
    for lf, rule in rules.items():
        msk = leaf == lf
        if not msk.any():
            continue
        yy = y[msk]
        rows.append({"leaf": lf, "n": int(msk.sum()), "share_of_dyads_%": msk.mean() * 100,
                     **{f"{g} %": np.mean(yy == g) * 100 for g in GROUPS},
                     **{f"share_of_all_{g}_%": (yy == g).sum() / max((y == g).sum(), 1) * 100 for g in GROUPS},
                     "predicted": m.classes_[np.argmax(m.tree_.value[lf][0])], "rule": rule})
    L = pd.DataFrame(rows).sort_values("HD %", ascending=False).set_index("leaf")
    log_table(L, f"leaves_{tag}", 1)

    if tag != "A":
        imp = permutation_importance(m, X[te], y[te], scoring="balanced_accuracy", n_repeats=5,
                                     random_state=RANDOM_STATE, n_jobs=-1)
        I = pd.DataFrame({"importance": imp.importances_mean, "sd": imp.importances_std}, index=cols)
        I = I[I["importance"].abs() > 1e-6].sort_values("importance", ascending=False)
        log_table(I, f"importance_{tag}", 4)
        fig_w = max(14, 3.2 * m.get_n_leaves())
        fig, ax = plt.subplots(figsize=(min(fig_w, 40), 3 + 2.2 * m.get_depth()))
        plot_tree(m, feature_names=list(cols), class_names=list(m.classes_), filled=True, impurity=False,
                  proportion=True, rounded=True, fontsize=8, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"tree_{tag}.png"), dpi=200)
        plt.close(fig)
    return res, G


# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force-fetch", action="store_true", help="refetch the records from Neo4j")
    args = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        header("1. SAMPLE AND INPUTS")
        log(f"project root: {PROJECT_ROOT}")
        apath = ASSIGN_CSV or find_file("dyad_cluster_assignments.csv",
                                        must_contain=os.path.join("noadvisor_sweep_age15_Wcorr", "min05"))
        rpath = RUN_ASSIGN or find_file("dyad_cluster_assignments_min5_age15_Wcorr.csv")
        spath = SERIES_PKL or find_file("dyad_r_series_min5_age15_Wcorr.pkl")
        events_dir = EVENTS_DIR or find_dir("dyad_events", must_have="node_index.csv")
        ne_dir = NODE_EVENTS_FINAL or find_dir("node_events_final")
        sdir = SUMMARY_DIR or find_dir("node_summary_corrected")
        cpath = CS_CACHE or find_file("cs_relevance_nodes.csv")
        for nm, v in [("assignments", apath), ("first years", rpath), ("series", spath), ("events", events_dir),
                      ("W", ne_dir), ("depth", sdir), ("CS relevance", cpath)]:
            log(f"{nm + ':':<13} {v}")

        asg = pd.read_csv(apath)
        name_col = "cluster_name" if "cluster_name" in asg.columns else "cluster"
        asg["k"] = [key(a, b) for a, b in zip(asg.a_idx, asg.b_idx)]
        fy = pd.read_csv(rpath, usecols=["a_idx", "b_idx", "first_year"])
        fy_map = {key(a, b): int(t) for a, b, t in zip(fy.a_idx, fy.b_idx, fy.first_year)}
        asg["t0"] = asg["k"].map(fy_map)
        asg["u"] = [k[0] for k in asg["k"]]
        asg["v"] = [k[1] for k in asg["k"]]
        asg["cl"] = asg[name_col].astype(str)
        if not set(asg["cl"]) <= set(GROUPS):
            raise SystemExit(f"unexpected cluster names {sorted(set(asg['cl']))} -- send this output")
        n0 = len(asg)
        asg = asg[asg["t0"] >= MIN_YEAR].reset_index(drop=True)
        log(f"dyads: {n0:,}; formed before {MIN_YEAR} (excluded): {n0 - len(asg):,}; kept: {len(asg):,}")
        log("cluster shares (%): " + ", ".join(f"{g} {np.mean(asg['cl'] == g) * 100:.2f}" for g in GROUPS))

        with open(spath, "rb") as fh:
            series = pickle.load(fh)["series"]
        r0_map = {key(*k): float(np.ravel(v)[0]) for k, v in series.items()}
        del series
        asg["r0"] = asg["k"].map(r0_map)
        if asg["r0"].isna().any():
            raise SystemExit(f"{int(asg['r0'].isna().sum()):,} dyads without a stored r(0) -- send this output")

        ni = pd.read_csv(os.path.join(events_dir, "node_index.csv"), usecols=["node_idx", "element_id"])
        eid_of = dict(zip(ni["node_idx"].astype("int64"), ni["element_id"]))
        nodes = pd.unique(np.r_[asg["u"].to_numpy(), asg["v"].to_numpy()]).astype("int64")
        log(f"unique researchers: {len(nodes):,}")

        # ---- records ----
        header("2. RECORDS (Neo4j n.works)")
        rec = fetch_records(nodes, eid_of, args.force_fetch)
        missing = len(set(nodes) - set(rec["node_idx"].unique()))
        log(f"researchers without any kept work in the record: {missing:,}")
        rec_first = rec.groupby("node_idx")["year"].min()
        rec_cum = cumulative(rec, ["n", "n_solo", "n_coauth", "sum_co"])

        print("Loading node_events_final ...")
        ne = pd.read_parquet(ne_dir, columns=["node_idx", "year", "contrib"])
        ne["node_idx"] = ne["node_idx"].astype("int64")
        ne["year"] = ne["year"].astype("int64")
        ne = ne[ne["node_idx"].isin(nodes) & (ne["contrib"] > 0)]
        ne_first = ne.groupby("node_idx")["year"].min()
        ne_cum = cumulative(ne, ["contrib"])
        del ne
        dd = pd.read_parquet(sdir, columns=["node_idx", "depth"])
        depth = dict(zip(dd["node_idx"].astype("int64"), dd["depth"].astype(int)))
        cs = pd.read_csv(cpath)
        cs = dict(zip(cs["node_idx"].astype("int64"), cs["cs"]))

        # ---- r(0) check ----
        header("3. CHECK: r(0) RECOMPUTED FROM THE EVENT TABLES")
        print("Loading dyad_events ...")
        ev = pd.read_parquet(os.path.join(events_dir, "dyad_events"), columns=["a_idx", "b_idx", "year", "contrib"])
        a = ev["a_idx"].to_numpy(dtype="int64")
        b = ev["b_idx"].to_numpy(dtype="int64")
        ev["kk"] = np.minimum(a, b) * KEY + np.maximum(a, b)
        asg["kk"] = asg["u"].astype("int64") * KEY + asg["v"].astype("int64")
        ev = ev[ev["kk"].isin(asg["kk"])]
        w0 = ev.merge(asg[["kk", "t0"]], on="kk")
        w0 = w0[w0["year"] == w0["t0"]].groupby("kk")["contrib"].sum()
        del ev
        Wu_t0 = asof(asg["u"], asg["t0"], ne_cum, ["contrib"])[:, 0]
        Wv_t0 = asof(asg["v"], asg["t0"], ne_cum, ["contrib"])[:, 0]
        r0_re = asg["kk"].map(w0).fillna(0).to_numpy() / np.sqrt(Wu_t0 * Wv_t0)
        rel = np.abs(r0_re - asg["r0"].to_numpy()) / asg["r0"].to_numpy()
        log(f"r(0) recomputed vs stored: identical (rel. diff < 1e-6) for {np.mean(rel < 1e-6) * 100:.2f}% of "
            f"dyads; median rel. diff {np.nanmedian(rel):.1e}")

        # ---- features ----
        header("4. FEATURES AT t0 - 1")
        tm1 = asg["t0"].to_numpy() - 1
        part = {}
        for side, col in [("u", "u"), ("v", "v")]:
            nd = asg[col].to_numpy(dtype="int64")
            W = asof(nd, tm1, ne_cum, ["contrib"])[:, 0]
            R = asof(nd, tm1, rec_cum, ["n", "n_solo", "n_coauth", "sum_co"])
            first = np.fmin(pd.Series(nd).map(rec_first).to_numpy(dtype=float),
                            pd.Series(nd).map(ne_first).to_numpy(dtype=float))
            age = np.where(first < asg["t0"].to_numpy(), asg["t0"].to_numpy() - first, 0.0)
            pubs = R[:, 0]
            part[side] = {
                "W": W, "pubs": pubs, "age": age,
                "team": np.where(R[:, 2] > 0, R[:, 3] / np.maximum(R[:, 2], 1) + 1, 0.0),
                "solo": np.where(pubs > 0, R[:, 1] / np.maximum(pubs, 1), 0.0),
                "cs": pd.Series(nd).map(cs).fillna(0).to_numpy(dtype=float),
                "depth": pd.Series(nd).map(depth).to_numpy(dtype=float),
                "node": nd}
        u, v = part["u"], part["v"]
        sen_u = (u["W"] > v["W"]) | ((u["W"] == v["W"]) & (u["age"] >= v["age"]))
        F = pd.DataFrame({"cluster": asg["cl"].to_numpy(), "year": asg["t0"].to_numpy(),
                          "log10_r0": np.log10(asg["r0"].to_numpy())})
        for f in ["W", "pubs", "age", "team", "solo", "cs", "depth", "node"]:
            F[f"sen_{f}"] = np.where(sen_u, u[f], v[f])
            F[f"jun_{f}"] = np.where(sen_u, v[f], u[f])
        log(f"ties in W before t0: {np.mean(u['W'] == v['W']) * 100:.1f}% of dyads; also tied in academic age: "
            f"{np.mean((u['W'] == v['W']) & (u['age'] == v['age'])) * 100:.1f}%")

        cmap, bins = cohorts(F["year"].to_numpy())
        F["cohort"] = F["year"].map(cmap)
        log(f"percentile cohorts: {len(bins)}; pooled cohorts: " +
            "; ".join(f"{b[0]}-{b[-1]}" for b in bins if len(b) > 1))
        for f in ["W", "pubs", "age", "team"]:
            F[f"sen_{f}_pct"], F[f"jun_{f}_pct"] = pct_within(F["cohort"].to_numpy(), F[f"sen_{f}"], F[f"jun_{f}"])
        F["log_W_ratio"] = np.log((F["sen_W"] + 1) / (F["jun_W"] + 1))
        F["log_pub_ratio"] = np.log((F["sen_pubs"] + 1) / (F["jun_pubs"] + 1))
        F["age_gap"] = F["sen_age"] - F["jun_age"]
        F["cs_gap"] = F["sen_cs"] - F["jun_cs"]
        F["newcomer"] = (F["jun_W"] == 0).astype(int)
        F["both_newcomers"] = (F["sen_W"] == 0).astype(int)
        F.to_csv(os.path.join(OUT_DIR, "rq3_features.csv"), index=False)

        log("\nmedians by cluster (newcomer flags: % of dyads):")
        show = ["sen_W", "jun_W", "sen_pubs", "jun_pubs", "sen_age", "jun_age", "sen_team", "jun_team",
                "sen_solo", "jun_solo", "sen_cs", "jun_cs", "log_W_ratio", "age_gap"]
        T = F.groupby("cluster")[show].median().reindex(GROUPS).T
        T.loc["newcomer %"] = F.groupby("cluster")["newcomer"].mean().reindex(GROUPS) * 100
        T.loc["both newcomers %"] = F.groupby("cluster")["both_newcomers"].mean().reindex(GROUPS) * 100
        log_table(T, "medians_by_cluster", 2)

        # ---- Kruskal-Wallis ----
        header("5. CHARACTERIZATION: KRUSKAL-WALLIS AND PAIRWISE MANN-WHITNEY")
        feats_kw = ["sen_W", "jun_W", "sen_pubs", "jun_pubs", "sen_age", "jun_age", "sen_team", "jun_team",
                    "sen_solo", "jun_solo", "sen_cs", "jun_cs", "sen_depth", "jun_depth",
                    "sen_W_pct", "jun_W_pct", "sen_pubs_pct", "jun_pubs_pct", "sen_age_pct", "jun_age_pct",
                    "sen_team_pct", "jun_team_pct", "log_W_ratio", "log_pub_ratio", "age_gap", "cs_gap", "year",
                    "log10_r0"]
        kw = {}
        yv = F["cluster"].to_numpy()
        for f in feats_kw:
            x = F[f].to_numpy(dtype=float)
            gs = [x[yv == g] for g in GROUPS]
            H, pk = kruskal(*gs)
            row = {"eta2": (H - 3 + 1) / (len(x) - 3), "p": pk}
            for g1, g2 in [("LS", "MR"), ("LS", "HD"), ("MR", "HD")]:
                a1, a2 = x[yv == g1], x[yv == g2]
                U, pm = mannwhitneyu(a1, a2, alternative="two-sided")
                row[f"r {g1}-{g2}"] = 2 * U / (len(a1) * len(a2)) - 1
                row[f"p {g1}-{g2} (Bonf.)"] = min(1.0, pm * 3)
            kw[f] = row
        K = pd.DataFrame(kw).T.sort_values("eta2", ascending=False)
        log("eta2: small >= 0.01, medium >= 0.06, large >= 0.14; r = rank-biserial (positive: first group higher)")
        log_table(K, "kw_table", 4)

        # ---- trees ----
        y = F["cluster"].to_numpy()
        groups = F["sen_node"].to_numpy()
        sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        tr, te = next(sg.split(np.zeros(len(F)), y, groups))
        header("6. TRAIN / TEST SPLIT (grouped by the senior partner)")
        log(f"train {len(tr):,}, test {len(te):,}; seniors in both: {len(set(groups[tr]) & set(groups[te]))}")
        log("test cluster shares (%): " + ", ".join(f"{g} {np.mean(y[te] == g) * 100:.2f}" for g in GROUPS))

        PCT = ["sen_W_pct", "jun_W_pct", "sen_pubs_pct", "jun_pubs_pct", "sen_age_pct", "jun_age_pct",
               "sen_team_pct", "jun_team_pct"]
        RAW = ["sen_W", "jun_W", "sen_pubs", "jun_pubs", "sen_age", "jun_age", "sen_team", "jun_team"]
        STATIC = ["sen_solo", "jun_solo", "sen_cs", "jun_cs", "sen_depth", "jun_depth"]
        REL = ["log_W_ratio", "log_pub_ratio", "age_gap", "cs_gap", "newcomer", "both_newcomers"]
        B = PCT + STATIC + REL + ["year"]
        W_BASED = {"sen_W_pct", "jun_W_pct", "log_W_ratio", "newcomer", "both_newcomers"}
        sets = {"A": ["log10_r0"], "B": B, "C": B + ["log10_r0"],
                "B_raw": RAW + STATIC + REL + ["year"], "D": [c for c in B if c not in W_BASED]}
        results, grids = [], []
        for tag, cols in sets.items():
            r, G = run_tree(tag, cols, F, y, groups, tr, te)
            results.append(r)
            grids.append(G)
        pd.concat(grids).to_csv(os.path.join(OUT_DIR, "cv_grid.csv"), index=False)

        header("7. SUMMARY")
        log("majority-class baseline: balanced accuracy 0.333, macro F1 "
            f"{f1_score(y[te], np.full(len(te), 'LS'), average='macro'):.3f}")
        log_table(pd.DataFrame(results).set_index("tree"), "summary", 4)
    finally:
        with open(os.path.join(OUT_DIR, "rq3_tree_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()