#!/usr/bin/env python3
"""
Paper 4a -- Stage 2, round 3: robustness of the lifecycle clusters to the
measure of collaborative output (A5) and to the research field (A6), plus
the inputs for the career analysis under alternative measures of output.

A5  MEASURE OF COLLABORATIVE OUTPUT. The lifecycle trajectories of the
    tau = 5 dyads are rebuilt from the event tables with three measures of
    each partner's collaborative output W:
      final      the corrected output used in the paper (node_events_final).
                 Built-in check: must reproduce the stored series exactly.
      noweights  the record-based output WITHOUT the completeness weights:
                 de-duplicated co-authored works counted once, with the same
                 in-graph lower bound as the final W. This removes the only
                 estimated part of the correction. The counts are recovered
                 from node_events_corrected (Stage W2) by multiplying each
                 node-year by p(period, depth) of found_rate_table.csv
                 (Stage W1); they must come out as whole numbers (checked).
      ingraph    the output summed over the network's edges (node_events),
                 i.e. no correction at all.
    For noweights and ingraph: elbow scan, DTW k-means (k = 3) fitted on the
    same 30,000-dyad sample as round 1 and assigned to all dyads, then
    agreement with the main clusters, shares and mean trajectories. If the
    old in-graph run (run_min5_age15) is found, its labels are compared too.

A6  RESEARCH FIELD. Dyads are split into quartiles of the partners' mean
    CS-relevance score (paper: cut-offs 29.4 / 70.1 / 95.9), plus the CS core
    (both partners at or above the upper cut-off). Cluster shares and mean
    trajectories per stratum. The CS core is re-clustered on its own (same
    procedure) and compared with the main clusters. CS relevance is read
    from the cache cs_relevance_nodes.csv written by the within-field script
    (no Neo4j needed).

CAREER INPUTS. W at t0 of every researcher in the career table (own and
    partner's) under the three measures, written to career_W_alt.csv, which
    Dyad_lifecycle_sq4_structure_Wcorr.py reads for its "noweights" and
    "ingraph" variants. Check: the final W must equal W_t0 of the v3 table.

Settings are those of Dyad_lifecycle_cluster.py and round 1 (DTW, seed 42,
elbow on 5,000 series, same find_elbow_k, alpha = 0.3, LS/MR/HD by mean
intensity at age 0). All inputs are found automatically in the project.
No Neo4j. Just press Run in PyCharm (optional: --only W / field / career).

RE-RUNS: parts whose results already exist in round3_4a/ are skipped
(in-graph clustering, no-weights clustering, field), so pressing Run again
only computes what is missing; --force recomputes everything. The career
inputs (career_W_alt.csv) are always rebuilt. When something is skipped the
report is written to round3_report_rerun.txt.

RUNTIME: reading the event tables takes a few minutes; then three elbow
scans (~15 min each) and three DTW fits (~15-30 min each): about 2 hours.

Output (in a new folder round3_4a/ next to this script):
  round3_report.txt                  <- paste this into the chat
  R3_W_means.png, R3_field_means.png, R3_cscore_means.png   <- upload these
  career_W_alt.csv                   (read by the sq4 script)
  *.csv                              tables
"""

import os
import time
import pickle
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR      = os.path.join(SCRIPT_DIR, "round3_4a")

# Leave empty to search the project folder
RUN_DIR           = r""   # run_min5_age15_Wcorr
V3_DIR            = r""   # rq1_outcomes_v3_Wcorr (its parent folder holds dyad_events/)
NODE_EVENTS_FINAL = r""   # node_events_final (Stage W3)
W_CORRECTION_DIR  = r""   # folder with node_events_corrected/, node_summary_corrected/, w_correction/
CS_CACHE          = r""   # cs_relevance_nodes.csv

RUN_SUFFIX     = "_min5_age15_Wcorr"
OLD_RUN_SUFFIX = "_min5_age15"           # the old in-graph run (optional)

# Same settings as Dyad_lifecycle_cluster.py and round 1
K_RANGE           = range(1, 9)
RANDOM_STATE      = 42
N_JOBS            = -1
ELBOW_SAMPLE_SIZE = 5_000
ALPHA             = 0.3
FIT_SAMPLE        = 30_000

YEAR_BINS   = [0, 1989, 1999, 2004, 2009, 2014, 2019, 2100]     # Stage W1 / W2
YEAR_LABELS = ["<1990", "1990-99", "2000-04", "2005-09", "2010-14", "2015-19", "2020+"]
PAPER_CS_CUTS = (29.4, 70.1, 95.9)

PAIR   = ["a_idx", "b_idx"]
GROUPS = ["LS", "MR", "HD"]
COLORS = dict(zip(GROUPS, plt.cm.tab10([0, 1, 2])))
STRATA = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)", "CS core"]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events",
             "node_events", "node_events_corrected", "node_summary_corrected"}

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
REP = []


def log(line=""):
    print(line, flush=True)
    REP.append(str(line))


def log_table(df, name, digits=3):
    df.to_csv(os.path.join(OUT_DIR, f"{name}.csv"))
    log(f"[{name}]")
    log(df.round(digits).to_string())


def header(title):
    log("\n" + "=" * 90)
    log(title)
    log("=" * 90)


# ----------------------------------------------------------------------
# Locating inputs (same search rules as the v3 script)
# ----------------------------------------------------------------------
def find_dir(name, configured=""):
    if configured:
        if os.path.isdir(configured):
            return configured
        raise FileNotFoundError(f"{configured} (set at the top of this script) does not exist.")
    local = os.path.join(SCRIPT_DIR, name)
    if os.path.isdir(local):
        return local
    print(f"Searching {PROJECT_ROOT} for a folder named {name} ...")
    hits = []
    for dirpath, dirnames, _ in os.walk(PROJECT_ROOT):
        if os.path.basename(dirpath) == name:
            hits.append(dirpath)
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames
                       if d == name or (d not in SKIP_DIRS and not d.startswith("run_")
                                        and not d.startswith("node_events"))]
    if len(hits) == 1:
        print(f"  found: {hits[0]}")
        return hits[0]
    if not hits:
        return None
    raise FileNotFoundError(f"Several folders named {name} were found -- set the right one at the "
                            f"top of this script:\n  " + "\n  ".join(hits))


def find_file(name, configured=""):
    if configured:
        return configured if os.path.exists(configured) else None
    hits = []
    for dirpath, dirnames, files in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith("node_events")]
        if name in files:
            hits.append(os.path.join(dirpath, name))
    return max(hits, key=os.path.getmtime) if hits else None


# ----------------------------------------------------------------------
# Clustering helpers (identical to round 1 / Dyad_lifecycle_cluster.py)
# ----------------------------------------------------------------------
def tskm(k):
    from tslearn.clustering import TimeSeriesKMeans
    return TimeSeriesKMeans(n_clusters=k, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS)


def find_elbow_k(ks, inertias):
    ks = np.asarray(list(ks), dtype=float)
    inertias = np.asarray(inertias, dtype=float)
    p1 = np.array([ks[0], inertias[0]])
    p2 = np.array([ks[-1], inertias[-1]])
    line_unit = (p2 - p1) / np.linalg.norm(p2 - p1)
    distances = []
    for k, inertia in zip(ks, inertias):
        p = np.array([k, inertia])
        proj = p1 + np.dot(p - p1, line_unit) * line_unit
        distances.append(np.linalg.norm(p - proj))
    return int(ks[int(np.argmax(distances))])


def elbow_scan(ds):
    rng = np.random.default_rng(RANDOM_STATE)
    idx = (rng.choice(len(ds), size=ELBOW_SAMPLE_SIZE, replace=False)
           if len(ds) > ELBOW_SAMPLE_SIZE else np.arange(len(ds)))
    t0 = time.time()
    inertias = []
    for k in K_RANGE:
        inertias.append(float(tskm(k).fit(ds[idx]).inertia_))
        log(f"  k={k}: inertia={inertias[-1]:.5f}")
    k_star = find_elbow_k(K_RANGE, inertias)
    log(f"  Elbow selects k = {k_star}   (scan took {time.time() - t0:.0f}s)")
    return k_star


def names_by_level(values_at_age0, labels):
    order = (pd.Series(np.asarray(values_at_age0)).groupby(np.asarray(labels)).mean()
             .sort_values().index.tolist())
    if len(order) == len(GROUPS):
        return dict(zip(order, GROUPS))
    return {c: f"C{i + 1}" for i, c in enumerate(order)}


def smooth(R, alpha=ALPHA):
    S = np.empty_like(R)
    S[:, 0] = R[:, 0]
    for a in range(1, R.shape[1]):
        S[:, a] = alpha * R[:, a] + (1 - alpha) * S[:, a - 1]
    return S


def per_age_means(P, labels, names):
    labels = np.asarray(labels)
    return pd.DataFrame({n: np.nanmean(P[labels == n], axis=0) for n in names
                         if np.any(labels == n)}).T


def describe_means(df):
    out = {}
    for name, row in df.iterrows():
        v = row.dropna().to_numpy()
        p = int(np.argmax(v))
        out[name] = {"r_age0": v[0], "peak": v[p], "peak_age": p,
                     "rise_to_peak_%": 100 * (v[p] / v[0] - 1),
                     "peak_to_last_%": 100 * (v[-1] / v[p] - 1)}
    return pd.DataFrame(out).T


def agreement(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return {"same label %": (a == b).mean() * 100, "ARI": adjusted_rand_score(a, b),
            "NMI": normalized_mutual_info_score(a, b)}


def compare(ref, new, tag):
    ct = pd.crosstab(pd.Series(ref, name="main"), pd.Series(new, name=tag)) \
        .reindex(index=GROUPS, columns=GROUPS, fill_value=0)
    log_table(ct, f"R3_crosstab_{tag}", 0)
    moves = int((((ref == "LS") & (new == "HD")) | ((ref == "HD") & (new == "LS"))).sum())
    return {**agreement(ref, new), "LS<->HD moves": moves,
            **{f"{g} %": np.mean(new == g) * 100 for g in GROUPS}}


def fit_and_assign(S, fit_idx, tag):
    """Elbow scan, then k = 3 fitted on fit_idx and assigned to all rows of S."""
    ds = S[:, :, None]
    log(f"Elbow scan ({tag}):")
    k_el = elbow_scan(ds)
    t0 = time.time()
    lab = tskm(3).fit(ds[fit_idx]).predict(ds)
    names = pd.Series(lab).map(names_by_level(S[:, 0], lab)).to_numpy()
    log(f"k = 3 fitted on {len(fit_idx):,} dyads and assigned to {len(S):,} ({time.time() - t0:.0f}s)")
    return names, k_el


def plot_panels(panels, path, ylabel, ncols=None):
    n = len(panels)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows), squeeze=False)
    for ax, (title, solid, dashed) in zip(axes.ravel(), panels):
        for g in GROUPS:
            if solid is not None and g in solid.index:
                ax.plot(solid.columns, solid.loc[g], color=COLORS[g], lw=2, label=f"{g}")
            if dashed is not None and g in dashed.index:
                ax.plot(dashed.columns, dashed.loc[g], color=COLORS[g], lw=1, ls="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Dyad age")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------
# Rebuilding intensity from the event tables
# ----------------------------------------------------------------------
def read_events(path, nodes):
    ne = pd.read_parquet(path, columns=["node_idx", "year", "contrib"])
    ne["node_idx"] = ne["node_idx"].astype("int64")
    ne["year"] = ne["year"].astype("int64")
    return ne[ne["node_idx"].isin(nodes)]


def node_cum(ne):
    nc = (ne.groupby(["node_idx", "year"], as_index=False)["contrib"].sum()
            .sort_values(["node_idx", "year"]))
    nc["cum"] = nc.groupby("node_idx")["contrib"].cumsum()
    return nc[["node_idx", "year", "cum"]]


def lower_bounded_cum(counts, graph):
    """max(cum counts, cum in-graph) per node and year, as in Stage W3."""
    g = graph.groupby(["node_idx", "year"])["contrib"].sum().rename("g")
    c = counts.groupby(["node_idx", "year"])["contrib"].sum().rename("c")
    m = pd.concat([g, c], axis=1).fillna(0.0).reset_index().sort_values(["node_idx", "year"])
    m["cum"] = np.maximum(m.groupby("node_idx")["g"].cumsum(), m.groupby("node_idx")["c"].cumsum())
    return m[["node_idx", "year", "cum"]]


def attach(left, nc, node_col, out_col):
    l = left.copy()
    l["node_idx"] = l[node_col].astype("int64")
    l["year"] = l["year"].astype("int64")
    m = pd.merge_asof(l.sort_values("year"), nc.sort_values("year"), on="year", by="node_idx",
                      direction="backward")
    m = m.drop(columns=["node_idx"]).rename(columns={"cum": out_col})
    return m.sort_values("row").reset_index(drop=True)


def build_skeleton(kd, ev):
    """One row per dyad and age (0..length-1) with the cumulative joint weight w."""
    pos = np.repeat(kd["pos"].to_numpy(), kd["len"].to_numpy())
    age = np.concatenate([np.arange(L) for L in kd["len"].to_numpy()])
    sk = pd.DataFrame({"pos": pos, "age": age})
    sk = sk.merge(kd[["pos", "a_idx", "b_idx", "first_year"]], on="pos", how="left")
    sk["year"] = (sk["first_year"] + sk["age"]).astype("int64")
    dy = (ev.groupby(PAIR + ["year"], as_index=False)["contrib"].sum()
            .sort_values(PAIR + ["year"]))
    dy["w"] = dy.groupby(PAIR)["contrib"].cumsum()
    sk = sk.merge(dy[PAIR + ["year", "w"]], on=PAIR + ["year"], how="left")
    sk = sk.sort_values(["pos", "age"]).reset_index(drop=True)
    sk["w"] = sk.groupby("pos")["w"].ffill()
    sk["row"] = np.arange(len(sk))
    return sk


def series_matrix(sk, nc, n, T):
    m = attach(sk, nc, "a_idx", "Wa")
    m = attach(m, nc, "b_idx", "Wb")
    denom = np.sqrt(m["Wa"].to_numpy() * m["Wb"].to_numpy())
    r = np.where(denom > 0, m["w"].to_numpy() / np.where(denom > 0, denom, 1), np.nan)
    R = np.full((n, T), np.nan)
    R[m["pos"].to_numpy(), m["age"].to_numpy()] = r
    return smooth(R)


def w_at_t0(rows, nc, node_col):
    left = rows[[node_col, "first_year"]].rename(columns={"first_year": "year"}).copy()
    left["row"] = np.arange(len(left))
    return attach(left, nc, node_col, "W")["W"].to_numpy()


# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=["W", "field", "career"], default=None)
    p.add_argument("--fit-sample", type=int, default=FIT_SAMPLE)
    p.add_argument("--force", action="store_true", help="recompute parts whose results already exist")
    args = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    do = lambda part: args.only in (None, part)  # noqa: E731
    done = lambda name: (not args.force) and os.path.exists(os.path.join(OUT_DIR, name))  # noqa: E731
    skipped = []

    try:
        run_dir = find_dir(f"run{RUN_SUFFIX}", RUN_DIR)
        v3_dir = find_dir("rq1_outcomes_v3_Wcorr", V3_DIR)
        if run_dir is None or v3_dir is None:
            raise FileNotFoundError("run_min5_age15_Wcorr or rq1_outcomes_v3_Wcorr not found; set them at the top.")
        events_dir = os.path.join(os.path.dirname(v3_dir), "dyad_events")
        final_dir = find_dir("node_events_final", NODE_EVENTS_FINAL)
        wc_dir = W_CORRECTION_DIR or (os.path.dirname(final_dir) if final_dir else "")
        log("ROUND 3 (paper 4a) -- output measure (A5), field (A6), career inputs")
        log(f"Run folder:          {run_dir}")
        log(f"Event tables:        {events_dir}")
        log(f"node_events_final:   {final_dir}")
        log(f"W correction folder: {wc_dir}")
        log(f"Output:              {OUT_DIR}")

        # ---------------- main run ----------------
        with open(os.path.join(run_dir, f"dyad_r_series{RUN_SUFFIX}.pkl"), "rb") as fh:
            series = pickle.load(fh)["series"]
        keys = list(series.keys())
        kd = pd.DataFrame(keys, columns=PAIR).astype("int64")
        kd["pos"] = np.arange(len(kd))
        kd["len"] = [len(np.ravel(series[k])) for k in keys]
        T = int(kd["len"].max())
        P = np.full((len(kd), T), np.nan)
        for i, k in enumerate(keys):
            s = np.asarray(series[k], dtype=float).ravel()
            P[i, :len(s)] = s
        del series
        assign = pd.read_csv(os.path.join(run_dir, f"dyad_cluster_assignments{RUN_SUFFIX}.csv"),
                             usecols=PAIR + ["cluster", "first_year"])
        kd = kd.merge(assign.astype({"a_idx": "int64", "b_idx": "int64"}), on=PAIR, how="left") \
               .sort_values("pos").reset_index(drop=True)
        if kd["cluster"].isna().any():
            raise ValueError("Some series have no row in the assignments file.")
        orig = kd["cluster"].map(names_by_level(P[:, 0], kd["cluster"].to_numpy())).to_numpy()
        n = len(kd)
        log(f"Dyads: {n:,}; shares (%): " + ", ".join(f"{g} {np.mean(orig == g) * 100:.1f}" for g in GROUPS)
            + "   [paper: LS 80.8, MR 16.8, HD 2.4]")
        fit_idx = (np.sort(np.random.default_rng(RANDOM_STATE).choice(n, args.fit_sample, replace=False))
                   if args.fit_sample and n > args.fit_sample else np.arange(n))
        main_means = per_age_means(P, orig, GROUPS)

        nodes = pd.unique(pd.concat([kd["a_idx"], kd["b_idx"]]))
        long = None
        if do("career") or do("W"):
            long = pd.read_csv(os.path.join(v3_dir, "rq1_outcomes_v3_long.csv"),
                               usecols=PAIR + ["role", "eid", "first_year", "W_t0", "partner_W_t0"])
            for c in PAIR:
                long[c] = long[c].astype("int64")
            ni = pd.read_csv(os.path.join(events_dir, "node_index.csv"), usecols=["node_idx", "element_id"])
            eid_of = dict(zip(ni["node_idx"].astype("int64"), ni["element_id"]))
            a_is_self = long["a_idx"].map(eid_of).to_numpy() == long["eid"].to_numpy()
            long["self_idx"] = np.where(a_is_self, long["a_idx"], long["b_idx"])
            long["partner_idx"] = np.where(a_is_self, long["b_idx"], long["a_idx"])
            nodes = pd.unique(np.concatenate([nodes, long["self_idx"].to_numpy(),
                                              long["partner_idx"].to_numpy()]))

        # ================= A5: measure of output =================
        if do("W") or do("career"):
            header("A5. MEASURE OF COLLABORATIVE OUTPUT")
            print("Loading joint works of the tau = 5 dyads ...")
            ev = pd.read_parquet(os.path.join(events_dir, "dyad_events"),
                                 columns=["a_idx", "b_idx", "year", "contrib"])
            for c in ["a_idx", "b_idx", "year"]:
                ev[c] = ev[c].astype("int64")
            ev = ev.merge(kd[PAIR], on=PAIR, how="inner")
            sk = build_skeleton(kd, ev)
            del ev

            print("Loading in-graph output (node_events) ...")
            graph = read_events(os.path.join(events_dir, "node_events"), nodes)
            versions = {}
            if final_dir:
                print("Loading final output (node_events_final) ...")
                versions["final"] = node_cum(read_events(final_dir, nodes))
            versions["ingraph"] = node_cum(graph)

            # ---- record counts without the completeness weights ----
            corr_dir = os.path.join(wc_dir, "node_events_corrected")
            summ_dir = os.path.join(wc_dir, "node_summary_corrected")
            table_path = os.path.join(wc_dir, "w_correction", "found_rate_table.csv")
            if all(os.path.exists(x) for x in [corr_dir, summ_dir, table_path]):
                print("Rebuilding record counts without the completeness weights ...")
                tab = pd.read_csv(table_path)
                p_of = {(str(r.period), int(r.depth)): float(r.p) for r in tab.itertuples()}
                depth = pd.read_parquet(summ_dir, columns=["node_idx", "depth"])
                depth = dict(zip(depth["node_idx"].astype("int64"), depth["depth"].astype(int)))
                cw = read_events(corr_dir, nodes)
                per = pd.cut(cw["year"], YEAR_BINS, labels=YEAR_LABELS).astype(str)
                dep = cw["node_idx"].map(depth)
                pv = np.array([p_of.get((pp, int(d)), np.nan) if pd.notna(d) else np.nan
                               for pp, d in zip(per, dep)])
                log(f"node_events_corrected: {len(cw):,} node-years; contrib stored as {cw['contrib'].dtype}")
                counts = cw["contrib"].to_numpy(dtype=float) * pv
                frac = np.abs(counts - np.round(counts))
                ok = ~np.isnan(frac)
                log("Record counts recovered from node_events_corrected x p(period, depth): distance to the "
                    "nearest whole number < 1e-6: {:.2f}%, < 1e-3: {:.2f}%, < 0.01: {:.2f}% of node-years "
                    "({:.2f}% without a weight)".format((frac[ok] < 1e-6).mean() * 100, (frac[ok] < 1e-3).mean() * 100,
                                                        (frac[ok] < 0.01).mean() * 100, np.isnan(pv).mean() * 100))
                off = ok & (frac >= 1e-3)
                if off.any():
                    log(f"Node-years at least 1e-3 from a whole number: {int(off.sum()):,}; their recovered count: "
                        f"median {np.median(counts[off]):.2f}, p90 {np.quantile(counts[off], .9):.2f}; "
                        f"distance: median {np.median(frac[off]):.3f}, max {frac[off].max():.3f}")
                    dd = pd.DataFrame({"period": per[off].to_numpy(), "depth": dep[off].to_numpy()})
                    log("  ... by period (rows) and depth (columns):")
                    log(pd.crosstab(dd["period"], dd["depth"]).reindex(YEAR_LABELS).fillna(0).astype(int).to_string())
                small = ok & (frac < 1e-6)
                if small.any() and off.any():
                    log(f"  for comparison, median recovered count of exact node-years: {np.median(counts[small]):.2f}")
                if (frac[ok] < 1e-3).mean() < 0.99:
                    log("WARNING: more than 1% of the recovered counts are not whole numbers -- the weights used by "
                        "Stage W2 differ from found_rate_table.csv. 'noweights' is skipped. Send this report.")
                else:
                    cw = cw.assign(contrib=np.round(counts))[~np.isnan(pv)]
                    versions["noweights"] = lower_bounded_cum(cw, graph)
                del cw
            else:
                log("node_events_corrected / node_summary_corrected / found_rate_table.csv not found "
                    f"under {wc_dir} -- 'noweights' is skipped (set W_CORRECTION_DIR at the top).")
            del graph

            # ---- career inputs ----
            if long is not None:
                out = long[PAIR + ["role"]].copy()
                for v, nc in versions.items():
                    out[f"W_t0_{v}"] = w_at_t0(long, nc, "self_idx")
                    out[f"partner_W_t0_{v}"] = w_at_t0(long, nc, "partner_idx")
                out.to_csv(os.path.join(OUT_DIR, "career_W_alt.csv"), index=False)
                log(f"\nCareer table: W at t0 under {list(versions)} written to career_W_alt.csv "
                    f"({len(out):,} rows)")
                if "final" in versions:
                    for own, ref in [("W_t0_final", "W_t0"), ("partner_W_t0_final", "partner_W_t0")]:
                        rel = (out[own] - long[ref]).abs() / long[ref].abs().clip(lower=1e-9)
                        log(f"  check {own} vs v3 {ref}: identical (rel. diff < 1e-6) for "
                            f"{(rel < 1e-6).mean() * 100:.1f}% of rows")
                for v in versions:
                    if v != "final":
                        ratio = (out[f"W_t0_{v}"] / long["W_t0"]).replace([np.inf, -np.inf], np.nan)
                        log(f"  median ratio {v} / final W at t0: own {ratio.median():.2f}; by role: " +
                            ", ".join(f"{r} {ratio[long['role'] == r].median():.2f}" for r in ["junior", "senior"]))

            # ---- trajectories and clusters ----
            if do("W"):
                S = {}
                for v, nc in versions.items():
                    print(f"Building trajectories with the {v} output ...")
                    S[v] = series_matrix(sk, nc, n, T)
                if "final" in S:
                    obs = np.isfinite(P)
                    d = (np.abs(S["final"] - P) / np.abs(P).clip(min=1e-12))[obs]
                    log(f"\nCHECK: trajectories rebuilt with the final output vs the stored series: "
                        f"identical (rel. diff < 1e-6) for {np.mean(d < 1e-6) * 100:.2f}% of "
                        f"{obs.sum():,} values; median rel. diff {np.nanmedian(d):.1e}; "
                        f"max rel. diff {np.nanmax(d):.1e}")
                summary, panels = {}, [("main (final W)", main_means, None)]
                todo = []
                for x in ["noweights", "ingraph"]:
                    if x not in S:
                        continue
                    if done(f"R3_trajectories_{x}.csv"):
                        skipped.append(f"{x} clustering")
                        log(f"\n-- {x}: results already in {OUT_DIR} (R3_*_{x}.csv) -- skipped (use --force to redo)")
                    else:
                        todo.append(x)
                for v in todo:
                    log(f"\n-- {v} --")
                    Sv = S[v]
                    bad = ~np.isfinite(Sv[:, 0])
                    if bad.any():
                        log(f"NOTE: {int(bad.sum()):,} dyads without a finite intensity at age 0 are set aside.")
                    names, k_el = fit_and_assign(np.where(np.isfinite(Sv), Sv, np.nan), fit_idx, v)
                    row = compare(orig, names, v)
                    row["elbow k"] = k_el
                    summary[v] = row
                    m = per_age_means(Sv, names, GROUPS)
                    log_table(describe_means(m), f"R3_trajectories_{v}")
                    ratio = np.nanmedian(Sv[:, 0] / P[:, 0])
                    log(f"Median ratio of intensity at age 0, {v} / final: {ratio:.2f}")
                    panels.append((f"{v} W", m, per_age_means(Sv, orig, GROUPS)))
                log_table(describe_means(main_means), "R3_trajectories_main")
                if summary:
                    log("")
                    log_table(pd.DataFrame(summary).T, "R3_W_summary" + ("" if not skipped else "_" + "_".join(todo)))
                    log("Reference: re-fitting with the final W on the same sample gives 99.7% same label, "
                        "ARI 0.994 (round 1, baseline).")
                if todo:
                    plot_panels(panels, os.path.join(OUT_DIR, "R3_W_means" + ("" if not skipped else "_" + "_".join(todo))
                                                     + ".png"), r"Mean smoothed $r_{ij}$")

                try:
                    old_dir = None if skipped else find_dir(f"run{OLD_RUN_SUFFIX}", "")
                except FileNotFoundError as ex:
                    old_dir = None
                    log(f"\nOld in-graph run not compared: {str(ex).splitlines()[0]}")
                if old_dir:
                    old_path = os.path.join(old_dir, f"dyad_cluster_assignments{OLD_RUN_SUFFIX}.csv")
                    old_pkl = os.path.join(old_dir, f"dyad_r_series{OLD_RUN_SUFFIX}.pkl")
                    if os.path.exists(old_path) and os.path.exists(old_pkl):
                        with open(old_pkl, "rb") as fh:
                            os_ = pickle.load(fh)["series"]
                        ok = pd.DataFrame(list(os_.keys()), columns=PAIR).astype("int64")
                        ok["r0"] = [float(np.ravel(os_[k])[0]) for k in os_.keys()]
                        del os_
                        oa = pd.read_csv(old_path, usecols=PAIR + ["cluster"]).astype({"a_idx": "int64", "b_idx": "int64"})
                        ok = ok.merge(oa, on=PAIR)
                        ok["old"] = ok["cluster"].map(names_by_level(ok["r0"], ok["cluster"]))
                        mm = kd[PAIR].assign(main=orig).merge(ok[PAIR + ["old"]], on=PAIR)
                        log(f"\nOld in-graph run ({old_dir}): {len(mm):,} dyads in common")
                        log_table(pd.DataFrame({"old in-graph run vs main": compare(mm["main"].to_numpy(),
                                                                                    mm["old"].to_numpy(),
                                                                                    "old_ingraph_run")}).T,
                                  "R3_old_run_agreement")

        # ================= A6: field =================
        if do("field") and done("R3_cscore_agreement.csv"):
            skipped.append("field")
            log(f"\nA6 (research field): results already in {OUT_DIR} -- skipped (use --force to redo)")
        elif do("field"):
            header("A6. RESEARCH FIELD")
            cs_path = find_file("cs_relevance_nodes.csv", CS_CACHE)
            if cs_path is None:
                log("cs_relevance_nodes.csv not found (written by the within-field script) -- A6 skipped. "
                    "Set CS_CACHE at the top.")
            else:
                cs = pd.read_csv(cs_path)
                cs = dict(zip(cs["node_idx"].astype("int64"), cs["cs"]))
                ca = kd["a_idx"].map(cs).astype(float)
                cb = kd["b_idx"].map(cs).astype(float)
                log(f"CS relevance: {cs_path}; missing for {np.mean(ca.isna() | cb.isna()) * 100:.1f}% of dyads "
                    f"(missing -> 0, as in the paper)")
                ca, cb = ca.fillna(0.0), cb.fillna(0.0)
                cs_mean = ((ca + cb) / 2).to_numpy()
                cuts = np.quantile(cs_mean, [0.25, 0.5, 0.75])
                log(f"Quartile cut-offs of the dyad's mean CS relevance: {cuts[0]:.1f} / {cuts[1]:.1f} / "
                    f"{cuts[2]:.1f}   [paper: {' / '.join(str(c) for c in PAPER_CS_CUTS)}]")
                q = np.digitize(cs_mean, cuts, right=True)
                core = ((ca >= cuts[2]) & (cb >= cuts[2])).to_numpy()
                strata = {STRATA[i]: q == i for i in range(4)}
                strata["CS core"] = core
                ct = pd.DataFrame({s: pd.Series(orig[m]).value_counts().reindex(GROUPS, fill_value=0)
                                   for s, m in strata.items()}).T
                ct["n"] = ct.sum(axis=1)
                log_table(ct, "R3_field_counts", 0)
                log_table(ct[GROUPS].div(ct["n"], axis=0) * 100, "R3_field_row_pct", 1)
                panels, rows = [], {}
                for s, m in strata.items():
                    means = per_age_means(P[m], orig[m], GROUPS)
                    panels.append((f"{s} (n={int(m.sum()):,})", means, main_means))
                    d = describe_means(means)
                    for g in d.index:
                        rows[(s, g)] = d.loc[g]
                log_table(pd.DataFrame(rows).T, "R3_field_trajectories")
                plot_panels(panels, os.path.join(OUT_DIR, "R3_field_means.png"),
                            r"Mean smoothed $r_{ij}$", ncols=3)

                # ---- re-clustering the CS core alone ----
                log(f"\n-- CS core re-clustered on its own ({int(core.sum()):,} dyads) --")
                Pc, oc = P[core], orig[core]
                nc_ = len(Pc)
                fi = (np.sort(np.random.default_rng(RANDOM_STATE).choice(nc_, args.fit_sample, replace=False))
                      if args.fit_sample and nc_ > args.fit_sample else np.arange(nc_))
                names, k_el = fit_and_assign(Pc, fi, "cscore")
                row = compare(oc, names, "cscore")
                row["elbow k"] = k_el
                log_table(pd.DataFrame({"CS core re-clustered vs main": row}).T, "R3_cscore_agreement")
                mc = per_age_means(Pc, names, GROUPS)
                log_table(describe_means(mc), "R3_cscore_trajectories")
                plot_panels([("CS core: own clusters (solid) vs main labels (dashed)", mc,
                              per_age_means(Pc, oc, GROUPS))],
                            os.path.join(OUT_DIR, "R3_cscore_means.png"), r"Mean smoothed $r_{ij}$")
    finally:
        name = "round3_report_rerun.txt" if skipped else "round3_report.txt"
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved {name} to {OUT_DIR}")


if __name__ == "__main__":
    main()