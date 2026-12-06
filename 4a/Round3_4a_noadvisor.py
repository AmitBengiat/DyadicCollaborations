#!/usr/bin/env python3
"""
Paper 4a -- Round 3 WITHOUT the advisor-advisee pairs (TPFG, adv_theta).

Robustness of the lifecycle clusters (tau = 5, 145,604 dyads) to
  A5  the measure of collaborative output   -> Appendix "Measure of Collaborative Output"
  A6  the research field                    -> Appendix "Research Field"
and
  ETA the eta squared of BFS depth vs. the lifecycle clusters -> Section 3.3
      (with the corrected output and with the in-graph output).

The career inputs of the old round 3 are removed (career analysis dropped).
The comparison with the old in-graph run (with advisors) is removed.

A5  The trajectories of the no-advisor tau = 5 dyads are rebuilt from the
    event tables with three measures of each partner's output W:
      final      corrected output (node_events_final). Built-in check: must
                 reproduce the stored series exactly.
      noweights  record-based output WITHOUT the completeness weights
                 (counts recovered from node_events_corrected x p(period, depth),
                 must be whole numbers; same in-graph lower bound).
      ingraph    output summed over the network's edges (node_events).
    Baseline: k = 3 re-fitted on the stored (final) series with the same
    30,000-dyad sample and assigned to all dyads, to separate the effect of
    fitting on a sample from the effect of the output measure.
    For noweights and ingraph: elbow scan, k = 3 fitted on the same sample,
    assigned to all dyads, agreement with the main clusters, shares, mean
    trajectories, one figure each.

A6  Quartiles of the partners' mean CS-relevance score and the CS core
    (both partners at or above the upper cut-off): shares and mean
    trajectories per stratum; the CS core re-clustered on its own.

ETA Kruskal-Wallis eta squared, (H - k + 1) / (n - k), of the dyad's BFS
    depth across the clusters, for three definitions of the dyad's depth
    (max, min, sum of the partners' depths), with the main clusters
    (corrected W) and with the clusters obtained with the in-graph and the
    no-weights output. Plus depth-pair x cluster row percentages.

Inputs (found automatically; set at the top if the search fails):
  series       run_min5_age15_Wcorr\\dyad_r_series_min5_age15_Wcorr.pkl  (188,099, with advisors)
  first_year   run_min5_age15_Wcorr\\dyad_cluster_assignments_min5_age15_Wcorr.csv
  clusters     4a\\noadvisor_sweep_age15_Wcorr\\min05\\dyad_cluster_assignments.csv (145,604)
  events       dyad_events\\ (with dyad_events\\ and node_events\\ inside)
  W            node_events_final, node_events_corrected, node_summary_corrected,
               w_correction\\found_rate_table.csv
  CS           cs_relevance_nodes.csv
No Neo4j. Put this file in the 4a folder and press Run in PyCharm
(optional: --only W / field; --force refits everything).

RE-RUNS: every k-means fit saves its labels (R3_labels_*.csv). Pressing Run
again loads them instead of refitting, and the full report is rebuilt.

RUNTIME: about 2 hours (two elbow scans for A5, one for the CS core; four
DTW fits).

FIGURES (Nov 2026): paper style (Google colours, grid, bold axis labels of size 14,
larger legend, ages 0-15); the numbers behind each figure are saved as
R3_*_noadvisor_data.csv. With the saved R3_labels_*.csv nothing is refitted.

Output (folder round3_4a_noadvisor/ next to this script):
  round3_noadvisor_report.txt                     <- send this
  R3_W_means_noweights_noadvisor.png              <- send for verification
  R3_W_means_ingraph_noadvisor.png                <- send for verification
  R3_field_means_noadvisor.png                    <- send for verification
  R3_cscore_means_noadvisor.png                   <- send for verification
  *.csv tables, R3_labels_*.csv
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
from matplotlib.ticker import MultipleLocator
from scipy.stats import kruskal
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR      = os.path.join(SCRIPT_DIR, "round3_4a_noadvisor")

# Leave empty to search the project folder
RUN_DIR           = r""   # run_min5_age15_Wcorr
NOADVISOR_ASSIGN  = r""   # default: <this folder>\noadvisor_sweep_age15_Wcorr\min05\dyad_cluster_assignments.csv
DYAD_EVENTS_DIR   = r""   # the dyad_events folder that contains dyad_events\ and node_events\
V3_DIR            = r""   # rq1_outcomes_v3_Wcorr (fallback: its parent folder holds dyad_events\)
NODE_EVENTS_FINAL = r""   # node_events_final
W_CORRECTION_DIR  = r""   # folder with node_events_corrected\, node_summary_corrected\, w_correction\
CS_CACHE          = r""   # cs_relevance_nodes.csv

RUN_SUFFIX = "_min5_age15_Wcorr"

# Same settings as Dyad_lifecycle_cluster.py and round 1
K_RANGE           = range(1, 9)
RANDOM_STATE      = 42
N_JOBS            = -1
ELBOW_SAMPLE_SIZE = 5_000
ALPHA             = 0.3
FIT_SAMPLE        = 30_000

YEAR_BINS   = [0, 1989, 1999, 2004, 2009, 2014, 2019, 2100]
YEAR_LABELS = ["<1990", "1990-99", "2000-04", "2005-09", "2010-14", "2015-19", "2020+"]
OLD_CS_CUTS = (29.4, 70.1, 95.9)   # old run, WITH advisors (for reference only)

# Expected values of the no-advisor clustering (noadvisor_report.txt)
EXPECTED = {"LS": (82.1, 0.0071), "MR": (16.0, 0.0563), "HD": (1.9, 0.2456)}

PAIR   = ["a_idx", "b_idx"]
GROUPS = ["LS", "MR", "HD"]
COLORS = {"LS": "#4285F4", "MR": "#34A853", "HD": "#EA4335"}   # Google colours, as in the paper
# ---- paper style (Ariel's comments, Nov 2026) ----
GOOGLE = {"blue": "#4285F4", "red": "#EA4335", "yellow": "#FBBC05", "green": "#34A853"}
LABEL_FONT = dict(fontsize=14, fontweight="bold")


def style_ax(ax, T=16, xlabel=True):
    ax.set_xlim(0, T - 1)
    ax.grid(True, color="0.85", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=12)
    ax.spines[["top", "right"]].set_visible(False)

STRATA = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)", "CS core"]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events",
             "node_events", "node_events_corrected", "node_summary_corrected"}

ALT_TITLE = {"noweights": "Record-based W without completeness weights",
             "ingraph": "In-graph W"}
ALT_FIG   = {"noweights": "R3_W_means_noweights_noadvisor.png",
             "ingraph": "R3_W_means_ingraph_noadvisor.png"}
PART_NAME = {"main": "main clusters (corrected W)",
             "noweights": "clusters with W without weights",
             "ingraph": "clusters with in-graph W"}

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
REP = []
FORCE = False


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
# Locating inputs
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


def locate_events_dir():
    if DYAD_EVENTS_DIR:
        if os.path.isdir(DYAD_EVENTS_DIR):
            return DYAD_EVENTS_DIR
        raise FileNotFoundError(f"{DYAD_EVENTS_DIR} (DYAD_EVENTS_DIR) does not exist.")
    try:
        d = find_dir("dyad_events")
    except FileNotFoundError:
        d = None
    if d and os.path.isdir(os.path.join(d, "node_events")):
        return d
    v3 = find_dir("rq1_outcomes_v3_Wcorr", V3_DIR)
    if v3:
        d = os.path.join(os.path.dirname(v3), "dyad_events")
        if os.path.isdir(d):
            return d
    raise FileNotFoundError("The dyad_events folder was not found -- set DYAD_EVENTS_DIR at the top.")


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
    order = (pd.Series(np.asarray(values_at_age0, dtype=float)).groupby(np.asarray(labels)).mean()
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
    ref, new = np.asarray(ref), np.asarray(new)
    ct = pd.crosstab(pd.Series(ref, name="main"), pd.Series(new, name=tag)) \
        .reindex(index=GROUPS, columns=GROUPS, fill_value=0)
    log_table(ct, f"R3_crosstab_{tag}", 0)
    moves = int((((ref == "LS") & (new == "HD")) | ((ref == "HD") & (new == "LS"))).sum())
    return {**agreement(ref, new), "LS<->HD moves": moves,
            **{f"{g} %": np.mean(new == g) * 100 for g in GROUPS}}


def fit_or_load(S, fit_idx, tag, keys, elbow=True):
    """Elbow scan (optional), k = 3 fitted on fit_idx and assigned to all rows of S.
    Labels are saved; on a re-run they are loaded instead of refitting."""
    keys = keys[PAIR].reset_index(drop=True)
    path = os.path.join(OUT_DIR, f"R3_labels_{tag}.csv")
    if os.path.exists(path) and not FORCE:
        df = pd.read_csv(path)
        if len(df) == len(keys) and (df[PAIR].to_numpy() == keys.to_numpy()).all():
            k_el = df["elbow_k"].iloc[0]
            log(f"{tag}: labels loaded from {os.path.basename(path)} (use --force to refit)")
            return df["label"].to_numpy(), (None if pd.isna(k_el) else int(k_el))
        log(f"{tag}: saved labels do not match the dyads -- refitting")
    S = np.where(np.isfinite(S), S, np.nan)
    ds = S[:, :, None]
    k_el = None
    if elbow:
        log(f"Elbow scan ({tag}):")
        k_el = elbow_scan(ds)
    t0 = time.time()
    lab = tskm(3).fit(ds[fit_idx]).predict(ds)
    names = pd.Series(lab).map(names_by_level(S[:, 0], lab)).to_numpy()
    log(f"{tag}: k = 3 fitted on {len(fit_idx):,} dyads and assigned to {len(S):,} "
        f"({time.time() - t0:.0f}s)")
    out = keys.copy()
    out["label"] = names
    out["elbow_k"] = k_el
    out.to_csv(path, index=False)
    return names, k_el


def kw_eta2(values, labels):
    values, labels = np.asarray(values, dtype=float), np.asarray(labels)
    groups = [values[labels == g] for g in pd.unique(labels)]
    groups = [g for g in groups if len(g)]
    k, n = len(groups), sum(len(g) for g in groups)
    try:
        H, p = kruskal(*groups)
    except ValueError:            # all values identical
        return 0.0, 0.0, 1.0
    return (H - k + 1) / (n - k), H, p


def plot_panels(panels, path, ylabel, ncols=None):
    """Panels of mean trajectories; solid = the panel's clusters, dashed = reference.
    The numbers behind the figure are saved next to it (<name>_data.csv)."""
    n = len(panels)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.6 * nrows), squeeze=False, sharey=True)
    rows = []
    for ax, (title, solid, dashed) in zip(axes.ravel(), panels):
        for kind, df, ls, lw in [("solid", solid, "-", 2.5), ("dashed", dashed, "--", 1.6)]:
            if df is None:
                continue
            for g in GROUPS:
                if g in df.index:
                    ax.plot(df.columns, df.loc[g], color=COLORS[g], lw=lw, ls=ls,
                            label=g if kind == "solid" else None)
                    rows += [{"panel": title, "line": kind, "cluster": g, "age": int(a_), "mean": float(v)}
                             for a_, v in zip(df.columns, df.loc[g])]
        if title:
            ax.set_title(title, fontsize=13)
        ax.xaxis.set_major_locator(MultipleLocator(3))
        ax.set_xlabel("Dyad age (years)", **LABEL_FONT)
        style_ax(ax)
        ax.set_ylim(bottom=0)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, **LABEL_FONT)
    axes[0, 0].legend(frameon=False, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(path.replace(".png", "_data.csv"), index=False)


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


# ----------------------------------------------------------------------
# Loading the no-advisor tau = 5 sample
# ----------------------------------------------------------------------
def load_main(run_dir, assign_path):
    na = pd.read_csv(assign_path)
    missing = [c for c in PAIR + ["cluster"] if c not in na.columns]
    if missing:
        raise ValueError(f"{assign_path} has no column(s) {missing}; its columns: {list(na.columns)}")
    na = na[PAIR + ["cluster"]].copy()
    na[PAIR] = na[PAIR].astype("int64")
    # Dyads are matched regardless of the order of the two partners; the
    # orientation of the stored series (= that of the event tables) is kept.
    ua = np.minimum(na["a_idx"], na["b_idx"]).to_numpy()
    ub = np.maximum(na["a_idx"], na["b_idx"]).to_numpy()
    if pd.DataFrame({"u": ua, "v": ub}).duplicated().any():
        raise ValueError("The no-advisor assignments file contains duplicated dyads.")
    lookup = dict(zip(zip(ua, ub), na["cluster"]))
    same_order = 0

    with open(os.path.join(run_dir, f"dyad_r_series{RUN_SUFFIX}.pkl"), "rb") as fh:
        series = pickle.load(fh)["series"]
    log(f"Stored series (with advisors): {len(series):,}; no-advisor assignments: {len(na):,}")
    keys, clus = [], []
    for k in series.keys():
        a, b = int(k[0]), int(k[1])
        u = (min(a, b), max(a, b))
        if u in lookup:
            keys.append(k)
            clus.append(lookup[u])
    if len(keys) != len(na):
        raise ValueError(f"{len(na) - len(keys):,} dyads of the assignments file have no stored series "
                         f"(even when the order of the partners is ignored).")
    in_file = set(zip(na["a_idx"], na["b_idx"]))
    same_order = sum((int(k[0]), int(k[1])) in in_file for k in keys)
    log(f"Matched {len(keys):,} dyads; {same_order:,} in the same partner order as in the assignments file, "
        f"{len(keys) - same_order:,} reversed (the order of the stored series is kept)")

    kd = pd.DataFrame([(int(k[0]), int(k[1])) for k in keys], columns=PAIR)
    kd["pos"] = np.arange(len(kd))
    kd["len"] = [len(np.ravel(series[k])) for k in keys]
    T = int(kd["len"].max())
    P = np.full((len(kd), T), np.nan)
    for i, k in enumerate(keys):
        s = np.asarray(series[k], dtype=float).ravel()
        P[i, :len(s)] = s
    del series
    kd["cluster"] = clus

    fy = pd.read_csv(os.path.join(run_dir, f"dyad_cluster_assignments{RUN_SUFFIX}.csv"),
                     usecols=PAIR + ["first_year"])
    fy[PAIR] = fy[PAIR].astype("int64")
    kd = kd.merge(fy, on=PAIR, how="left").sort_values("pos").reset_index(drop=True)
    if kd["first_year"].isna().any():
        raise ValueError(f"{int(kd['first_year'].isna().sum()):,} dyads have no first_year.")
    kd["first_year"] = kd["first_year"].astype("int64")
    orig = pd.Series(kd["cluster"].to_numpy()).map(
        names_by_level(P[:, 0], kd["cluster"].to_numpy())).to_numpy()
    return kd, P, orig, T


# ----------------------------------------------------------------------
def main():
    global FORCE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=["W", "field"], default=None)
    p.add_argument("--fit-sample", type=int, default=FIT_SAMPLE)
    p.add_argument("--force", action="store_true", help="refit even if saved labels exist")
    args = p.parse_args()
    FORCE = args.force
    os.makedirs(OUT_DIR, exist_ok=True)
    do = lambda part: args.only in (None, part)  # noqa: E731

    try:
        run_dir = find_dir(f"run{RUN_SUFFIX}", RUN_DIR)
        if run_dir is None:
            raise FileNotFoundError(f"run{RUN_SUFFIX} not found; set RUN_DIR at the top.")
        assign_path = NOADVISOR_ASSIGN or os.path.join(SCRIPT_DIR, "noadvisor_sweep_age15_Wcorr",
                                                       "min05", "dyad_cluster_assignments.csv")
        if not os.path.exists(assign_path):
            raise FileNotFoundError(f"{assign_path} not found; set NOADVISOR_ASSIGN at the top.")

        log("ROUND 3 (paper 4a) WITHOUT the advisor-advisee pairs -- output measure (A5), "
            "field (A6), eta squared of BFS depth")
        log(f"Run folder:   {run_dir}")
        log(f"Assignments:  {assign_path}")
        log(f"Output:       {OUT_DIR}")

        kd, P, orig, T = load_main(run_dir, assign_path)
        n = len(kd)
        shares = {g: np.mean(orig == g) * 100 for g in GROUPS}
        r0 = {g: np.nanmean(P[orig == g, 0]) for g in GROUPS}
        log(f"Dyads: {n:,}; series length up to {T}")
        log("Shares (%): " + ", ".join(f"{g} {shares[g]:.1f}" for g in GROUPS)
            + "; mean r at age 0: " + ", ".join(f"{g} {r0[g]:.4f}" for g in GROUPS))
        ok = all(round(shares[g], 1) == EXPECTED[g][0] and round(r0[g], 4) == EXPECTED[g][1] for g in GROUPS)
        log("Sanity check against noadvisor_report.txt (LS 82.1/0.0071, MR 16.0/0.0563, HD 1.9/0.2456): "
            + ("OK" if ok else "MISMATCH -- send this report before using the results"))

        fit_idx = (np.sort(np.random.default_rng(RANDOM_STATE).choice(n, args.fit_sample, replace=False))
                   if args.fit_sample and n > args.fit_sample else np.arange(n))
        main_means = per_age_means(P, orig, GROUPS)
        nodes = pd.unique(pd.concat([kd["a_idx"], kd["b_idx"]]))
        labels = {"main": orig}

        final_dir = find_dir("node_events_final", NODE_EVENTS_FINAL)
        wc_dir = W_CORRECTION_DIR or (os.path.dirname(final_dir) if final_dir else "")
        summ_dir = os.path.join(wc_dir, "node_summary_corrected") if wc_dir else ""
        depth = None
        if summ_dir and os.path.isdir(summ_dir):
            dd = pd.read_parquet(summ_dir, columns=["node_idx", "depth"])
            depth = dict(zip(dd["node_idx"].astype("int64"), dd["depth"].astype(int)))
            del dd

        # ================= A5: measure of output =================
        if do("W"):
            header("A5. MEASURE OF COLLABORATIVE OUTPUT")
            events_dir = locate_events_dir()
            log(f"Event tables:        {events_dir}")
            log(f"node_events_final:   {final_dir}")
            log(f"W correction folder: {wc_dir}")

            print("Loading joint works of the dyads ...")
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
            table_path = os.path.join(wc_dir, "w_correction", "found_rate_table.csv")
            if depth is not None and os.path.isdir(corr_dir) and os.path.exists(table_path):
                print("Rebuilding record counts without the completeness weights ...")
                tab = pd.read_csv(table_path)
                p_of = {(str(r.period), int(r.depth)): float(r.p) for r in tab.itertuples()}
                cw = read_events(corr_dir, nodes)
                per = pd.cut(cw["year"], YEAR_BINS, labels=YEAR_LABELS).astype(str)
                dep = cw["node_idx"].map(depth)
                pv = np.array([p_of.get((pp, int(d)), np.nan) if pd.notna(d) else np.nan
                               for pp, d in zip(per, dep)])
                counts = cw["contrib"].to_numpy(dtype=float) * pv
                frac = np.abs(counts - np.round(counts))
                okv = ~np.isnan(frac)
                log("Record counts recovered from node_events_corrected x p(period, depth): distance to the "
                    "nearest whole number < 1e-6: {:.2f}%, < 1e-3: {:.2f}% of node-years ({:.2f}% without a "
                    "weight)".format((frac[okv] < 1e-6).mean() * 100, (frac[okv] < 1e-3).mean() * 100,
                                     np.isnan(pv).mean() * 100))
                if (frac[okv] < 1e-3).mean() < 0.99:
                    log("WARNING: more than 1% of the recovered counts are not whole numbers -- "
                        "'noweights' is skipped. Send this report.")
                else:
                    cw = cw.assign(contrib=np.round(counts))[~np.isnan(pv)]
                    versions["noweights"] = lower_bounded_cum(cw, graph)
                del cw
            else:
                log(f"node_events_corrected / node_summary_corrected / found_rate_table.csv not found under "
                    f"{wc_dir} -- 'noweights' is skipped (set W_CORRECTION_DIR at the top).")
            del graph

            S = {}
            for v, nc in versions.items():
                print(f"Building trajectories with the {v} output ...")
                S[v] = series_matrix(sk, nc, n, T)
            del sk
            if "final" in S:
                obs = np.isfinite(P)
                d = (np.abs(S["final"] - P) / np.abs(P).clip(min=1e-12))[obs]
                log(f"\nCHECK: trajectories rebuilt with the final output vs the stored series: identical "
                    f"(rel. diff < 1e-6) for {np.mean(d < 1e-6) * 100:.2f}% of {obs.sum():,} values; "
                    f"max rel. diff {np.nanmax(d):.1e}")

            summary = {}
            log("\n-- baseline: corrected W, k = 3 re-fitted on the same sample --")
            base, _ = fit_or_load(P, fit_idx, "baseline_final", kd, elbow=False)
            summary["baseline (corrected W, sample fit)"] = compare(orig, base, "baseline_final")

            for v in ["noweights", "ingraph"]:
                if v not in S:
                    continue
                log(f"\n-- {v} --")
                Sv = S[v]
                bad = ~np.isfinite(Sv[:, 0])
                if bad.any():
                    log(f"NOTE: {int(bad.sum()):,} dyads without a finite intensity at age 0.")
                names, k_el = fit_or_load(Sv, fit_idx, v, kd)
                row = compare(orig, names, v)
                row["elbow k"] = k_el
                summary[v] = row
                labels[v] = names
                m = per_age_means(Sv, names, GROUPS)
                log_table(describe_means(m), f"R3_trajectories_{v}")
                log(f"Median ratio of intensity at age 0, {v} / corrected: {np.nanmedian(Sv[:, 0] / P[:, 0]):.2f}")
                plot_panels([("Corrected W (main clusters)", main_means, None),
                             (ALT_TITLE[v], m, per_age_means(Sv, orig, GROUPS))],
                            os.path.join(OUT_DIR, ALT_FIG[v]), r"Mean smoothed $r_{ij}$")

            log("")
            log_table(describe_means(main_means), "R3_trajectories_main")
            log_table(pd.DataFrame(summary).T, "R3_W_summary")
            log("Read each row against the baseline row: the baseline shows how much agreement is lost "
                "only by fitting on a sample.")
            del S

        # ================= ETA: BFS depth vs clusters =================
        header("ETA SQUARED OF BFS DEPTH vs. LIFECYCLE CLUSTERS (Section 3.3)")
        if depth is None:
            log("node_summary_corrected not found -- eta squared skipped (set W_CORRECTION_DIR at the top).")
        else:
            da = kd["a_idx"].map(depth).to_numpy(dtype=float)
            db = kd["b_idx"].map(depth).to_numpy(dtype=float)
            okd = np.isfinite(da) & np.isfinite(db)
            log(f"Depth known for both partners: {okd.mean() * 100:.2f}% of {n:,} dyads")
            defs = {"max depth": np.fmax(da, db), "min depth": np.fmin(da, db), "sum of depths": da + db}
            rows = {}
            for tag, lab in labels.items():
                for dn, var in defs.items():
                    e, H, pval = kw_eta2(var[okd], np.asarray(lab)[okd])
                    rows[(PART_NAME[tag], dn)] = {"eta2": e, "H": H, "p": pval, "n": int(okd.sum())}
            log_table(pd.DataFrame(rows).T, "R3_eta2_depth", 5)
            log("Old values in the paper (WITH advisors): in-graph 0.018, corrected < 0.001.")
            pair = np.where(okd, [f"{int(a)}-{int(b)}" if okd_ else "" for a, b, okd_ in
                                  zip(np.fmin(np.nan_to_num(da), np.nan_to_num(db)),
                                      np.fmax(np.nan_to_num(da), np.nan_to_num(db)), okd)], "")
            for tag, lab in labels.items():
                ct = pd.crosstab(pd.Series(pair[okd], name="depth pair (min-max)"),
                                 pd.Series(np.asarray(lab)[okd], name="cluster")).reindex(columns=GROUPS, fill_value=0)
                ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
                ct_pct["n"] = ct.sum(axis=1)
                log(f"\n{PART_NAME[tag]}:")
                log_table(ct_pct, f"R3_depthpair_{tag}", 1)

        # ================= A6: field =================
        if do("field"):
            header("A6. RESEARCH FIELD")
            cs_path = find_file("cs_relevance_nodes.csv", CS_CACHE)
            if cs_path is None:
                log("cs_relevance_nodes.csv not found -- A6 skipped. Set CS_CACHE at the top.")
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
                    f"{cuts[2]:.1f}   [old run with advisors: {' / '.join(str(c) for c in OLD_CS_CUTS)}]")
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
                    panels.append((f"{s} (n = {int(m.sum()):,})", means, main_means))
                    dsc = describe_means(means)
                    for g in dsc.index:
                        rows[(s, g)] = dsc.loc[g]
                log_table(pd.DataFrame(rows).T, "R3_field_trajectories")
                plot_panels(panels, os.path.join(OUT_DIR, "R3_field_means_noadvisor.png"),
                            r"Mean smoothed $r_{ij}$", ncols=3)

                log(f"\n-- CS core re-clustered on its own ({int(core.sum()):,} dyads) --")
                Pc, oc = P[core], orig[core]
                nc_ = len(Pc)
                fi = (np.sort(np.random.default_rng(RANDOM_STATE).choice(nc_, args.fit_sample, replace=False))
                      if args.fit_sample and nc_ > args.fit_sample else np.arange(nc_))
                names, k_el = fit_or_load(Pc, fi, "cscore", kd.loc[core])
                row = compare(oc, names, "cscore")
                row["elbow k"] = k_el
                log_table(pd.DataFrame({"CS core re-clustered vs main": row}).T, "R3_cscore_agreement")
                mc = per_age_means(Pc, names, GROUPS)
                log_table(describe_means(mc), "R3_cscore_trajectories")
                plot_panels([("", mc, per_age_means(Pc, oc, GROUPS))],
                            os.path.join(OUT_DIR, "R3_cscore_means_noadvisor.png"), r"Mean smoothed $r_{ij}$")
    finally:
        with open(os.path.join(OUT_DIR, "round3_noadvisor_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved round3_noadvisor_report.txt to {OUT_DIR}")


if __name__ == "__main__":
    main()