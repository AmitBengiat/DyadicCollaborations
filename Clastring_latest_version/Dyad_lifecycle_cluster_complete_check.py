#!/usr/bin/env python3
"""
Robustness check -- are the three lifecycle patterns an artifact of
variable-length trajectories, of DTW time warping, or of the period in which
dyads were formed?

Re-clusters ONLY the complete trajectories (dyads observed for the full
series length, ages 0-14) of one run (default _min5_age15_Wcorr) with exactly
the procedure of Dyad_lifecycle_cluster.py -- DTW time-series k-means,
random_state 42, elbow scan on a 5,000-series sample over k = 1..8 -- and
compares the result with the original assignment of the same dyads:

  1. Who the complete trajectories are: share of each original cluster and
     formation decades, vs all dyads.
  2. Elbow scan on the complete trajectories: does the elbow still pick k=3?
  3. DTW k-means with k = 3 on the complete trajectories. Clusters are named
     LS / MR / HD by mean intensity at age 0, as in the paper.
  4. Ordinary (Euclidean) k-means with k = 3 -- possible here because all
     series have the same length. If it finds the same patterns, they are
     not a product of DTW's time warping.
  5. Agreement with the original assignment: confusion tables, share of
     dyads that keep their label, adjusted Rand index (ARI) and normalized
     mutual information (NMI), overall and by formation decade.
  6. Mean trajectory of each cluster: original vs re-clustered (table and
     plot).

Place this script next to Dyad_lifecycle_cluster.py (the folder with the
run_..._Wcorr folders); otherwise the run folder is searched for in the
project. Needs tslearn, like the clustering script. The DTW fit on all
complete trajectories is the slow step; --max-dyads N fits on a random
sample of N complete trajectories instead. Just press Run in PyCharm.

Output (in run<suffix>/complete_trajectories_check/):
  complete_check_report<suffix>.txt, complete_check_elbow<suffix>.png,
  complete_check_profiles<suffix>.png, complete_check_labels<suffix>.csv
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
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RUN_DIR      = r""        # run<suffix> folder; empty = next to this script, else search

# Same settings as Dyad_lifecycle_cluster.py
K_RANGE           = range(1, 9)
RANDOM_STATE      = 42
N_JOBS            = -1
ELBOW_SAMPLE_SIZE = 5_000
K_FINAL           = 3

PAIR   = ["a_idx", "b_idx"]
GROUPS = ["LS", "MR", "HD"]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events", "node_events",
             "node_events_final", "node_events_corrected", "node_summary_corrected"}

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, default="_min5_age15_Wcorr")
    p.add_argument("--max-dyads", type=int, default=0,
                   help="Fit the final models on a random sample of this many complete "
                        "trajectories (0 = all).")
    return p.parse_args()


def find_run_dir(suffix):
    name = f"run{suffix}"
    if RUN_DIR:
        if os.path.isdir(RUN_DIR):
            return RUN_DIR
        raise FileNotFoundError(f"{RUN_DIR} (set at the top) does not exist.")
    local = os.path.join(SCRIPT_DIR, name)
    if os.path.isdir(local):
        return local
    print(f"Searching {PROJECT_ROOT} for {name} ...")
    hits = []
    for dirpath, dirnames, _ in os.walk(PROJECT_ROOT):
        if os.path.basename(dirpath) == name:
            hits.append(dirpath)
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d == name or (d not in SKIP_DIRS and not d.startswith("run_"))]
    if len(hits) == 1:
        print(f"  found: {hits[0]}")
        return hits[0]
    raise FileNotFoundError(f"Found {len(hits)} folders named {name}; set RUN_DIR at the top."
                            + ("\n  " + "\n  ".join(hits) if hits else ""))


# ----------------------------------------------------------------------
# Identical to Dyad_lifecycle_cluster.py
# ----------------------------------------------------------------------
def load_series(series_path):
    with open(series_path, "rb") as fh:
        payload = pickle.load(fh)
    series_dict = payload["series"]
    meta_dict = payload.get("meta", {})
    keys = list(series_dict.keys())
    series_list = [series_dict[k] for k in keys]
    return keys, series_list, meta_dict


def find_elbow_k(ks, inertias):
    ks = np.asarray(list(ks), dtype=float)
    inertias = np.asarray(inertias, dtype=float)
    p1 = np.array([ks[0], inertias[0]])
    p2 = np.array([ks[-1], inertias[-1]])
    line_vec = p2 - p1
    line_unit = line_vec / np.linalg.norm(line_vec)
    distances = []
    for k, inertia in zip(ks, inertias):
        p = np.array([k, inertia])
        proj_point = p1 + np.dot(p - p1, line_unit) * line_unit
        distances.append(np.linalg.norm(p - proj_point))
    return int(ks[int(np.argmax(distances))])


# ----------------------------------------------------------------------
def names_by_level(values_at_age0, labels):
    """Map cluster ids to LS/MR/HD by ascending mean intensity at age 0."""
    order = (pd.Series(values_at_age0).groupby(np.asarray(labels)).mean()
             .sort_values().index.tolist())
    if len(order) == len(GROUPS):
        return dict(zip(order, GROUPS))
    return {c: f"C{i + 1}" for i, c in enumerate(order)}


def agreement(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return {"same label %": (a == b).mean() * 100,
            "ARI": adjusted_rand_score(a, b),
            "NMI": normalized_mutual_info_score(a, b)}


def main():
    args = parse_args()
    suffix = args.run_suffix
    run_dir = find_run_dir(suffix)
    out_dir = os.path.join(run_dir, "complete_trajectories_check")
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, f"complete_check_report{suffix}.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    from tslearn.clustering import TimeSeriesKMeans
    from tslearn.utils import to_time_series_dataset

    keys, series_list, meta = load_series(os.path.join(run_dir, f"dyad_r_series{suffix}.pkl"))
    assign = pd.read_csv(os.path.join(run_dir, f"dyad_cluster_assignments{suffix}.csv"),
                         usecols=["a_idx", "b_idx", "cluster", "first_year", "length"])
    lengths = np.array([len(s) for s in series_list])
    L = int(lengths.max())

    kd = pd.DataFrame(keys, columns=PAIR)
    kd["pos"] = np.arange(len(kd))
    kd["len"] = lengths
    kd["r_age0"] = [float(np.asarray(s, dtype=float).ravel()[0]) for s in series_list]
    kd = kd.merge(assign[PAIR + ["cluster", "first_year"]], on=PAIR, how="left")
    if kd["cluster"].isna().any():
        raise ValueError("Some series have no row in the assignments file -- wrong run folder?")
    orig_map = names_by_level(kd["r_age0"], kd["cluster"])
    kd["orig"] = kd["cluster"].map(orig_map)
    kd["decade"] = (kd["first_year"] // 10 * 10).astype(int)
    comp = kd[kd["len"] == L].copy()

    log(f"COMPLETE-TRAJECTORY ROBUSTNESS CHECK -- run {suffix}")
    log(f"Run folder: {run_dir}")
    log("Same procedure as Dyad_lifecycle_cluster.py: DTW time-series k-means, "
        f"random_state={RANDOM_STATE}, elbow on a {ELBOW_SAMPLE_SIZE:,}-series sample, k in "
        f"{K_RANGE.start}..{K_RANGE.stop - 1}.")
    log("Original clusters named by mean intensity at age 0: " +
        ", ".join(f"cluster {c} = {n}" for c, n in orig_map.items()))

    # ================= 1. who the complete trajectories are =================
    log("\n=== 1. Complete trajectories (observed for all " + f"{L} years, ages 0-{L - 1}) ===")
    log(f"All dyads: {len(kd):,}; complete: {len(comp):,} ({len(comp) / len(kd) * 100:.1f}%)")
    share = pd.DataFrame({"all dyads %": kd["orig"].value_counts(normalize=True) * 100,
                          "complete %": comp["orig"].value_counts(normalize=True) * 100}).reindex(GROUPS)
    log("Original cluster shares:")
    log(share.round(1).to_string())
    dec = pd.DataFrame({"all dyads %": kd["decade"].value_counts(normalize=True) * 100,
                        "complete %": comp["decade"].value_counts(normalize=True) * 100}).sort_index()
    log("Formation decade:")
    log(dec.fillna(0).round(1).to_string())

    X = np.vstack([np.asarray(series_list[i], dtype=float).ravel() for i in comp["pos"]])
    if np.isnan(X).any():
        log(f"NOTE: {int(np.isnan(X).any(axis=1).sum()):,} complete series contain NaN values.")

    # ================= 2. elbow scan =================
    log("\n=== 2. Elbow scan on complete trajectories ===")
    rng = np.random.default_rng(RANDOM_STATE)
    scan_idx = (rng.choice(len(X), size=ELBOW_SAMPLE_SIZE, replace=False)
                if len(X) > ELBOW_SAMPLE_SIZE else np.arange(len(X)))
    X_scan = to_time_series_dataset([X[i] for i in scan_idx])
    inertias = []
    t0 = time.time()
    for k in K_RANGE:
        m = TimeSeriesKMeans(n_clusters=k, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS)
        m.fit(X_scan)
        inertias.append(m.inertia_)
        log(f"  k={k}: inertia={m.inertia_:.4f}")
    k_star = find_elbow_k(K_RANGE, inertias)
    log(f"Elbow selects k = {k_star}   (scan took {time.time() - t0:.0f}s)")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(list(K_RANGE), inertias, marker="o")
    ax.axvline(k_star, color="grey", ls=":", lw=1)
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel("Inertia (DTW)")
    ax.set_title("Elbow scan -- complete trajectories only")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"complete_check_elbow{suffix}.png"), dpi=200)
    plt.close(fig)

    # ================= 3-4. final fits =================
    if args.max_dyads and len(X) > args.max_dyads:
        fit_idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(X), args.max_dyads, replace=False))
        log(f"\nFinal models fitted on a random sample of {len(fit_idx):,} complete trajectories.")
    else:
        fit_idx = np.arange(len(X))
    Xf = X[fit_idx]
    sub = comp.iloc[fit_idx].copy()

    log(f"\n=== 3. DTW k-means, k = {K_FINAL}, on {len(Xf):,} complete trajectories ===")
    t0 = time.time()
    dtw = TimeSeriesKMeans(n_clusters=K_FINAL, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS)
    lab_dtw = dtw.fit_predict(to_time_series_dataset(list(Xf)))
    sub["dtw"] = pd.Series(lab_dtw, index=sub.index).map(names_by_level(Xf[:, 0], lab_dtw))
    log(f"  fit took {time.time() - t0:.0f}s")

    log(f"\n=== 4. Euclidean k-means, k = {K_FINAL} (n_init=10) ===")
    Xe = np.nan_to_num(Xf, nan=0.0)
    lab_euc = KMeans(n_clusters=K_FINAL, n_init=10, random_state=RANDOM_STATE).fit_predict(Xe)
    sub["euclid"] = pd.Series(lab_euc, index=sub.index).map(names_by_level(Xf[:, 0], lab_euc))

    sizes = pd.DataFrame({c: sub[c].value_counts(normalize=True) * 100
                          for c in ["orig", "dtw", "euclid"]}).reindex(GROUPS)
    sizes.columns = ["original %", "DTW re-cluster %", "Euclidean %"]
    log("Cluster shares among these dyads:")
    log(sizes.round(1).to_string())

    # ================= 5. agreement =================
    log("\n=== 5. Agreement with the original assignment ===")
    for col, label in [("dtw", "DTW re-cluster"), ("euclid", "Euclidean k-means")]:
        ct = pd.crosstab(sub["orig"], sub[col]).reindex(index=GROUPS, columns=GROUPS, fill_value=0)
        ct.index.name, ct.columns.name = "original", label
        log(f"\nOriginal (rows) vs {label} (columns), counts:")
        log(ct.to_string())
        log("Row % (where each original cluster goes):")
        log((ct.div(ct.sum(axis=1), axis=0) * 100).round(1).to_string())
    ag = pd.DataFrame({"original vs DTW": agreement(sub["orig"], sub["dtw"]),
                       "original vs Euclidean": agreement(sub["orig"], sub["euclid"]),
                       "DTW vs Euclidean": agreement(sub["dtw"], sub["euclid"])}).T
    log("\nSummary (same label % uses the LS/MR/HD names, matched by level at age 0):")
    log(ag.round(3).to_string())

    rows = {}
    for d, s in sub.groupby("decade"):
        if len(s) >= 100:
            rows[d] = {"n": len(s), **{f"orig vs DTW {k}": v for k, v in agreement(s["orig"], s["dtw"]).items()},
                       "HD % (orig)": (s["orig"] == "HD").mean() * 100,
                       "HD % (DTW)": (s["dtw"] == "HD").mean() * 100}
    log("\nBy formation decade (decades with >= 100 dyads):")
    log(pd.DataFrame(rows).T.round(3).to_string())

    # ================= 6. profiles =================
    log("\n=== 6. Mean trajectory by cluster (smoothed r, ages 0-" + f"{L - 1}) ===")
    prof = []
    for col, label in [("orig", "original"), ("dtw", "DTW re-cluster"), ("euclid", "Euclidean")]:
        for g in GROUPS:
            m = (sub[col] == g).to_numpy()
            if m.any():
                prof.append(pd.Series(np.nanmean(Xf[m], axis=0), index=range(L),
                                      name=(label, g, int(m.sum()))))
    pt = pd.DataFrame(prof)
    pt.index = pd.MultiIndex.from_tuples(pt.index, names=["labels", "cluster", "n"])
    log(pt.round(4).to_string())

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colors = dict(zip(GROUPS, plt.cm.tab10([0, 1, 2])))
    styles = {"original": "-", "DTW re-cluster": "--", "Euclidean": ":"}
    for (label, g, n), row in pt.iterrows():
        ax.plot(range(L), row.to_numpy(), ls=styles[label], color=colors[g], lw=2 if label == "original" else 1.6,
                label=f"{g} -- {label} (n={n:,})")
    ax.set_xlabel("Dyad age (years since first shared work)")
    ax.set_ylabel(r"Smoothed $r_{ij}(t)$")
    ax.set_title("Complete trajectories: original vs re-clustered means")
    ax.set_xticks(range(L))
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"complete_check_profiles{suffix}.png"), dpi=300)
    plt.close(fig)

    sub[PAIR + ["first_year", "orig", "dtw", "euclid"]].to_csv(
        os.path.join(out_dir, f"complete_check_labels{suffix}.csv"), index=False)
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report and figures to {out_dir}")


if __name__ == "__main__":
    main()