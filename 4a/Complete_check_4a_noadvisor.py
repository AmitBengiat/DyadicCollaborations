#!/usr/bin/env python3
"""
Paper 4a -- Appendix "Trajectory Length, Time Warping, and Period" (robustness iii),
for the clustering WITHOUT the advisor-advisee pairs (tau = 5, 145,604 dyads).

Same computations as Dyad_lifecycle_cluster_complete_check.py, on the dyads
observed for the full sixteen years (ages 0-15; expected 58,776):

  1. who the complete trajectories are: cluster shares and formation decades;
  2. elbow scan on the complete trajectories (5,000-series sample, k = 1..8);
  3. DTW time-series k-means, k = 3, on all complete trajectories;
  4. ordinary (Euclidean) k-means, k = 3 (n_init = 10);
  5. agreement with the main labels (same label %, ARI, NMI, row %, LS<->HD moves),
     overall and by formation decade;
  6. mean trajectory of each cluster under the three labelings (rise to the peak,
     peak age, decline to age 15), and the figure for the paper (no title).

Labels: noadvisor_sweep_age15_Wcorr/min05/dyad_cluster_assignments.csv (the main
clustering); series: run_min5_age15_Wcorr/dyad_r_series_min5_age15_Wcorr.pkl;
year of formation: run_min5_age15_Wcorr/dyad_cluster_assignments_min5_age15_Wcorr.csv.
Dyads are matched regardless of the order of the two partners.

FIGURE (Nov 2026): paper style; its numbers are saved as complete_check_profiles_data.csv.
RE-RUNS: the elbow scan and both fits are saved (complete_check_cache.pkl); pressing
Run again only rebuilds the report and the figure. --force recomputes everything.

RUNTIME: elbow scan ~15 min; DTW fit on all complete trajectories 30-90 min.
Put this file in the 4a folder and press Run.

Output (folder complete_check_noadvisor/ next to this script):
  complete_check_report_noadvisor.txt                       <- send this
  complete_check_profiles_min5_age15_Wcorr_noadvisor.png    <- send this
  complete_check_labels_noadvisor.csv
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
OUT_DIR      = os.path.join(SCRIPT_DIR, "complete_check_noadvisor")

SERIES_PKL = r""   # dyad_r_series_min5_age15_Wcorr.pkl; empty = search
ASSIGN_CSV = r""   # ...\noadvisor_sweep_age15_Wcorr\min05\dyad_cluster_assignments.csv; empty = search
RUN_ASSIGN = r""   # dyad_cluster_assignments_min5_age15_Wcorr.csv (first_year); empty = search

# Same settings as Dyad_lifecycle_cluster.py
K_RANGE           = range(1, 9)
RANDOM_STATE      = 42
N_JOBS            = -1
ELBOW_SAMPLE_SIZE = 5_000
K_FINAL           = 3

GROUPS = ["LS", "MR", "HD"]
COLORS = {"LS": "#4285F4", "MR": "#34A853", "HD": "#EA4335"}   # Google colours, as in the paper
EXPECTED = {"n_all": 145_604, "n_complete": 58_776}
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules", "dyad_events",
             "node_events", "node_events_final", "node_events_corrected", "node_summary_corrected"}

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
REP = []


def log(line=""):
    print(line, flush=True)
    REP.append(str(line))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-dyads", type=int, default=0,
                   help="Fit the final models on a random sample of this many complete trajectories (0 = all).")
    p.add_argument("--force", action="store_true", help="recompute the elbow scan and the fits")
    return p.parse_args()


def find_file(name, must_contain=None):
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if name in filenames and (must_contain is None or must_contain in dirpath):
            hits.append(os.path.join(dirpath, name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {PROJECT_ROOT}; set its path at the top.")
    hits = sorted(hits, key=os.path.getmtime, reverse=True)
    for h in hits[1:]:
        print(f"  (also found, not used: {h})")
    return hits[0]


def key(a, b):
    a, b = int(a), int(b)
    return (a, b) if a < b else (b, a)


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
    return int(ks[int(np.argmax(distances))]), distances


def names_by_level(values_at_age0, labels):
    order = (pd.Series(np.asarray(values_at_age0, dtype=float)).groupby(np.asarray(labels)).mean()
             .sort_values().index.tolist())
    if len(order) == len(GROUPS):
        return dict(zip(order, GROUPS))
    return {c: f"C{i + 1}" for i, c in enumerate(order)}


def agreement(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return {"same label %": (a == b).mean() * 100,
            "ARI": adjusted_rand_score(a, b),
            "NMI": normalized_mutual_info_score(a, b)}


def tskm(k):
    from tslearn.clustering import TimeSeriesKMeans
    return TimeSeriesKMeans(n_clusters=k, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS)


def describe(curve):
    v = np.asarray(curve, dtype=float)
    p = int(np.argmax(v))
    return {"r_age0": v[0], "peak": v[p], "peak_age": p,
            "rise_to_peak_%": 100 * (v[p] / v[0] - 1),
            "decline_peak_to_15_%": 100 * (1 - v[-1] / v[p]), "value_age15": v[-1]}


# ----------------------------------------------------------------------
def load():
    spath = SERIES_PKL or find_file("dyad_r_series_min5_age15_Wcorr.pkl")
    apath = ASSIGN_CSV or find_file("dyad_cluster_assignments.csv",
                                    must_contain=os.path.join("noadvisor_sweep_age15_Wcorr", "min05"))
    rpath = RUN_ASSIGN or find_file("dyad_cluster_assignments_min5_age15_Wcorr.csv")
    log(f"Series:       {spath}")
    log(f"Assignments:  {apath}")
    log(f"First years:  {rpath}")

    with open(spath, "rb") as fh:
        series = pickle.load(fh)["series"]
    series = {key(*k): np.asarray(v, dtype=float).ravel() for k, v in series.items()}
    asg = pd.read_csv(apath, usecols=["a_idx", "b_idx", "cluster"])
    keys = [key(a, b) for a, b in zip(asg.a_idx, asg.b_idx)]
    missing = sum(k not in series for k in keys)
    if missing:
        raise SystemExit(f"{missing:,} assigned dyads have no trajectory in the series file -- send this output.")
    fy = pd.read_csv(rpath, usecols=["a_idx", "b_idx", "first_year"])
    fy_map = {key(a, b): int(y) for a, b, y in zip(fy.a_idx, fy.b_idx, fy.first_year)}
    no_fy = sum(k not in fy_map for k in keys)
    if no_fy:
        raise SystemExit(f"{no_fy:,} assigned dyads have no first_year in {rpath} -- send this output.")

    T = max(len(series[k]) for k in keys)
    P = np.full((len(keys), T), np.nan)
    for i, k in enumerate(keys):
        P[i, :len(series[k])] = series[k]
    kd = pd.DataFrame(keys, columns=["u", "v"])
    kd["first_year"] = [fy_map[k] for k in keys]
    kd["decade"] = kd["first_year"] // 10 * 10
    kd["orig"] = asg["cluster"].map(names_by_level(P[:, 0], asg["cluster"].to_numpy())).to_numpy()
    return kd, P


def main():
    args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    cache_path = os.path.join(OUT_DIR, "complete_check_cache.pkl")
    try:
        log("COMPLETE-TRAJECTORY CHECK -- clustering WITHOUT the advisor-advisee pairs (tau = 5)")
        kd, P = load()
        T = P.shape[1]
        full = ~np.isnan(P).any(axis=1)
        comp = kd[full].reset_index(drop=True)
        X = P[full]
        log(f"\nDyads: {len(kd):,}; complete (all {T} years, ages 0-{T - 1}): {len(comp):,} "
            f"({len(comp) / len(kd) * 100:.1f}%)")
        ok = len(kd) == EXPECTED["n_all"] and len(comp) == EXPECTED["n_complete"]
        log("Sanity check (145,604 dyads, 58,776 complete): " + ("OK" if ok else "MISMATCH -- send this output"))

        # ---- 1. who the complete trajectories are ----
        log("\n=== 1. Complete trajectories ===")
        share = pd.DataFrame({"all dyads %": kd["orig"].value_counts(normalize=True) * 100,
                              "complete %": comp["orig"].value_counts(normalize=True) * 100}).reindex(GROUPS)
        log(share.round(1).to_string())
        dec = pd.DataFrame({"all dyads %": kd["decade"].value_counts(normalize=True) * 100,
                            "complete %": comp["decade"].value_counts(normalize=True) * 100}).sort_index()
        log("Formation decade:")
        log(dec.fillna(0).round(1).to_string())

        # ---- 2-4. elbow and fits (cached) ----
        if args.max_dyads and len(X) > args.max_dyads:
            fit_idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(X), args.max_dyads, replace=False))
        else:
            fit_idx = np.arange(len(X))
        cache = None
        if os.path.exists(cache_path) and not args.force:
            with open(cache_path, "rb") as fh:
                cache = pickle.load(fh)
            if cache.get("n") != len(X) or cache.get("n_fit") != len(fit_idx):
                cache = None
            else:
                log("\n(elbow scan and fits loaded from complete_check_cache.pkl; use --force to recompute)")
        if cache is None:
            ds = X[:, :, None]
            rng = np.random.default_rng(RANDOM_STATE)
            scan_idx = (rng.choice(len(X), size=ELBOW_SAMPLE_SIZE, replace=False)
                        if len(X) > ELBOW_SAMPLE_SIZE else np.arange(len(X)))
            t0 = time.time()
            inertias = [float(tskm(k).fit(ds[scan_idx]).inertia_) for k in K_RANGE]
            t_scan = time.time() - t0
            t0 = time.time()
            lab_dtw = tskm(K_FINAL).fit_predict(ds[fit_idx])
            t_fit = time.time() - t0
            lab_euc = KMeans(n_clusters=K_FINAL, n_init=10, random_state=RANDOM_STATE).fit_predict(X[fit_idx])
            cache = {"n": len(X), "n_fit": len(fit_idx), "inertias": inertias, "lab_dtw": lab_dtw,
                     "lab_euc": lab_euc, "t_scan": t_scan, "t_fit": t_fit}
            with open(cache_path, "wb") as fh:
                pickle.dump(cache, fh)

        log("\n=== 2. Elbow scan on the complete trajectories ===")
        for k, v in zip(K_RANGE, cache["inertias"]):
            log(f"  k={k}: inertia={v:.5f}")
        k_star, dist = find_elbow_k(K_RANGE, cache["inertias"])
        order = np.argsort(dist)[::-1]
        ru = list(K_RANGE)[order[1]]
        log(f"Elbow selects k = {k_star} (runner-up k = {ru}, {100 * (1 - dist[order[1]] / dist[order[0]]):.1f}% "
            f"lower); scan took {cache['t_scan']:.0f}s")

        sub = comp.iloc[fit_idx].copy()
        Xf = X[fit_idx]
        sub["dtw"] = pd.Series(cache["lab_dtw"], index=sub.index).map(names_by_level(Xf[:, 0], cache["lab_dtw"]))
        sub["euclid"] = pd.Series(cache["lab_euc"], index=sub.index).map(names_by_level(Xf[:, 0], cache["lab_euc"]))
        log(f"\n=== 3-4. DTW k-means (fit {cache['t_fit']:.0f}s) and Euclidean k-means, k = {K_FINAL}, "
            f"on {len(sub):,} complete trajectories ===")
        sizes = pd.DataFrame({c: sub[c].value_counts(normalize=True) * 100
                              for c in ["orig", "dtw", "euclid"]}).reindex(GROUPS)
        sizes.columns = ["original %", "DTW %", "Euclidean %"]
        log(sizes.round(1).to_string())

        # ---- 5. agreement ----
        log("\n=== 5. Agreement with the original assignment ===")
        for col, label in [("dtw", "DTW re-cluster"), ("euclid", "Euclidean k-means")]:
            ct = pd.crosstab(sub["orig"], sub[col]).reindex(index=GROUPS, columns=GROUPS, fill_value=0)
            ct.index.name, ct.columns.name = "original", label
            log(f"\nOriginal (rows) vs {label} (columns), counts:")
            log(ct.to_string())
            log("Row %:")
            log((ct.div(ct.sum(axis=1), axis=0) * 100).round(1).to_string())
            moves = int((((sub["orig"] == "LS") & (sub[col] == "HD")) |
                         ((sub["orig"] == "HD") & (sub[col] == "LS"))).sum())
            log(f"LS<->HD moves: {moves}")
        ag = pd.DataFrame({"original vs DTW": agreement(sub["orig"], sub["dtw"]),
                           "original vs Euclidean": agreement(sub["orig"], sub["euclid"]),
                           "DTW vs Euclidean": agreement(sub["dtw"], sub["euclid"])}).T
        log("\nSummary:")
        log(ag.round(3).to_string())

        rows = {}
        for d, s in sub.groupby("decade"):
            if len(s) >= 100:
                rows[d] = {"n": len(s), **{f"orig vs DTW {k}": v for k, v in agreement(s["orig"], s["dtw"]).items()},
                           "HD % (orig)": (s["orig"] == "HD").mean() * 100,
                           "HD % (DTW)": (s["dtw"] == "HD").mean() * 100}
        dec_t = pd.DataFrame(rows).T
        log("\nBy formation decade (decades with >= 100 dyads):")
        log(dec_t.round(3).to_string())
        log(f"Range across decades: same label {dec_t['orig vs DTW same label %'].min():.1f}-"
            f"{dec_t['orig vs DTW same label %'].max():.1f}%, ARI {dec_t['orig vs DTW ARI'].min():.2f}-"
            f"{dec_t['orig vs DTW ARI'].max():.2f}")

        # ---- 6. profiles ----
        log(f"\n=== 6. Mean trajectory by cluster (ages 0-{T - 1}) ===")
        prof, desc = {}, {}
        for col, label in [("orig", "original"), ("dtw", "DTW re-cluster"), ("euclid", "Euclidean")]:
            for g in GROUPS:
                m = (sub[col] == g).to_numpy()
                if m.any():
                    curve = Xf[m].mean(axis=0)
                    prof[(label, g, int(m.sum()))] = curve
                    desc[(label, g)] = {"n": int(m.sum()), **describe(curve)}
        pt = pd.DataFrame(prof).T
        pt.index.names = ["labels", "cluster", "n"]
        log(pt.round(4).to_string())
        log("")
        log(pd.DataFrame(desc).T.round(4).to_string())

        pt.to_csv(os.path.join(OUT_DIR, "complete_check_profiles_data.csv"))
        fig, ax = plt.subplots(figsize=(8.5, 6.2))
        styles = {"original": "-", "DTW re-cluster": "--", "Euclidean": ":"}
        for (label, g, n), row in pt.iterrows():
            ax.plot(range(T), row.to_numpy(), ls=styles[label], color=COLORS[g],
                    lw=2.6 if label == "original" else 2.0, label=f"{g}, {label} (n = {n:,})")
        ax.set_xlabel("Dyad age (years since first shared work)", fontsize=14, fontweight="bold")
        ax.set_ylabel(r"Smoothed $r_{ij}(t)$", fontsize=14, fontweight="bold")
        ax.set_xticks(range(T))
        ax.set_xlim(0, T - 1)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="0.85", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=12)
        ax.legend(frameon=False, fontsize=11, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "complete_check_profiles_min5_age15_Wcorr_noadvisor.png"), dpi=300)
        plt.close(fig)

        sub[["u", "v", "first_year", "orig", "dtw", "euclid"]].rename(
            columns={"u": "a_idx", "v": "b_idx"}).to_csv(
            os.path.join(OUT_DIR, "complete_check_labels_noadvisor.csv"), index=False)
    finally:
        with open(os.path.join(OUT_DIR, "complete_check_report_noadvisor.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()