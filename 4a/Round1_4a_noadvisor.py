#!/usr/bin/env python3
"""
Paper 4a -- Stage 2, round 1, for the clustering WITHOUT the advisor-advisee pairs
(the paper's main clustering: tau = 5, 145,604 dyads, labels from the no-advisor sweep).

  A1  SHAPE VS. LEVEL on the complete trajectories (observed for all 16 years):
        (a) variance of log smoothed intensity partitioned into level and shape;
        (b) clustering of the level-free (dyad-centred) trajectories.
  A2  SENSITIVITY to the smoothing parameter alpha (0.1, 0.5, 1.0) and to k = 4
      (robustness analysis iv of the paper).

Same computations as the original round-1 script; what changes:
  - the cluster labels are those of the no-advisor sweep
    (noadvisor_sweep_age15_Wcorr/min05/dyad_cluster_assignments.csv), and only the
    145,604 dyads in that file are used (the series file holds all 188,099);
  - figures that go into the paper are saved without an in-figure title.
  - NEW (for RQ3, option 1): A1 saves the shape label of every complete trajectory in
    A1_shape_labels.csv (a_idx < b_idx, original cluster, DTW and Euclidean shape labels,
    S1 = most declining), and logs a check of the declining-shape shares against the paper
    (21% of LS, 58% of HD).

Inputs (searched in the project if left empty):
  SERIES_PKL  run_min5_age15_Wcorr/dyad_r_series_min5_age15_Wcorr.pkl
  ASSIGN_CSV  noadvisor_sweep_age15_Wcorr/min05/dyad_cluster_assignments.csv

FIGURES (Nov 2026): A2 figures in the paper's style, saved as A2_alpha_means_noadvisor.png and
A2_k4_means_noadvisor.png, with their numbers in A2_alpha_means_data.csv / A2_k4_means_data.csv.
RUN_ONLY is now "A2" (about two hours).

Which part runs: --only A1 / --only A2 in the Parameters, or RUN_ONLY below
(the command-line argument wins). Set to "A1" for the shape labels.
Output (folder round1_4a_noadvisor/ next to this script):
  round1_report_noadvisor_A1.txt / _A2.txt   <- send these
  A1_shape_labels.csv                         per-dyad shape labels (RQ3, option 1)
  A1_level_free_shapes.png, A1_shape_clusters_dtw.png,
  A2_alpha_means.png, A2_k4_means.png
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
OUT_DIR      = os.path.join(SCRIPT_DIR, "round1_4a_noadvisor")

SERIES_PKL = r""   # dyad_r_series_min5_age15_Wcorr.pkl; empty = search
ASSIGN_CSV = r""   # ...\noadvisor_sweep_age15_Wcorr\min05\dyad_cluster_assignments.csv; empty = search
RUN_ONLY   = "A2"  # "A1", "A2" or "" (both); --only on the command line overrides it

# Same settings as Dyad_lifecycle_cluster.py
K_RANGE           = range(1, 9)
RANDOM_STATE      = 42
N_JOBS            = -1
ELBOW_SAMPLE_SIZE = 5_000
MAIN_ALPHA        = 0.3

ALPHAS      = (0.1, 0.5, 1.0)
FIT_SAMPLE  = 30_000

PAIR   = ["a_idx", "b_idx"]
GROUPS = ["LS", "MR", "HD"]
COLORS = {"LS": "#4285F4", "MR": "#34A853", "HD": "#EA4335"}   # Google colours, as in the paper
K4_COLORS = {"C1": "#4285F4", "C2": "#34A853", "C3": "#FBBC05", "C4": "#EA4335"}
LABEL_FONT = dict(fontsize=14, fontweight="bold")
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events", "node_events",
             "node_events_final", "node_events_corrected", "node_summary_corrected"}
# Sanity check: values of rq2_noadvisor_report.txt
EXPECTED = {"n_all": 145_604, "n_complete": 58_776,
            "r_age0": {"LS": 0.0071, "MR": 0.0563, "HD": 0.2456}}
# Declining shape (S1, DTW) as reported in the paper, % of LS and of HD
EXPECTED_S1 = {"LS": 21, "HD": 58}

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
REP = []


def log(line=""):
    print(line, flush=True)
    REP.append(str(line))


def log_table(df, name, out_dir, digits=3):
    df.to_csv(os.path.join(out_dir, f"{name}.csv"))
    log(f"[{name}]")
    log(df.round(digits).to_string())


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=["A1", "A2"], default=None)
    p.add_argument("--max-dyads-a1", type=int, default=0,
                   help="A1: fit the shape clustering on a random sample of this many complete "
                        "trajectories (0 = all). The variance partition always uses all of them.")
    p.add_argument("--fit-sample", type=int, default=FIT_SAMPLE,
                   help="A2: number of dyads used to fit each model (0 = all; slow).")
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


def find_elbow_k(ks, inertias):
    ks = np.asarray(list(ks), dtype=float)
    inertias = np.asarray(inertias, dtype=float)
    p1 = np.array([ks[0], inertias[0]])
    p2 = np.array([ks[-1], inertias[-1]])
    line_unit = (p2 - p1) / np.linalg.norm(p2 - p1)
    distances = []
    for k, inertia in zip(ks, inertias):
        p = np.array([k, inertia])
        proj_point = p1 + np.dot(p - p1, line_unit) * line_unit
        distances.append(np.linalg.norm(p - proj_point))
    return int(ks[int(np.argmax(distances))])


def names_by_level(values_at_age0, labels, names=GROUPS, prefix="C"):
    """Map cluster ids to LS/MR/HD (or C1..Ck) by ascending mean intensity at age 0."""
    order = (pd.Series(np.asarray(values_at_age0)).groupby(np.asarray(labels)).mean()
             .sort_values().index.tolist())
    if len(order) == len(names):
        return dict(zip(order, names))
    return {c: f"{prefix}{i + 1}" for i, c in enumerate(order)}


def agreement(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return {"same label %": (a == b).mean() * 100,
            "ARI": adjusted_rand_score(a, b),
            "NMI": normalized_mutual_info_score(a, b)}


def tskm(k):
    from tslearn.clustering import TimeSeriesKMeans
    return TimeSeriesKMeans(n_clusters=k, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS)


def elbow_scan(ds, title, out_png):
    rng = np.random.default_rng(RANDOM_STATE)
    idx = (rng.choice(len(ds), size=ELBOW_SAMPLE_SIZE, replace=False)
           if len(ds) > ELBOW_SAMPLE_SIZE else np.arange(len(ds)))
    t0 = time.time()
    inertias = []
    for k in K_RANGE:
        m = tskm(k).fit(ds[idx])
        inertias.append(float(m.inertia_))
        log(f"  k={k}: inertia={m.inertia_:.5f}")
    k_star = find_elbow_k(K_RANGE, inertias)
    log(f"  Elbow selects k = {k_star}   (scan took {time.time() - t0:.0f}s)")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(list(K_RANGE), inertias, marker="o")
    ax.axvline(k_star, color="grey", ls=":", lw=1)
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel("Inertia (DTW)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return k_star, inertias


def smooth(R, alpha):
    S = np.empty_like(R)
    S[:, 0] = R[:, 0]
    for a in range(1, R.shape[1]):
        S[:, a] = alpha * R[:, a] + (1 - alpha) * S[:, a - 1]
    return S


def unsmooth(S, alpha):
    R = np.empty_like(S)
    R[:, 0] = S[:, 0]
    R[:, 1:] = (S[:, 1:] - (1 - alpha) * S[:, :-1]) / alpha
    return R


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
                     "peak_to_last_%": 100 * (v[-1] / v[p] - 1), "last_age": len(v) - 1}
    return pd.DataFrame(out).T


def crosstab(a, b, rows, a_name, b_name, cols=None):
    ct = pd.crosstab(pd.Series(np.asarray(a), name=a_name), pd.Series(np.asarray(b), name=b_name))
    return ct.reindex(index=rows, columns=cols if cols is not None else ct.columns, fill_value=0)


# ----------------------------------------------------------------------
# A1: shape vs. level
# ----------------------------------------------------------------------
def partition(X, groups=None):
    mu = X.mean()
    L = np.broadcast_to(X.mean(1, keepdims=True) - mu, X.shape)
    A = np.broadcast_to(X.mean(0, keepdims=True) - mu, X.shape)
    R = X - mu - L - A
    tot = ((X - mu) ** 2).sum()
    if groups is None:
        parts = {"level": L, "common_age_profile": A, "dyad_specific_shape": R}
    else:
        g = np.asarray(groups)
        Lb = pd.DataFrame(L).groupby(g).transform("mean").to_numpy()
        C = pd.DataFrame(R).groupby(g).transform("mean").to_numpy()
        parts = {"level_between_clusters": Lb, "level_within_clusters": L - Lb,
                 "common_age_profile": A, "cluster_specific_shape": C,
                 "dyad_specific_shape": R - C}
    shares = {k: float((v ** 2).sum() / tot) for k, v in parts.items()}
    shares["sum_check"] = sum(shares.values())
    return shares


def run_A1(P, orig, out_dir, max_dyads, keys):
    log("\n" + "=" * 78)
    log("A1: SHAPE VS. LEVEL -- complete trajectories")
    log("=" * 78)
    T = P.shape[1]
    complete = ~np.isnan(P).any(axis=1)
    X = np.log(P[complete])
    g = orig[complete]
    kk = np.asarray(keys, dtype="int64")[complete]
    ok = np.isfinite(X).all(axis=1)
    if not ok.all():
        log(f"NOTE: {int((~ok).sum()):,} complete series with non-positive values dropped.")
        X, g, kk = X[ok], g[ok], kk[ok]
    log(f"Complete trajectories (ages 0-{T - 1}): {len(X):,}")
    log("Cluster shares among them (%): " +
        ", ".join(f"{c} {np.mean(g == c) * 100:.1f}" for c in GROUPS))

    log("\n--- A1(a): share of the variance of log smoothed intensity (dyads x ages) ---")
    log_table(pd.DataFrame({"all dyads": partition(X, g)}).T, "A1a_partition_overall", out_dir, 4)
    log_table(pd.DataFrame({c: partition(X[g == c]) for c in GROUPS}).T,
              "A1a_partition_within_cluster", out_dir, 4)
    sh = partition(X, g)
    log(f"KEY RATIO  between-cluster level / cluster-specific shape = "
        f"{sh['level_between_clusters'] / sh['cluster_specific_shape']:.1f}")

    Z = X - X.mean(axis=1, keepdims=True)
    mean_c = pd.DataFrame({c: Z[g == c].mean(0) for c in GROUPS}).T
    sd_c = pd.DataFrame({c: Z[g == c].std(0) for c in GROUPS}).T
    log_table(mean_c, "A1a_level_free_means_by_cluster", out_dir)
    log("Peak age of the level-free mean trajectory: " +
        ", ".join(f"{c} {int(np.argmax(mean_c.loc[c].to_numpy()))}" for c in GROUPS))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for c in GROUPS:
        ax.plot(range(T), mean_c.loc[c], marker="o", ms=3, color=COLORS[c], label=f"{c} (n={int((g == c).sum()):,})")
        ax.fill_between(range(T), mean_c.loc[c] - sd_c.loc[c], mean_c.loc[c] + sd_c.loc[c],
                        color=COLORS[c], alpha=0.15)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("Dyad age (years since first shared work)")
    ax.set_ylabel(r"log $\tilde r_{ij}$ minus the dyad's mean")
    ax.set_xticks(range(T))
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "A1_level_free_shapes.png"), dpi=300)
    plt.close(fig)

    log("\n--- A1(b): clustering of the level-free trajectories ---")
    ds = Z[:, :, None]
    k_star, _ = elbow_scan(ds, "Elbow scan -- level-free complete trajectories",
                           os.path.join(out_dir, "A1_shape_elbow.png"))
    if max_dyads and len(Z) > max_dyads:
        fit_idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(Z), max_dyads, replace=False))
        log(f"Shape models fitted on a random sample of {len(fit_idx):,} complete trajectories.")
        log("WARNING: the saved shape labels then cover only this sample.")
    else:
        fit_idx = np.arange(len(Z))
    Zf, Xf, gf, kf = Z[fit_idx], X[fit_idx], g[fit_idx], kk[fit_idx]

    labs = {}
    t0 = time.time()
    labs["dtw"] = tskm(k_star).fit_predict(ds[fit_idx])
    log(f"DTW k-means, k = {k_star}: fit took {time.time() - t0:.0f}s")
    labs["euclid"] = KMeans(n_clusters=k_star, n_init=10, random_state=RANDOM_STATE).fit_predict(Zf)

    named = {}
    for metric, lab in labs.items():
        net = pd.Series(Zf[:, -1] - Zf[:, 0]).groupby(lab).mean().sort_values()
        mapping = {c: f"S{i + 1}" for i, c in enumerate(net.index)}
        named[metric] = np.array([mapping[c] for c in lab])
        names = sorted(set(named[metric]), key=lambda s: int(s[1:]))
        log(f"\n-- {metric.upper()} shape clusters (S1 = most declining ... S{k_star} = most rising) --")
        ct = crosstab(gf, named[metric], GROUPS, "original", f"shape ({metric})", names)
        log_table(ct, f"A1b_crosstab_{metric}", out_dir, 0)
        log_table(ct.div(ct.sum(axis=1), axis=0) * 100, f"A1b_crosstab_rowpct_{metric}", out_dir, 1)
        prof = pd.DataFrame({n: Zf[named[metric] == n].mean(0) for n in names}).T
        desc = pd.DataFrame({n: {"n": int((named[metric] == n).sum()),
                                 "share_%": (named[metric] == n).mean() * 100,
                                 "geo_mean_intensity": float(np.exp(Xf[named[metric] == n].mean())),
                                 "net_change_log_0_to_last": float(prof.loc[n].iloc[-1] - prof.loc[n].iloc[0]),
                                 "peak_age": int(np.argmax(prof.loc[n].to_numpy()))}
                             for n in names}).T
        log_table(desc, f"A1b_shape_clusters_{metric}", out_dir)

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for n in names:
            ax.plot(range(T), prof.loc[n], marker="o", ms=3, label=f"{n} (n={int(desc.loc[n, 'n']):,})")
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_xlabel("Dyad age (years since first shared work)")
        ax.set_ylabel(r"log $\tilde r_{ij}$ minus the dyad's mean")
        ax.set_xticks(range(T))
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"A1_shape_clusters_{metric}.png"), dpi=300)
        plt.close(fig)

    ag = pd.DataFrame({"original vs shape (DTW)": agreement(gf, named["dtw"]),
                       "original vs shape (Euclidean)": agreement(gf, named["euclid"]),
                       "shape DTW vs shape Euclidean": agreement(named["dtw"], named["euclid"])}).T
    log("\nAgreement (same label % is not meaningful between level and shape labels):")
    log_table(ag[["ARI", "NMI"]], "A1b_agreement", out_dir)

    # ---- NEW: per-dyad shape labels for RQ3, option 1 ----
    lab_path = os.path.join(out_dir, "A1_shape_labels.csv")
    pd.DataFrame({"a_idx": kf[:, 0], "b_idx": kf[:, 1], "cluster": gf,
                  "shape_dtw": named["dtw"], "shape_euclid": named["euclid"]}).to_csv(lab_path, index=False)
    log(f"\nShape labels saved for {len(kf):,} dyads: {lab_path}")
    s1 = {c: float(np.mean(named["dtw"][gf == c] == "S1") * 100) for c in GROUPS}
    log("Declining shape (S1, DTW), % of each cluster: " + ", ".join(f"{c} {v:.1f}" for c, v in s1.items()))
    same = k_star == 3 and all(abs(s1[c] - EXPECTED_S1[c]) < 1.0 for c in EXPECTED_S1)
    log("Check against the paper (k = 3; S1 = 21% of LS, 58% of HD): "
        + ("OK" if same else "MISMATCH -- do not use the labels; send this output"))


# ----------------------------------------------------------------------
# A2: sensitivity to alpha and k
# ----------------------------------------------------------------------
def run_A2(P, orig, out_dir, fit_sample):
    log("\n" + "=" * 78)
    log("A2: SENSITIVITY TO ALPHA AND k -- all dyads of the clustering")
    log("=" * 78)
    n = len(P)
    R = unsmooth(P, MAIN_ALPHA)
    err = np.nanmax(np.abs(smooth(R, MAIN_ALPHA) - P))
    log(f"Unsmoothed series recovered from the stored alpha = {MAIN_ALPHA} series; "
        f"max re-smoothing error = {err:.2e}; min r = {np.nanmin(R):.2e}")

    if fit_sample and n > fit_sample:
        fit_idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(n, fit_sample, replace=False))
        log(f"Each model is fitted on the same random sample of {len(fit_idx):,} dyads and assigned to all {n:,}.")
    else:
        fit_idx = np.arange(n)
        log(f"Each model is fitted on all {n:,} dyads.")

    summary, means_by_run = {}, {}
    runs = [("baseline (alpha 0.3, sample fit)", MAIN_ALPHA)] + [(f"alpha {a:g}", a) for a in ALPHAS]
    for tag, alpha in runs:
        log(f"\n-- {tag} --")
        t0 = time.time()
        S = smooth(R, alpha)
        ds = S[:, :, None]
        k_el = None
        if alpha != MAIN_ALPHA:
            log("Elbow scan:")
            k_el, _ = elbow_scan(ds, f"Elbow scan -- alpha = {alpha:g}",
                                 os.path.join(out_dir, f"A2_elbow_alpha_{alpha:g}.png"))
        model = tskm(3).fit(ds[fit_idx])
        lab = model.predict(ds)
        names = pd.Series(lab).map(names_by_level(S[:, 0], lab)).to_numpy()
        log(f"k = 3 fitted and assigned ({time.time() - t0:.0f}s)")
        ct = crosstab(orig, names, GROUPS, "main labels", tag, GROUPS)
        log_table(ct, f"A2_crosstab_{alpha:g}" if alpha != MAIN_ALPHA else "A2_crosstab_baseline", out_dir, 0)
        m = per_age_means(S, names, GROUPS)
        means_by_run[tag] = m
        log_table(describe_means(m), f"A2_trajectories_{alpha:g}" if alpha != MAIN_ALPHA
                  else "A2_trajectories_baseline", out_dir)
        moves = int((((orig == "LS") & (names == "HD")) | ((orig == "HD") & (names == "LS"))).sum())
        summary[tag] = {**agreement(orig, names), "LS<->HD moves": moves,
                        **{f"{c} %": np.mean(names == c) * 100 for c in GROUPS},
                        "elbow k": float(k_el) if k_el is not None else np.nan}

        if k_el is not None and k_el != 3:
            t0 = time.time()
            lab2 = tskm(k_el).fit(ds[fit_idx]).predict(ds)
            names2 = pd.Series(lab2).map(names_by_level(S[:, 0], lab2)).to_numpy()
            log(f"Also k = {k_el} (the elbow's choice), fitted and assigned ({time.time() - t0:.0f}s):")
            cols = sorted(set(names2), key=lambda s: int(s[1:]))
            log_table(crosstab(orig, names2, GROUPS, "main labels", f"alpha {alpha:g}, k={k_el}", cols),
                      f"A2_crosstab_{alpha:g}_k{k_el}", out_dir, 0)
            log_table(describe_means(per_age_means(S, names2, cols)),
                      f"A2_trajectories_{alpha:g}_k{k_el}", out_dir)

    log("")
    log_table(pd.DataFrame(summary).T, "A2_alpha_summary", out_dir)
    log("Read each alpha row against the baseline row: the baseline shows how much agreement "
        "is lost only by fitting on a sample.")

    main_m = per_age_means(P, orig, GROUPS)
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    for ax, (tag, alpha) in zip(axes.ravel(), runs):
        m = means_by_run[tag]
        ref = main_m if alpha == MAIN_ALPHA else per_age_means(smooth(R, alpha), orig, GROUPS)
        for c in GROUPS:
            ax.plot(m.columns, m.loc[c], color=COLORS[c], lw=2.5, label=f"{c} (this run)")
            ax.plot(ref.columns, ref.loc[c], color=COLORS[c], lw=1.6, ls="--", label=f"{c} (main labels)")
            rows += [{"panel": tag, "labels": "this run", "cluster": c, "age": int(a), "mean": float(v)}
                     for a, v in zip(m.columns, m.loc[c])]
            rows += [{"panel": tag, "labels": "main labels", "cluster": c, "age": int(a), "mean": float(v)}
                     for a, v in zip(ref.columns, ref.loc[c])]
        ax.set_title(tag, fontsize=13)
        ax.set_xlim(0, P.shape[1] - 1)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="0.85", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Dyad age (years)", **LABEL_FONT)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Mean smoothed $r_{ij}$", **LABEL_FONT)
    axes[0, 0].legend(frameon=False, fontsize=11, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "A2_alpha_means_noadvisor.png"), dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "A2_alpha_means_data.csv"), index=False)

    log("\n-- k = 4 at alpha = 0.3 (C1 = lowest level at age 0) --")
    t0 = time.time()
    ds = P[:, :, None]
    lab4 = tskm(4).fit(ds[fit_idx]).predict(ds)
    names4 = pd.Series(lab4).map(names_by_level(P[:, 0], lab4, names=[], prefix="C")).to_numpy()
    cols4 = [f"C{i}" for i in range(1, 5)]
    log(f"fitted and assigned ({time.time() - t0:.0f}s)")
    log_table(crosstab(orig, names4, GROUPS, "main k=3", "k=4", cols4), "A2_k4_crosstab", out_dir, 0)
    m4 = per_age_means(P, names4, cols4)
    log_table(describe_means(m4), "A2_k4_trajectories", out_dir)
    log(f"ARI(main k=3, k=4) = {adjusted_rand_score(orig, names4):.3f}")

    rows = [{"model": "k=3", "cluster": c, "n": int((orig == c).sum()), "age": int(a), "mean": float(v)}
            for c in GROUPS for a, v in zip(main_m.columns, main_m.loc[c])]
    rows += [{"model": "k=4", "cluster": c, "n": int((names4 == c).sum()), "age": int(a), "mean": float(v)}
             for c in cols4 for a, v in zip(m4.columns, m4.loc[c])]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "A2_k4_means_data.csv"), index=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    for c in GROUPS:
        ax.plot(main_m.columns, main_m.loc[c], color=COLORS[c], lw=2.5, label=f"k = 3, {c}")
    for c in cols4:
        ax.plot(m4.columns, m4.loc[c], ls="--", marker="o", ms=4, lw=2, color=K4_COLORS[c],
                label=f"k = 4, {c} (n = {int((names4 == c).sum()):,})")
    ax.set_xlabel("Dyad age (years since first shared work)", **LABEL_FONT)
    ax.set_ylabel(r"Mean smoothed $r_{ij}$", **LABEL_FONT)
    ax.set_xlim(0, P.shape[1] - 1)
    ax.set_ylim(bottom=0)
    ax.grid(True, color="0.85", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=12)
    ax.legend(frameon=False, fontsize=11, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "A2_k4_means_noadvisor.png"), dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------
def main():
    args = parse_args()
    only = args.only or (RUN_ONLY or None)
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, "round1_report_noadvisor"
                               + (f"_{only}" if only else "") + ".txt")
    spath = SERIES_PKL or find_file("dyad_r_series_min5_age15_Wcorr.pkl")
    apath = ASSIGN_CSV or find_file("dyad_cluster_assignments.csv",
                                    must_contain=os.path.join("noadvisor_sweep_age15_Wcorr", "min05"))

    with open(spath, "rb") as fh:
        series = pickle.load(fh)["series"]
    norm = {}
    for k, v in series.items():
        a, b = int(k[0]), int(k[1])
        norm[(a, b) if a < b else (b, a)] = np.asarray(v, dtype=float).ravel()
    asg = pd.read_csv(apath, usecols=["a_idx", "b_idx", "cluster"])
    keys = [(min(a, b), max(a, b)) for a, b in zip(asg.a_idx.astype(int), asg.b_idx.astype(int))]
    missing = sum(k not in norm for k in keys)
    if missing:
        raise SystemExit(f"{missing:,} assigned dyads have no trajectory in the series file.")
    T = max(len(norm[k]) for k in keys)
    P = np.full((len(keys), T), np.nan)
    for i, k in enumerate(keys):
        P[i, :len(norm[k])] = norm[k]
    orig_map = names_by_level(P[:, 0], asg["cluster"].to_numpy())
    orig = asg["cluster"].map(orig_map).to_numpy()

    try:
        log("ROUND 1 (paper 4a) -- clustering WITHOUT the advisor-advisee pairs (tau = 5)")
        log(f"Series:      {spath}")
        log(f"Assignments: {apath}")
        log(f"Output:      {OUT_DIR}")
        log(f"Running:     {only or 'A1 and A2'}")
        n_complete = int((~np.isnan(P).any(axis=1)).sum())
        log(f"Dyads: {len(P):,}; complete trajectories: {n_complete:,}; series length up to {T}")
        mean0 = {c: float(np.mean(P[orig == c, 0])) for c in GROUPS}
        log("Mean smoothed intensity at age 0: " + ", ".join(f"{c} {v:.4f}" for c, v in mean0.items()))
        same = (len(P) == EXPECTED["n_all"] and n_complete == EXPECTED["n_complete"]
                and all(abs(mean0[c] - EXPECTED["r_age0"][c]) < 0.0015 for c in GROUPS))
        log("Sanity check against rq2_noadvisor_report.txt: " + ("OK" if same else "MISMATCH -- send this output"))

        if only in (None, "A1"):
            run_A1(P, orig, OUT_DIR, args.max_dyads_a1, keys)
        if only in (None, "A2"):
            run_A2(P, orig, OUT_DIR, args.fit_sample)
    finally:
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved report and figures to {OUT_DIR}")


if __name__ == "__main__":
    main()