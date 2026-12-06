#!/usr/bin/env python3
"""
Paper 4a -- Stage 2, round 1: two checks on the lifecycle clustering.

  A1  SHAPE VS. LEVEL. On the complete trajectories (observed for all 16 years,
      the same 73,423 dyads as the complete-trajectory check):
        (a) partitions the variance of log smoothed intensity into level and
            shape components (exact for a balanced dyad x age matrix);
        (b) re-clusters the level-free (dyad-centred) trajectories, to see
            whether distinct shapes exist beyond the level.
  A2  SENSITIVITY of the clustering to the smoothing parameter alpha
      (0.1, 0.5, 1.0 = no smoothing) and to k = 4.

Inputs and settings are those of Dyad_lifecycle_cluster.py and
Dyad_lifecycle_cluster_complete_check.py:
  run<suffix>/dyad_r_series<suffix>.pkl              smoothed series, alpha = 0.3
  run<suffix>/dyad_cluster_assignments<suffix>.csv   main cluster labels
  TimeSeriesKMeans(metric="dtw", random_state=42, n_jobs=-1), tslearn defaults;
  elbow scan on a 5,000-series sample (np.random.default_rng(42)), k = 1..8,
  same find_elbow_k; clusters named LS / MR / HD by mean intensity at age 0.

The stored series were smoothed by exponential_smooth() of
Dyad_lifecycle_build_series.py (recursive, initialised at the first value).
A2 recovers the unsmoothed r_ij(<= t) exactly by inverting that recursion
(checked by re-smoothing) and re-smooths it with the other alphas.

RUNTIME (from the complete-trajectory check: elbow scan ~15 min; DTW fit on
the 73k complete trajectories 30-90 min):
  A1  one elbow scan + one DTW fit on the complete trajectories.
  A2  each k = 3 model is FITTED on the same random sample of FIT_SAMPLE dyads
      (default 30,000) and then ASSIGNED (predict) to all 188,099 dyads, so
      agreement is measured on the full sample. A baseline fit with
      alpha = 0.3 on the same sample separates the effect of alpha from the
      effect of fitting on a sample. Plus one elbow scan per alpha, and k = 4.
  Run A1 first (Parameters: --only A1), then A2 (--only A2), or both (default).

Place this script next to Dyad_lifecycle_cluster.py; if the run folder is not
there, it is searched for in the project. Just press Run in PyCharm.

Output (in a new folder round1_4a<suffix>/ created next to this script):
  round1_report<suffix>.txt    <- paste this into the chat
  A1_level_free_shapes.png, A1_shape_clusters_dtw.png,
  A2_alpha_means.png, A2_k4_means.png   <- upload these
  *.csv                        full tables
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
MAIN_ALPHA        = 0.3   # ALPHA of Dyad_lifecycle_build_series.py

# Round 1 settings
ALPHAS      = (0.1, 0.5, 1.0)   # A2 (1.0 = no smoothing)
FIT_SAMPLE  = 30_000            # A2: dyads used to fit each model (then assigned to all)

PAIR   = ["a_idx", "b_idx"]
GROUPS = ["LS", "MR", "HD"]
COLORS = dict(zip(GROUPS, plt.cm.tab10([0, 1, 2])))
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events", "node_events",
             "node_events_final", "node_events_corrected", "node_summary_corrected"}
# Values reported in the paper for the main run, used as a sanity check
EXPECTED = {"_min5_age15_Wcorr": {"n_all": 188_099, "n_complete": 73_423,
                                  "r_age0": {"LS": 0.009, "MR": 0.067, "HD": 0.238}}}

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
    p.add_argument("--run-suffix", type=str, default="_min5_age15_Wcorr")
    p.add_argument("--only", choices=["A1", "A2"], default=None)
    p.add_argument("--max-dyads-a1", type=int, default=0,
                   help="A1: fit the shape clustering on a random sample of this many complete "
                        "trajectories (0 = all). The variance partition always uses all of them.")
    p.add_argument("--fit-sample", type=int, default=FIT_SAMPLE,
                   help="A2: number of dyads used to fit each model (0 = all 188k; slow).")
    return p.parse_args()


# ----------------------------------------------------------------------
# Identical to Dyad_lifecycle_cluster_complete_check.py / Dyad_lifecycle_cluster.py
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def tskm(k):
    from tslearn.clustering import TimeSeriesKMeans
    return TimeSeriesKMeans(n_clusters=k, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS)


def elbow_scan(ds, title, out_png):
    """Elbow scan exactly as in the clustering script; ds is (n, T, 1), NaN-padded."""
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
    """exponential_smooth() of build_series, applied row-wise to a NaN-padded matrix."""
    S = np.empty_like(R)
    S[:, 0] = R[:, 0]
    for a in range(1, R.shape[1]):
        S[:, a] = alpha * R[:, a] + (1 - alpha) * S[:, a - 1]
    return S


def unsmooth(S, alpha):
    """Exact inverse of smooth()."""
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
    """Exact orthogonal partition of the variance of a balanced dyad x age matrix:
    X_ia - mean = level_i + age_a + shape_ia. With groups, the level is split into
    between- and within-cluster parts and the shape into a cluster-specific age
    profile and a dyad-specific deviation. Shares sum to 1."""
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


def run_A1(P, orig, out_dir, max_dyads):
    log("\n" + "=" * 78)
    log("A1: SHAPE VS. LEVEL -- complete trajectories")
    log("=" * 78)
    T = P.shape[1]
    complete = ~np.isnan(P).any(axis=1)
    X = np.log(P[complete])
    g = orig[complete]
    ok = np.isfinite(X).all(axis=1)
    if not ok.all():
        log(f"NOTE: {int((~ok).sum()):,} complete series with non-positive values dropped.")
        X, g = X[ok], g[ok]
    log(f"Complete trajectories (ages 0-{T - 1}): {len(X):,}")
    log("Original cluster shares among them (%): " +
        ", ".join(f"{c} {np.mean(g == c) * 100:.1f}" for c in GROUPS)
        + "   [complete-trajectory check: LS 71.8, MR 23.7, HD 4.5]")

    # ---------------- (a) variance partition, log scale ----------------
    log("\n--- A1(a): share of the variance of log smoothed intensity (dyads x ages) ---")
    log_table(pd.DataFrame({"all dyads": partition(X, g)}).T, "A1a_partition_overall", out_dir, 4)
    log_table(pd.DataFrame({c: partition(X[g == c]) for c in GROUPS}).T,
              "A1a_partition_within_cluster", out_dir, 4)
    sh = partition(X, g)
    log(f"KEY RATIO  between-cluster level / cluster-specific shape = "
        f"{sh['level_between_clusters'] / sh['cluster_specific_shape']:.1f}")

    Z = X - X.mean(axis=1, keepdims=True)           # level-free trajectories
    mean_c = pd.DataFrame({c: Z[g == c].mean(0) for c in GROUPS}).T
    sd_c = pd.DataFrame({c: Z[g == c].std(0) for c in GROUPS}).T
    log_table(mean_c, "A1a_level_free_means_by_cluster", out_dir)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for c in GROUPS:
        ax.plot(range(T), mean_c.loc[c], marker="o", ms=3, color=COLORS[c], label=f"{c} (n={int((g == c).sum()):,})")
        ax.fill_between(range(T), mean_c.loc[c] - sd_c.loc[c], mean_c.loc[c] + sd_c.loc[c],
                        color=COLORS[c], alpha=0.15)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("Dyad age (years since first shared work)")
    ax.set_ylabel(r"log $\tilde r_{ij}$ minus the dyad's mean")
    ax.set_title(r"Level-free shape of the original clusters (complete trajectories; $\pm$1 SD)", fontsize=9)
    ax.set_xticks(range(T))
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "A1_level_free_shapes.png"), dpi=300)
    plt.close(fig)

    # ---------------- (b) clustering of the level-free trajectories ----------------
    log("\n--- A1(b): clustering of the level-free trajectories ---")
    ds = Z[:, :, None]
    k_star, inertias = elbow_scan(ds, "Elbow scan -- level-free complete trajectories",
                                  os.path.join(out_dir, "A1_shape_elbow.png"))
    if max_dyads and len(Z) > max_dyads:
        fit_idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(Z), max_dyads, replace=False))
        log(f"Shape models fitted on a random sample of {len(fit_idx):,} complete trajectories.")
    else:
        fit_idx = np.arange(len(Z))
    Zf, Xf, gf = Z[fit_idx], X[fit_idx], g[fit_idx]

    labs = {}
    t0 = time.time()
    labs["dtw"] = tskm(k_star).fit_predict(ds[fit_idx])
    log(f"DTW k-means, k = {k_star}: fit took {time.time() - t0:.0f}s")
    labs["euclid"] = KMeans(n_clusters=k_star, n_init=10, random_state=RANDOM_STATE).fit_predict(Zf)

    named = {}
    for metric, lab in labs.items():
        # S1 = most declining ... Sk = most rising (net change from age 0 to the last age)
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
        ax.set_title(f"Shape clusters of the level-free trajectories ({metric}, k = {k_star})", fontsize=9)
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


# ----------------------------------------------------------------------
# A2: sensitivity to alpha and k
# ----------------------------------------------------------------------
def run_A2(P, orig, out_dir, fit_sample):
    log("\n" + "=" * 78)
    log("A2: SENSITIVITY TO ALPHA AND k -- all dyads of the run")
    log("=" * 78)
    n = len(P)
    R = unsmooth(P, MAIN_ALPHA)
    err = np.nanmax(np.abs(smooth(R, MAIN_ALPHA) - P))
    log(f"Unsmoothed series recovered from the stored alpha = {MAIN_ALPHA} series; "
        f"max re-smoothing error = {err:.2e}; min r = {np.nanmin(R):.2e}")
    if np.nanmin(R) < -1e-9:
        log("WARNING: negative recovered values -- the stored series may not be alpha = 0.3 smoothed.")

    if fit_sample and n > fit_sample:
        fit_idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(n, fit_sample, replace=False))
        log(f"Each model is fitted on the same random sample of {len(fit_idx):,} dyads and assigned to all {n:,}.")
    else:
        fit_idx = np.arange(n)
        log(f"Each model is fitted on all {n:,} dyads.")

    summary, means_by_run, elbows = {}, {}, {}
    runs = [("baseline (alpha 0.3, sample fit)", MAIN_ALPHA)] + [(f"alpha {a:g}", a) for a in ALPHAS]
    for tag, alpha in runs:
        log(f"\n-- {tag} --")
        t0 = time.time()
        S = smooth(R, alpha)
        ds = S[:, :, None]
        k_el = None
        if alpha != MAIN_ALPHA:
            log("Elbow scan:")
            k_el, inert = elbow_scan(ds, f"Elbow scan -- alpha = {alpha:g}",
                                     os.path.join(out_dir, f"A2_elbow_alpha_{alpha:g}.png"))
            elbows[f"alpha = {alpha:g}"] = inert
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
    log("Baseline elbow k: 3, from the main run (not re-scanned). Read each alpha row against the "
        "baseline row: the baseline shows how much agreement is lost only by fitting on a sample.")

    # one figure: per-age means of each run, with the main labels' means (dashed) for reference
    main_m = per_age_means(P, orig, GROUPS)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (tag, alpha) in zip(axes.ravel(), runs):
        m = means_by_run[tag]
        ref = main_m if alpha == MAIN_ALPHA else per_age_means(smooth(R, alpha), orig, GROUPS)
        for c in GROUPS:
            ax.plot(m.columns, m.loc[c], color=COLORS[c], lw=2, label=f"{c} (this run)")
            ax.plot(ref.columns, ref.loc[c], color=COLORS[c], lw=1, ls="--", label=f"{c} (main labels)")
        ax.set_title(tag, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Dyad age")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Mean smoothed $r_{ij}$")
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "A2_alpha_means.png"), dpi=300)
    plt.close(fig)

    # ---------------- k = 4 at the main alpha ----------------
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

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for c in GROUPS:
        ax.plot(main_m.columns, main_m.loc[c], color=COLORS[c], lw=2, label=f"k=3 {c}")
    for c in cols4:
        ax.plot(m4.columns, m4.loc[c], ls="--", marker="o", ms=3,
                label=f"k=4 {c} (n={int((names4 == c).sum()):,})")
    ax.set_xlabel("Dyad age (years since first shared work)")
    ax.set_ylabel(r"Mean smoothed $r_{ij}$")
    ax.set_title("Mean trajectories: k = 3 main labels (solid) vs k = 4 (dashed)", fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "A2_k4_means.png"), dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------
def main():
    args = parse_args()
    suffix = args.run_suffix
    run_dir = find_run_dir(suffix)
    out_dir = os.path.join(SCRIPT_DIR, f"round1_4a{suffix}")   # next to this script
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, f"round1_report{suffix}"
                               + (f"_{args.only}" if args.only else "") + ".txt")

    keys, series_list, _ = load_series(os.path.join(run_dir, f"dyad_r_series{suffix}.pkl"))
    assign = pd.read_csv(os.path.join(run_dir, f"dyad_cluster_assignments{suffix}.csv"),
                         usecols=PAIR + ["cluster"])
    kd = pd.DataFrame(keys, columns=PAIR)
    kd["pos"] = np.arange(len(kd))
    kd = kd.merge(assign, on=PAIR, how="left")
    if kd["cluster"].isna().any():
        raise ValueError("Some series have no row in the assignments file -- wrong run folder?")

    T = max(len(np.ravel(s)) for s in series_list)
    P = np.full((len(series_list), T), np.nan)
    for i, s in enumerate(series_list):
        s = np.asarray(s, dtype=float).ravel()
        P[i, :len(s)] = s
    kd = kd.sort_values("pos")
    orig_map = names_by_level(P[:, 0], kd["cluster"].to_numpy())
    orig = kd["cluster"].map(orig_map).to_numpy()

    try:
        log(f"ROUND 1 (paper 4a) -- run {suffix}")
        log(f"Run folder: {run_dir}")
        log(f"Output folder: {out_dir}")
        log(f"Settings as in Dyad_lifecycle_cluster.py: DTW k-means, random_state={RANDOM_STATE}, "
            f"elbow on a {ELBOW_SAMPLE_SIZE:,}-series sample, k in {K_RANGE.start}..{K_RANGE.stop - 1}; "
            f"stored series smoothed with alpha = {MAIN_ALPHA}.")
        log("Original clusters named by mean intensity at age 0: " +
            ", ".join(f"cluster {c} = {nm}" for c, nm in orig_map.items()))
        n_complete = int((~np.isnan(P).any(axis=1)).sum())
        log(f"Dyads: {len(P):,}; complete trajectories: {n_complete:,}; series length up to {T}")
        mean0 = {c: float(np.mean(P[orig == c, 0])) for c in GROUPS}
        log("Mean smoothed intensity at age 0: " + ", ".join(f"{c} {v:.3f}" for c, v in mean0.items()))
        exp = EXPECTED.get(suffix)
        if exp:
            same = (len(P) == exp["n_all"] and n_complete == exp["n_complete"]
                    and all(abs(mean0[c] - exp["r_age0"][c]) < 0.0015 for c in GROUPS))
            log("Sanity check against the paper: " + ("OK" if same else
                f"MISMATCH (paper: n = {exp['n_all']:,}, complete = {exp['n_complete']:,}, "
                f"r(0) = {exp['r_age0']}) -- check that this is the corrected run."))

        if args.only in (None, "A1"):
            run_A1(P, orig, out_dir, args.max_dyads_a1)
        if args.only in (None, "A2"):
            run_A2(P, orig, out_dir, args.fit_sample)
    finally:
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved report and figures to {out_dir}")


if __name__ == "__main__":
    main()