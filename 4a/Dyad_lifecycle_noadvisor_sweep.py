#!/usr/bin/env python3
r"""
Dyad_lifecycle_noadvisor_sweep.py
=================================
Re-runs the lifecycle clustering WITHOUT the advisor-advisee dyads for every
minimum number of active years tau = 2, 3, ..., 15 (age cap 15, corrected W),
each exactly as in the paper's pipeline: same DTW time-series k-means, same
elbow scan on 5,000 trajectories, same random state, k chosen by the elbow.

Advisor-advisee dyads: the paper's main TPFG rule P@(2, theta) with the
Kulczynski + IR likelihood (column adv_theta of candidates_tpfg.csv from the
Advisor_TPFG.py run whose tpfg_summary.txt says likelihood = kulc+ir).
candidates_tpfg.csv covers every co-authorship pair of the network, so it
serves every tau, including tau < 5.

TRAJECTORIES
  A dyad's trajectory does not depend on tau (tau only decides which dyads
  are kept), so the trajectories are built ONCE, for tau = 2, by the
  project's own Dyad_lifecycle_build_series.py (with node_events_final),
  and every tau >= 3 is the subset of dyads with >= tau active years.
  This is verified against the existing tau = 5, 8, 10 series files: the
  dyads and the values must match. If they do not, the script stops.
  Building the tau = 2 series needs Neo4j running (retirement detection),
  exactly as in the original sweep; it runs only once and is reused.

OUTPUT
  noadvisor_sweep_age15_Wcorr\
      sweep_summary.txt / .csv     <- paste the .txt into the chat
      min02\ ... min15\            one folder per tau:
          noadvisor_report.txt, dyad_cluster_elbow.png,
          dyad_cluster_trajectories.png, noadvisor_vs_original.png
          (where an original clustering of that tau exists),
          dyad_cluster_assignments.csv

The sweep is resumable: a tau whose report exists is skipped, so after an
interruption just press Run again. Fast thresholds run first (15 -> 2).

Place this file in Analysis_results (next to Dyad_lifecycle_build_series.py)
and press Run.

REQUIREMENTS: numpy, pandas, pyarrow, matplotlib, tslearn, scikit-learn
"""

import os
import sys
import pickle
import subprocess
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tslearn.clustering import TimeSeriesKMeans  # noqa: E402
from tslearn.utils import to_time_series_dataset  # noqa: E402

# ----------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

TAUS = list(range(15, 1, -1))       # 15, 14, ..., 2  (fast ones first)
MAX_DYAD_AGE = 15
SUFFIX = lambda tau: f"_min{tau}_age{MAX_DYAD_AGE}_Wcorr"
BASE_TAU = 2                        # trajectories are built once for this tau

EXCLUDE_ADVISORS = True             # False = plain re-clustering of all dyads
EXCLUDE_COLUMN = "adv_theta"        # TPFG P@(2, theta), the paper's main rule
EXPECTED_LIKELIHOOD = "kulc+ir"

# Leave empty to search PROJECT_ROOT automatically.
BUILD_SERIES = r""                  # Dyad_lifecycle_build_series.py
NODE_EVENTS_FINAL = r""             # folder node_events_final
DYAD_EVENTS_DIR = r""               # folder dyad_events\dyad_events (used by build_series)
TPFG_CANDIDATES = r""               # candidates_tpfg.csv of the kulc+ir run

RESULTS_DIR = os.path.join(
    SCRIPT_DIR, f"{'noadvisor' if EXCLUDE_ADVISORS else 'alldyads'}_sweep_age{MAX_DYAD_AGE}_Wcorr")

# identical to Dyad_lifecycle_cluster.py
K_RANGE = range(1, 9)
RANDOM_STATE = 42
N_JOBS = -1
ELBOW_SAMPLE_SIZE = 5_000

NAMES3 = ["LS", "MR", "HD"]
COLORS = {"LS": "tab:blue", "MR": "tab:orange", "HD": "tab:red"}
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules"}


# ----------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------
class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, *lines):
        for line in lines:
            print(line, flush=True)
            self.lines.append(str(line))

    def header(self, title):
        self("", "=" * 78, title, "=" * 78)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.lines))


# ----------------------------------------------------------------------
# Locating inputs
# ----------------------------------------------------------------------
def walk():
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        yield dirpath, dirnames, filenames


def has_parquet(d):
    try:
        return any(f.endswith(".parquet") for f in os.listdir(d))
    except OSError:
        return False


def newest(paths, prefer_dir=None):
    paths = sorted(paths, key=os.path.getmtime, reverse=True)
    if prefer_dir:
        paths = sorted(paths, key=lambda p: not p.startswith(prefer_dir))
    return paths


def locate(log):
    log(f"searching under {PROJECT_ROOT} ...")
    bs, nef, de, cand = [], [], [], []
    series = {}
    assign = {}
    for dirpath, dirnames, filenames in walk():
        low = {f.lower(): f for f in filenames}
        if "dyad_lifecycle_build_series.py" in low:
            bs.append(os.path.join(dirpath, low["dyad_lifecycle_build_series.py"]))
        base = os.path.basename(dirpath)
        if base == "node_events_final" and has_parquet(dirpath):
            nef.append(dirpath)
        if base == "dyad_events" and os.path.basename(os.path.dirname(dirpath)) == "dyad_events" \
                and has_parquet(dirpath):
            de.append(dirpath)
        if "candidates_tpfg.csv" in filenames:
            cand.append(os.path.join(dirpath, "candidates_tpfg.csv"))
        for f in filenames:
            for tau in set(TAUS) | {BASE_TAU}:
                if f == f"dyad_r_series{SUFFIX(tau)}.pkl":
                    series.setdefault(tau, []).append(os.path.join(dirpath, f))
                if f == f"dyad_cluster_assignments{SUFFIX(tau)}.csv":
                    assign.setdefault(tau, []).append(os.path.join(dirpath, f))

    def one(configured, hits, what, prefer=None, accept=None):
        if configured:
            log(f"  {what}: {configured}")
            return configured
        if accept:
            for h in [h for h in hits if not accept(h)]:
                log(f"      (skipped, not a likelihood = {EXPECTED_LIKELIHOOD} run: {h})")
            hits = [h for h in hits if accept(h)]
        hits = newest(hits, prefer)
        if not hits:
            return None
        log(f"  {what}: {hits[0]}")
        for h in hits[1:]:
            log(f"      (also found, not used: {h})")
        return hits[0]

    bs_path = one(BUILD_SERIES, bs, "build_series", prefer=SCRIPT_DIR)
    bs_dir = os.path.dirname(bs_path) if bs_path else SCRIPT_DIR
    out = dict(
        build_series=bs_path,
        node_events_final=one(NODE_EVENTS_FINAL, nef, "node_events_final", prefer=bs_dir),
        dyad_events=one(DYAD_EVENTS_DIR, de, "dyad_events", prefer=bs_dir),
        candidates=one(TPFG_CANDIDATES, cand, "TPFG candidates",
                       accept=None if TPFG_CANDIDATES else tpfg_ok) if EXCLUDE_ADVISORS else None,
        series={t: newest(v, bs_dir)[0] for t, v in series.items()},
        assign={t: newest(v, bs_dir)[0] for t, v in assign.items()},
        bs_dir=bs_dir,
    )
    log(f"  existing series files for tau = {sorted(out['series'])}",
        f"  existing original clusterings for tau = {sorted(out['assign'])}")
    return out


def tpfg_ok(path):
    summ = os.path.join(os.path.dirname(path), "tpfg_summary.txt")
    if not os.path.exists(summ):
        return False
    with open(summ, encoding="utf-8", errors="ignore") as fh:
        return f"likelihood = {EXPECTED_LIKELIHOOD}," in fh.read()


# ----------------------------------------------------------------------
# Trajectories
# ----------------------------------------------------------------------
def norm_key(k):
    a, b = int(k[0]), int(k[1])
    return (a, b) if a < b else (b, a)


def align(keys_df, a, b):
    """positions in keys_df (columns a, b, normalized) of the pairs (a, b); -1 if absent"""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    q = pd.DataFrame({"a": np.minimum(a, b), "b": np.maximum(a, b), "q": np.arange(len(a))})
    m = q.merge(keys_df.reset_index().rename(columns={"index": "pos"}), on=["a", "b"], how="left")
    out = np.full(len(a), -1, dtype=np.int64)
    ok = m.pos.notna().to_numpy()
    out[m.q.to_numpy()[ok]] = m.pos.to_numpy()[ok].astype(np.int64)
    return out


def load_pkl(path):
    with open(path, "rb") as fh:
        p = pickle.load(fh)
    return p["series"], p.get("meta", {})


def ensure_base_series(inp, log):
    if BASE_TAU in inp["series"]:
        return inp["series"][BASE_TAU]
    if not (inp["build_series"] and inp["node_events_final"]):
        raise SystemExit("Need Dyad_lifecycle_build_series.py and node_events_final to build "
                         f"the tau = {BASE_TAU} series; set their paths at the top.")
    sfx = SUFFIX(BASE_TAU)
    target = os.path.join(inp["bs_dir"], f"run{sfx}", f"dyad_r_series{sfx}.pkl")
    cmd = [sys.executable, inp["build_series"], "--min-active-years", str(BASE_TAU),
           "--max-dyad-age", str(MAX_DYAD_AGE), "--node-events-dir", inp["node_events_final"],
           "--run-suffix", sfx]
    log("", f"Building the tau = {BASE_TAU} trajectories once (Neo4j must be running):",
        "$ " + " ".join(cmd))
    t0 = time.time()
    r = subprocess.run(cmd, cwd=inp["bs_dir"])
    if r.returncode != 0 or not os.path.exists(target):
        raise SystemExit(f"build_series failed (exit {r.returncode}); expected {target}")
    log(f"  done in {(time.time() - t0) / 60:.0f} min")
    return target


def active_years(dyad_events_dir, keys_df, log):
    """number of distinct years with joint work, for every base dyad (array)"""
    log(f"counting active years per dyad from {dyad_events_dir} ...")
    if dyad_events_dir.endswith(".csv"):
        ev = pd.read_csv(dyad_events_dir, usecols=["a_idx", "b_idx", "year"])
    else:
        ev = pd.read_parquet(dyad_events_dir, columns=["a_idx", "b_idx", "year"])
    a = ev.a_idx.to_numpy(np.int64)
    b = ev.b_idx.to_numpy(np.int64)
    ev = pd.DataFrame({"a": np.minimum(a, b), "b": np.maximum(a, b),
                       "year": ev.year.to_numpy(np.int64)}).drop_duplicates()
    n = ev.groupby(["a", "b"]).size().rename("n").reset_index()
    del ev
    pos = align(keys_df, n.a, n.b)
    ay = np.zeros(len(keys_df), dtype=np.int64)
    ok = pos >= 0
    ay[pos[ok]] = n.n.to_numpy()[ok]
    return ay


def verify(keys_df, ay, values, existing, log):
    """The subset rule (>= tau active years) must reproduce existing series files."""
    log("", "Verifying the subset rule against the existing series files:")
    all_ok = True
    for tau, path in sorted(existing.items()):
        if tau == BASE_TAU:
            continue
        ser, _ = load_pkl(path)
        ek = np.array([norm_key(k) for k in ser.keys()], dtype=np.int64).reshape(-1, 2)
        ev = list(ser.values())
        pos = align(keys_df, ek[:, 0], ek[:, 1])
        in_sub = np.zeros(len(keys_df), dtype=bool)
        in_sub[pos[pos >= 0]] = True
        sub = ay >= tau
        missing = int((pos < 0).sum() + (~sub[pos[pos >= 0]]).sum())   # in file, not in subset
        extra = int((sub & ~in_sub).sum())                               # in subset, not in file
        rng = np.random.default_rng(0)
        cand = np.flatnonzero(pos >= 0)
        samp = rng.choice(cand, min(20_000, len(cand)), replace=False) if len(cand) else []
        same = sum(len(ev[i]) == len(values[pos[i]]) and
                   np.allclose(ev[i], values[pos[i]], rtol=1e-9, atol=1e-12) for i in samp)
        ok = missing == 0 and extra == 0 and same == len(samp)
        all_ok &= ok
        log(f"  tau = {tau:>2}: file {len(ev):,} dyads, subset {int(sub.sum()):,}, "
            f"in file only {missing:,}, in subset only {extra:,}, identical values "
            f"{same:,}/{len(samp):,}  -> {'OK' if ok else 'MISMATCH'}")
        del ser, ev
    if not all_ok:
        raise SystemExit("The tau = 2 trajectories do not reproduce the existing files. "
                         "Send this output before going on.")


# ----------------------------------------------------------------------
# Clustering helpers (as in Dyad_lifecycle_cluster.py)
# ----------------------------------------------------------------------
def elbow_distances(ks, inertias):
    ks = np.asarray(list(ks), dtype=float)
    y = np.asarray(inertias, dtype=float)
    p1, p2 = np.array([ks[0], y[0]]), np.array([ks[-1], y[-1]])
    u = (p2 - p1) / np.linalg.norm(p2 - p1)
    return np.array([np.linalg.norm(np.array([k, v]) - (p1 + np.dot(np.array([k, v]) - p1, u) * u))
                     for k, v in zip(ks, y)])


def padded(series_list):
    L = max(len(s) for s in series_list)
    P = np.full((len(series_list), L), np.nan)
    for i, s in enumerate(series_list):
        P[i, :len(s)] = s
    return P


def mean_curve(P):
    with np.errstate(all="ignore"):
        mean, std = np.nanmean(P, axis=0), np.nanstd(P, axis=0)
    valid = np.sum(~np.isnan(P), axis=0) >= max(5, 0.01 * len(P))
    return mean, std, valid


def shape_row(P):
    mean, _, valid = mean_curve(P)
    ages = np.flatnonzero(valid)
    if len(ages) == 0:                       # very small cluster: use every observed age
        ages = np.flatnonzero(np.sum(~np.isnan(P), axis=0) > 0)
    m = mean[ages]
    pk = int(np.argmax(m))
    return dict(n=len(P), r_age0=m[0], peak_age=int(ages[pk]), peak=m[pk],
                rise_pct=100 * (m[pk] / m[0] - 1) if m[0] > 0 else np.nan,
                decline_pct=100 * (1 - m[-1] / m[pk]) if m[pk] > 0 else np.nan)


def names_by_level(P, labels):
    """Name clusters by mean level, low -> high: LS/MR/HD when k = 3, else C1..Ck."""
    with np.errstate(all="ignore"):
        lvl = pd.Series(np.nanmean(P, axis=1)).groupby(labels).mean().sort_values()
    k = len(lvl)
    nm = {c: (NAMES3[i] if k == 3 else f"C{i + 1}") for i, c in enumerate(lvl.index)}
    return np.array([nm[c] for c in labels]), [nm[c] for c in lvl.index]


def plot_curves(P, groups, out_png, title, dashed=None):
    ages = np.arange(P.shape[1])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    order = [g for g in NAMES3 if g in set(groups)] + sorted(set(groups) - set(NAMES3))
    palette = plt.cm.tab10(np.linspace(0, 1, max(len(order), 3)))
    for i, nm in enumerate(order):
        mem = P[groups == nm]
        mean, std, valid = mean_curve(mem)
        c = COLORS.get(nm, palette[i])
        ax.plot(ages[valid], mean[valid], lw=2, color=c, label=f"{nm} (n={len(mem):,})")
        if dashed is None:
            ax.fill_between(ages[valid], (mean - std)[valid], (mean + std)[valid],
                            color=c, alpha=0.15)
    if dashed is not None:
        for nm in [g for g in NAMES3 if g in set(dashed)]:
            mem = P[dashed == nm]
            mean, _, valid = mean_curve(mem)
            ax.plot(ages[valid], mean[valid], "--", lw=2, color=COLORS[nm],
                    label=f"{nm} original (n={len(mem):,})")
    ax.set_xlabel("Dyad age (years since first shared work)")
    ax.set_ylabel(r"Smoothed $r_{ij}(t)$")
    ax.set_title(title)
    ax.set_xticks(ages)
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------
# One threshold
# ----------------------------------------------------------------------
def run_tau(tau, keys_df, values, ay, excl_arr, inp, summary,
            select=None, out_dir=None, title=None):
    """Cluster the dyads with >= tau active years (or the boolean mask `select`),
    without the advisor-advisee dyads. The original clustering of tau is used
    for comparison when it exists."""
    out_dir = out_dir or os.path.join(RESULTS_DIR, f"min{tau:02d}")
    report = os.path.join(out_dir, "noadvisor_report.txt")
    row_csv = os.path.join(out_dir, "summary_row.csv")
    if os.path.exists(report) and os.path.exists(row_csv):
        print(f"[skip] tau = {tau}: already done ({report})")
        summary.append(pd.read_csv(row_csv).iloc[0].to_dict())
        return
    os.makedirs(out_dir, exist_ok=True)
    log = Log()
    T0 = time.time()
    log.header((title or f"tau = {tau} (>= {tau} active years)")
               + f", age cap {MAX_DYAD_AGE}, corrected W"
               + (", advisor-advisee dyads removed" if EXCLUDE_ADVISORS else ""))

    idx_all = np.flatnonzero(ay >= tau) if select is None else np.flatnonzero(select)
    is_excl = excl_arr[idx_all]
    idx = idx_all[~is_excl]
    log(f"selected dyads: {len(idx_all):,}; "
        f"advisor-advisee removed: {is_excl.sum():,} "
        f"({100 * is_excl.mean() if len(is_excl) else 0:.1f}%); "
        f"kept: {len(idx):,}")

    if len(idx) < 10 * max(K_RANGE):
        log(f"too few dyads to cluster (< {10 * max(K_RANGE)}) -- skipped")
        log.save(report)
        row = dict(tau=tau, dyads=len(idx_all), removed=int(is_excl.sum()), kept=len(idx))
        pd.DataFrame([row]).to_csv(row_csv, index=False)
        summary.append(row)
        return

    # original clustering of this tau, if it exists (named by level, not by index)
    orig = None
    if tau in inp["assign"]:
        oa = pd.read_csv(inp["assign"][tau], usecols=["a_idx", "b_idx", "cluster"])
        lab_base = np.full(len(keys_df), -1, dtype=np.int64)
        p_ = align(keys_df, oa.a_idx, oa.b_idx)
        lab_base[p_[p_ >= 0]] = oa.cluster.to_numpy()[p_ >= 0]
        lab_all = lab_base[idx_all]
        if (lab_all >= 0).all():
            P_all = padded([values[i] for i in idx_all])
            orig_all, _ = names_by_level(P_all, lab_all)
            del P_all
            g = pd.DataFrame({"orig": orig_all, "excl": is_excl}).groupby("orig").excl
            t = pd.DataFrame({"n": g.size(), "removed": g.sum()})
            t["removed_%"] = (100 * t.removed / t.n).round(1)
            log("", "removed by original cluster:", t.reindex(
                [c for c in NAMES3 if c in t.index]).to_string())
            orig = orig_all[~is_excl]
        else:
            log(f"(original labels of tau = {tau} do not cover these dyads -- comparison skipped)")

    series = [values[i] for i in idx]
    keys = keys_df.iloc[idx][["a", "b"]].to_numpy()

    # elbow
    rng = np.random.default_rng(RANDOM_STATE)
    scan = [series[i] for i in rng.choice(len(series), ELBOW_SAMPLE_SIZE, replace=False)] \
        if len(series) > ELBOW_SAMPLE_SIZE else series
    X_scan = to_time_series_dataset(scan)
    log("", f"elbow scan, k = 1..8, on {len(scan):,} of {len(series):,} trajectories ...")
    t0 = time.time()
    inertias = []
    for k in K_RANGE:
        m = TimeSeriesKMeans(n_clusters=k, metric="dtw", random_state=RANDOM_STATE, n_jobs=N_JOBS)
        m.fit(X_scan)
        inertias.append(m.inertia_)
        log(f"  k={k}: inertia={m.inertia_:.4f}")
    dist = elbow_distances(K_RANGE, inertias)
    k_star = int(list(K_RANGE)[int(np.argmax(dist))])
    second = int(list(K_RANGE)[int(np.argsort(dist)[-2])])
    margin = 100 * (dist.max() - np.sort(dist)[-2]) / dist.max()
    log(f"  elbow distances: " + ", ".join(f"k={k}: {d:.5f}" for k, d in zip(K_RANGE, dist)),
        f"  selected k = {k_star} (runner-up k = {second}, {margin:.1f}% lower)  "
        f"[{(time.time() - t0) / 60:.0f} min]")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(list(K_RANGE), inertias, marker="o")
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel("Inertia (DTW)")
    ax.set_title(f"Elbow scan, tau = {tau}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "dyad_cluster_elbow.png"), dpi=200)
    plt.close(fig)

    # final fit
    log(f"fitting k = {k_star} on {len(series):,} trajectories ...")
    t0 = time.time()
    labels = TimeSeriesKMeans(n_clusters=k_star, metric="dtw", random_state=RANDOM_STATE,
                              n_jobs=N_JOBS).fit_predict(to_time_series_dataset(series))
    log(f"  [{(time.time() - t0) / 60:.0f} min]")

    P = padded(series)
    names, order = names_by_level(P, labels)
    log("", "clusters (named by level, low -> high):")
    rows = []
    for nm in order:
        rows.append(dict(cluster=nm, share_pct=100 * np.mean(names == nm), **shape_row(P[names == nm])))
    with pd.option_context("display.width", 200):
        log(pd.DataFrame(rows).round(4).to_string(index=False))

    row = dict(tau=tau, dyads=len(idx_all), removed=int(is_excl.sum()), kept=len(idx),
               k=k_star, runner_up_k=second, elbow_margin_pct=round(margin, 1))
    for r in rows:
        row[f"{r['cluster']}_%"] = round(r["share_pct"], 2)
        row[f"{r['cluster']}_peak_age"] = r["peak_age"]
        row[f"{r['cluster']}_decline_%"] = round(r["decline_pct"], 1)

    if orig is not None:
        ct = pd.crosstab(pd.Series(orig, name="original"), pd.Series(names, name="new"))
        ct = ct.reindex(index=[c for c in NAMES3 if c in ct.index],
                        columns=[c for c in order if c in ct.columns])
        log("", "original (rows) vs. new (columns), row %:",
            (100 * ct.div(ct.sum(axis=1), axis=0)).round(1).to_string())
        try:
            from sklearn.metrics import adjusted_rand_score
            ari = adjusted_rand_score(orig, names)
            log(f"adjusted Rand index {ari:.3f}")
            row["ARI_vs_original"] = round(ari, 3)
        except ImportError:
            pass
        if k_star == 3:
            row["same_label_%"] = round(100 * np.mean(orig == names), 1)
        row["LS_to_HD_moves"] = int(np.sum(((orig == "LS") & np.isin(names, [order[-1]])) |
                                           ((orig == "HD") & np.isin(names, [order[0]]))))
        log("", "original clusters, removed dyads excluded (shape):")
        orows = [dict(cluster=nm, **shape_row(P[orig == nm])) for nm in NAMES3 if (orig == nm).any()]
        with pd.option_context("display.width", 200):
            log(pd.DataFrame(orows).round(4).to_string(index=False))
        plot_curves(P, names, os.path.join(out_dir, "noadvisor_vs_original.png"),
                    f"tau = {tau}: re-clustered (solid) vs. original (dashed)", dashed=orig)

    plot_curves(P, names, os.path.join(out_dir, "dyad_cluster_trajectories.png"),
                f"Dyad lifecycle clusters, tau = {tau}")
    out = pd.DataFrame(keys, columns=["a_idx", "b_idx"])
    out["cluster"] = labels
    out["cluster_name"] = names
    if orig is not None:
        out["cluster_original"] = orig
    out.to_csv(os.path.join(out_dir, "dyad_cluster_assignments.csv"), index=False)
    log("", f"total {(time.time() - T0) / 60:.0f} min")
    log.save(report)
    pd.DataFrame([row]).to_csv(row_csv, index=False)
    summary.append(row)


# ----------------------------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log = Log()
    log.header("No-advisor lifecycle clustering, tau = " + ", ".join(map(str, sorted(TAUS))))
    inp = locate(log)
    if EXCLUDE_ADVISORS and not inp["candidates"]:
        raise SystemExit("candidates_tpfg.csv of a kulc+ir run not found; set TPFG_CANDIDATES.")
    if not inp["dyad_events"]:
        raise SystemExit("dyad_events\\dyad_events not found; set DYAD_EVENTS_DIR.")

    base_path = ensure_base_series(inp, log)
    log(f"loading the tau = {BASE_TAU} trajectories: {base_path}")
    base_series, _ = load_pkl(base_path)
    keys_df = pd.DataFrame([norm_key(k) for k in base_series], columns=["a", "b"])
    values = list(base_series.values())
    del base_series
    log(f"  {len(keys_df):,} dyads")
    ay = active_years(inp["dyad_events"], keys_df, log)
    verify(keys_df, ay, values, inp["series"], log)

    excl_arr = np.zeros(len(keys_df), dtype=bool)
    if EXCLUDE_ADVISORS:
        c = pd.read_csv(inp["candidates"], usecols=["advisee", "advisor", EXCLUDE_COLUMN])
        f = c[EXCLUDE_COLUMN].astype(str).str.lower().isin(["true", "1"]).to_numpy()
        p_ = align(keys_df, c.advisee.to_numpy()[f], c.advisor.to_numpy()[f])
        excl_arr[p_[p_ >= 0]] = True
        log(f"advisor-advisee pairs in the network ({EXCLUDE_COLUMN}): {int(f.sum()):,}; "
            f"among the tau = {BASE_TAU} dyads: {int(excl_arr.sum()):,}")
    log.save(os.path.join(RESULTS_DIR, "sweep_log.txt"))

    summary = []
    for tau in TAUS:
        run_tau(tau, keys_df, values, ay, excl_arr, inp, summary)
        s = pd.DataFrame(summary).sort_values("tau")
        s.to_csv(os.path.join(RESULTS_DIR, "sweep_summary.csv"), index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 60):
            txt = s.to_string(index=False)
        with open(os.path.join(RESULTS_DIR, "sweep_summary.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(log.lines) + "\n\nSUMMARY ACROSS THRESHOLDS\n" + txt + "\n")
    print(f"\nDone. Results in {RESULTS_DIR}")


if __name__ == "__main__":
    main()