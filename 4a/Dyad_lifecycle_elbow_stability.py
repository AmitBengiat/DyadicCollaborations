#!/usr/bin/env python3
r"""
Elbow stability at tau = 5 -- how often does the elbow criterion select each k
when the scan is repeated on different random subsamples of 5,000 trajectories?

WHY
  The number of lifecycle clusters is chosen by the elbow criterion on a random
  subsample of 5,000 trajectories. Without advisor-advisee pairs, one run at
  tau = 5 selected k = 2 and another (the sweep) selected k = 3, so the choice
  depends on the subsample. This script repeats the scan on several subsamples,
  for two samples:
    main      all dyads with >= 5 active years            (paper: 188,099)
    noadvisor the same, without the TPFG-identified pairs (paper: 145,604)

PROCEDURE (identical to the paper's clustering)
  For each sample and each seed: draw 5,000 trajectories with
  np.random.default_rng(seed).choice, fit DTW TimeSeriesKMeans for k = 1..8
  (random_state = 42, as in the original runs), and select the k farthest from
  the straight line joining the inertia curve's endpoints (k = 1 and k = 8).
  Only the subsample changes between seeds. Seed 42 is the seed of the original
  runs.

OUTPUT
  elbow_stability_min5\
      elbow_stability_report.txt   <- paste this into the chat
      elbow_stability_runs.csv     one row per sample and seed
      elbow_stability.png          elbow distances by k, one line per seed

The script is resumable: finished (sample, seed) runs are read from the CSV
and skipped, so after an interruption just press Run again. Each scan takes
about 15-25 minutes; 2 samples x 10 seeds take about 5-8 hours.

Place this file in Analysis_results (next to run_min5_age15_Wcorr) and press Run.

REQUIREMENTS: numpy, pandas, matplotlib, tslearn, scikit-learn
"""

import os
import pickle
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

RUN_SUFFIX = "_min5_age15_Wcorr"
SAMPLES = ["main", "noadvisor"]              # remove one to run only the other
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]      # 42 = the seed of the original runs

# identical to the paper's clustering
K_RANGE = list(range(1, 9))
KMEANS_RANDOM_STATE = 42
N_JOBS = -1
ELBOW_SAMPLE_SIZE = 5_000

EXCLUDE_COLUMN = "adv_theta"                 # TPFG P@(2, theta), the paper's main rule
EXPECTED_LIKELIHOOD = "kulc+ir"
EXPECTED_KEPT = {"main": 188_099, "noadvisor": 145_604}   # counts in the paper

# Leave empty to search PROJECT_ROOT automatically.
SERIES_PATH = r""                            # dyad_r_series_min5_age15_Wcorr.pkl
TPFG_DYADS_PATH = r""                        # dyads_tpfg.csv of the kulc+ir run

OUT_DIR = os.path.join(SCRIPT_DIR, "elbow_stability_min5")
RUNS_CSV = os.path.join(OUT_DIR, "elbow_stability_runs.csv")
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules"}

REPORT = []


def say(*lines):
    for line in lines:
        print(line, flush=True)
        REPORT.append(str(line))


def header(title):
    say("", "=" * 78, title, "=" * 78)


# ----------------------------------------------------------------------
# Locating inputs
# ----------------------------------------------------------------------
def find_all(filename):
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if filename in filenames:
            hits.append(os.path.join(dirpath, filename))
    return sorted(hits, key=os.path.getmtime, reverse=True)


def is_expected_tpfg_run(dyads_csv):
    summ = os.path.join(os.path.dirname(dyads_csv), "tpfg_summary.txt")
    if not os.path.exists(summ):
        return False
    with open(summ, encoding="utf-8", errors="ignore") as fh:
        return f"likelihood = {EXPECTED_LIKELIHOOD}," in fh.read()


def pick(configured, filename, what, prefer=None, accept=None):
    if configured:
        if not os.path.exists(configured):
            raise SystemExit(f"{what}: not found: {configured}")
        say(f"  {what}: {configured}")
        return configured
    hits = find_all(filename)
    if accept:
        for h in [h for h in hits if not accept(h)]:
            say(f"      (skipped, not a {EXPECTED_LIKELIHOOD} run: {h})")
        hits = [h for h in hits if accept(h)]
    if prefer:
        hits = sorted(hits, key=lambda h: prefer not in h)
    if not hits:
        raise SystemExit(f"Could not find {filename} under {PROJECT_ROOT}. "
                         f"Paste its full path at the top of this file.")
    say(f"  {what}: {hits[0]}")
    for h in hits[1:]:
        say(f"      (also found, not used: {h})")
    return hits[0]


# ----------------------------------------------------------------------
# Elbow (same procedure as the paper's clustering)
# ----------------------------------------------------------------------
def elbow_distances(ks, inertias):
    ks = np.asarray(ks, dtype=float)
    inertias = np.asarray(inertias, dtype=float)
    p1 = np.array([ks[0], inertias[0]])
    p2 = np.array([ks[-1], inertias[-1]])
    unit = (p2 - p1) / np.linalg.norm(p2 - p1)
    dist = []
    for k, inertia in zip(ks, inertias):
        p = np.array([k, inertia])
        proj = p1 + np.dot(p - p1, unit) * unit
        dist.append(float(np.linalg.norm(p - proj)))
    return dist


def scan(series_list, seed):
    rng = np.random.default_rng(seed)
    if ELBOW_SAMPLE_SIZE and len(series_list) > ELBOW_SAMPLE_SIZE:
        idx = rng.choice(len(series_list), size=ELBOW_SAMPLE_SIZE, replace=False)
        sub = [series_list[i] for i in idx]
    else:
        sub = series_list
    X = to_time_series_dataset(sub)
    inertias = []
    t_scan = time.time()
    for k in K_RANGE:
        t_k = time.time()
        m = TimeSeriesKMeans(n_clusters=k, metric="dtw",
                             random_state=KMEANS_RANDOM_STATE, n_jobs=N_JOBS)
        m.fit(X)
        inertias.append(float(m.inertia_))
        # progress only (not written to the report): the scan has no output otherwise
        print(f"      k={k}: inertia={m.inertia_:.4f}  "
              f"[{time.time() - t_k:.0f}s; {(time.time() - t_scan) / 60:.1f} min so far]",
              flush=True)
    dist = elbow_distances(K_RANGE, inertias)
    order = np.argsort(dist)[::-1]
    best, second = int(order[0]), int(order[1])
    margin = 100 * (dist[best] - dist[second]) / dist[best] if dist[best] > 0 else np.nan
    return inertias, dist, K_RANGE[best], K_RANGE[second], margin


# ----------------------------------------------------------------------
def load_samples():
    header("Inputs")
    say(f"searching under {PROJECT_ROOT} ...")
    series_path = pick(SERIES_PATH, f"dyad_r_series{RUN_SUFFIX}.pkl", "series",
                       prefer="Analysis_results")
    with open(series_path, "rb") as fh:
        payload = pickle.load(fh)
    series_dict = payload["series"] if isinstance(payload, dict) and "series" in payload \
        else payload
    keys = list(series_dict.keys())
    norm = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in keys]
    say(f"trajectories with >= 5 active years: {len(keys):,}")

    samples = {}
    if "main" in SAMPLES:
        samples["main"] = [series_dict[k] for k in keys]
    if "noadvisor" in SAMPLES:
        tpfg_path = pick(TPFG_DYADS_PATH, "dyads_tpfg.csv", "TPFG dyads",
                         accept=None if TPFG_DYADS_PATH else is_expected_tpfg_run)
        tp = pd.read_csv(tpfg_path, usecols=["dyad_id", EXCLUDE_COLUMN])
        flag = tp[EXCLUDE_COLUMN].astype(str).str.lower().isin(["true", "1"])
        ids = tp.dyad_id.astype(str).str.split("|", n=1, expand=True).astype(np.int64)
        excl = {(min(a, b), max(a, b)) for a, b in zip(ids[0][flag], ids[1][flag])}
        keep = [k for k, n in zip(keys, norm) if n not in excl]
        samples["noadvisor"] = [series_dict[k] for k in keep]
        say(f"flagged by TPFG ({EXCLUDE_COLUMN}, {EXPECTED_LIKELIHOOD}): "
            f"{len(keys) - len(keep):,}")
    for name, lst in samples.items():
        exp = EXPECTED_KEPT.get(name)
        note = "OK" if exp == len(lst) else f"DIFFERENT from the paper ({exp:,}) -- check inputs"
        say(f"sample {name:<10s}: {len(lst):,} trajectories  [{note}]")
    return samples


def plot(runs):
    names = [s for s in SAMPLES if s in set(runs["sample"])]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4), squeeze=False)
    for ax, name in zip(axes[0], names):
        sub = runs[runs["sample"] == name]
        for _, r in sub.iterrows():
            d = [r[f"dist_k{k}"] for k in K_RANGE]
            ax.plot(K_RANGE, d, marker="o", alpha=0.6,
                    lw=2.2 if r["seed"] == 42 else 1.0,
                    label=f"seed {int(r['seed'])} (k={int(r['k'])})")
        ax.set_xlabel("k (number of clusters)")
        ax.set_ylabel("Distance from the chord (elbow criterion)")
        ax.set_title(f"{name}: {len(sub)} subsamples of {ELBOW_SAMPLE_SIZE:,}", fontsize=9)
        ax.set_xticks(K_RANGE)
        ax.legend(frameon=False, fontsize=6, ncol=2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "elbow_stability.png"), dpi=200)
    plt.close(fig)


def summarize(runs):
    header("SUMMARY")
    for name in SAMPLES:
        sub = runs[runs["sample"] == name].sort_values("seed")
        if sub.empty:
            continue
        say("", f"--- {name}: {len(sub)} subsamples of {ELBOW_SAMPLE_SIZE:,} trajectories")
        cols = ["seed", "k", "runner_up", "margin_%"] + [f"dist_k{k}" for k in K_RANGE]
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            say(sub[cols].round({"margin_%": 1, **{f"dist_k{k}": 5 for k in K_RANGE}})
                .to_string(index=False))
        freq = sub["k"].value_counts().sort_index()
        say("selected k: " + ", ".join(f"k={int(k)}: {int(v)} of {len(sub)}"
                                       for k, v in freq.items()))
        say(f"margin over the runner-up: median {sub['margin_%'].median():.1f}%, "
            f"range {sub['margin_%'].min():.1f}-{sub['margin_%'].max():.1f}%")
        s42 = sub[sub["seed"] == 42]
        if len(s42):
            say(f"seed 42 (original runs' seed): k = {int(s42['k'].iloc[0])}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    T0 = time.time()
    header("Elbow stability at tau = 5 (repeated subsamples)")
    say(f"k = {K_RANGE[0]}..{K_RANGE[-1]}, subsample = {ELBOW_SAMPLE_SIZE:,}, "
        f"DTW TimeSeriesKMeans(random_state={KMEANS_RANDOM_STATE}), seeds = {SEEDS}")
    samples = load_samples()

    runs = pd.read_csv(RUNS_CSV) if os.path.exists(RUNS_CSV) else pd.DataFrame()
    done = set(zip(runs["sample"], runs["seed"])) if len(runs) else set()
    if done:
        say(f"\nresuming: {len(done)} runs already in {RUNS_CSV}")

    header("Scans")
    for name in SAMPLES:
        for seed in SEEDS:
            if (name, seed) in done:
                continue
            t0 = time.time()
            say(f"{name}, seed {seed} ...")
            print("      (one scan takes about 15-25 minutes; a line appears after each k)",
                  flush=True)
            inertias, dist, k, k2, margin = scan(samples[name], seed)
            row = {"sample": name, "seed": seed, "n": len(samples[name]), "k": k,
                   "runner_up": k2, "margin_%": margin}
            row.update({f"inertia_k{kk}": v for kk, v in zip(K_RANGE, inertias)})
            row.update({f"dist_k{kk}": v for kk, v in zip(K_RANGE, dist)})
            runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
            runs.to_csv(RUNS_CSV, index=False)      # saved after every scan
            say(f"   selected k = {k} (runner-up k = {k2}, {margin:.1f}% lower)  "
                f"[{(time.time() - t0) / 60:.0f} min]")

    summarize(runs)
    plot(runs)
    say("", f"total {(time.time() - T0) / 60:.0f} min")
    with open(os.path.join(OUT_DIR, "elbow_stability_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(REPORT) + "\n")
    print(f"\nSaved report to {OUT_DIR}")


if __name__ == "__main__":
    main()