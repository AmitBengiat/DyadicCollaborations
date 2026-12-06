#!/usr/bin/env python3
"""
Direction B -- is the small relational share at onset an artifact of
joint output having almost no room to vary in a dyad's first year?

At dyad age 0, K (the number of joint publications) is 1 or 2 for most
dyads, so log K has little variance and its variance share is small almost
by construction. This script reports what is needed to answer a reviewer:

  1. Distribution of K at ages 0, 4, 9, 14 (share K = 1, 2, 3-4, >= 5;
     median, p90), overall and by cluster.
  2. Spread of each term: standard deviation, Var(term) / Var(log r), and
     the scale-free correlation corr(term, log r), next to the variance
     share Cov(term, log r) / Var(log r) (the latter must reproduce the
     pooled shares already reported -- a built-in check).
  3. The decomposition at age 0 restricted to dyads with K >= 2 and K >= 3
     in their first year (variance shares and how well K alone vs the
     structural terms predict the cluster).
  4. Median joint output by cluster and age (an intuitive summary for the
     paper: do intensive and non-intensive dyads differ in how much they
     publish together?).

Uses the same computation as Dyad_lifecycle_dirB_within_field.py: its
functions and input locators are loaded from that file, which is found
automatically anywhere in the project (in any letter case). No Neo4j
needed. Just press Run in PyCharm.
Output: dirB_within_field/dirB_age0_check_report<suffix>.txt
"""

import os
import argparse
import importlib.util

import numpy as np
import pandas as pd

WITHIN_FIELD_SCRIPT = r""   # full path to Dyad_lifecycle_dirB_within_field.py; empty = search

WF = None
TERMS = ["logK", "logTeam", "senior", "junior"]
GROUPS = ["LS", "MR", "HD"]
PAIR = ["a_idx", "b_idx"]
AGES = [0, 4, 9, 14]
SHORT = {"logK": "joint output (log K)", "logTeam": "team size", "senior": "senior output",
         "junior": "junior output", "logr": "log r"}

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def load_within_field():
    """Load Dyad_lifecycle_dirB_within_field.py from this folder or anywhere in
    the project, ignoring letter case (downloads may be saved in lowercase)."""
    target = "dyad_lifecycle_dirb_within_field.py"
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    if WITHIN_FIELD_SCRIPT:
        path = WITHIN_FIELD_SCRIPT
    else:
        hits = [os.path.join(here, f) for f in os.listdir(here) if f.lower() == target]
        if not hits:
            skip = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events",
                    "node_events", "node_events_final", "node_events_corrected"}
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in skip and not d.startswith("run_")]
                hits += [os.path.join(dirpath, f) for f in filenames if f.lower() == target]
        if not hits:
            raise FileNotFoundError("Dyad_lifecycle_dirB_within_field.py was not found in the project; "
                                    "set WITHIN_FIELD_SCRIPT at the top of this script.")
        path = max(hits, key=os.path.getmtime)   # the most recent copy if there are several
    print(f"Using the within-field script: {path}")
    spec = importlib.util.spec_from_file_location("dirb_within_field", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-suffix", type=str, default="_min5_age15_Wcorr")
    return p.parse_args()


def k_distribution(sub):
    K = sub["K"].to_numpy()
    return {"n": len(K),
            "K=1 %": (K == 1).mean() * 100,
            "K=2 %": (K == 2).mean() * 100,
            "K=3-4 %": ((K >= 3) & (K <= 4)).mean() * 100,
            "K>=5 %": (K >= 5).mean() * 100,
            "median K": float(np.median(K)),
            "p90 K": float(np.percentile(K, 90))}


def spread_table(sub):
    y = sub["logr"].to_numpy()
    vy = y.var(ddof=1)
    rows = {}
    for t in TERMS + ["logr"]:
        x = sub[t].to_numpy()
        rows[SHORT[t]] = {
            "SD": x.std(ddof=1),
            "Var(term)/Var(log r) %": x.var(ddof=1) / vy * 100,
            "corr(term, log r)": np.corrcoef(x, y)[0, 1] if t != "logr" else 1.0,
            "variance share %": np.cov(x, y, ddof=1)[0, 1] / vy * 100,
        }
    return pd.DataFrame(rows).T


def main():
    global WF
    args = parse_args()
    WF = load_within_field()
    suffix = args.run_suffix
    os.makedirs(WF.OUT_DIR, exist_ok=True)
    report_path = os.path.join(WF.OUT_DIR, f"dirB_age0_check_report{suffix}.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    run_dir = WF.find_dir(f"run{suffix}", WF.RUN_DIR)
    events_dir = WF.find_dir("dyad_events", WF.EVENTS_DIR,
                             accept=lambda p: os.path.exists(os.path.join(p, "node_index.csv")),
                             prefer_near=os.path.dirname(run_dir))
    ne_dir = WF.find_dir("node_events_final", WF.NODE_EVENTS_FINAL)

    assign = pd.read_csv(os.path.join(run_dir, f"dyad_cluster_assignments{suffix}.csv"),
                         usecols=["a_idx", "b_idx", "cluster", "first_year", "length"])
    for c in ["a_idx", "b_idx", "first_year", "length"]:
        assign[c] = assign[c].astype("int64")
    nodes = pd.unique(pd.concat([assign["a_idx"], assign["b_idx"]]))

    print("Loading dyad_events ...")
    ev = pd.read_parquet(os.path.join(events_dir, "dyad_events"),
                         columns=["a_idx", "b_idx", "year", "contrib"])
    for c in ["a_idx", "b_idx", "year"]:
        ev[c] = ev[c].astype("int64")
    ev = ev.merge(assign[PAIR], on=PAIR, how="inner")
    print("Loading node_events_final (corrected W) ...")
    ne = pd.read_parquet(ne_dir, columns=["node_idx", "year", "contrib"])
    ne["node_idx"] = ne["node_idx"].astype("int64")
    ne["year"] = ne["year"].astype("int64")
    ne = ne[ne["node_idx"].isin(nodes)]
    nc = WF.node_cumulative(ne)
    del ne
    print("Computing components ...")
    comp = WF.add_terms(WF.components_at_ages(ev, nc, assign, AGES))
    del ev, nc
    order = comp[comp["age"] == 0].groupby("cluster")["logr"].mean().sort_values().index.tolist()
    name_map = dict(zip(order, GROUPS))
    comp["group"] = comp["cluster"].map(name_map)

    log(f"AGE-0 CHECK -- run {suffix}")
    log(f"Run folder: {run_dir}\nW source (corrected): {ne_dir}")
    log("Cluster naming by mean log r at age 0: " +
        ", ".join(f"cluster {k} = {v}" for k, v in name_map.items()))

    # ---------------- 1. distribution of K ----------------
    log("\n" + "=" * 100)
    log("1. DISTRIBUTION OF JOINT OUTPUT K (number of joint publications up to that age)")
    log("=" * 100)
    rows = {a: k_distribution(comp[comp["age"] == a]) for a in AGES}
    log(pd.DataFrame(rows).T.round(1).to_string())
    log("\nBy cluster:")
    rows = {(a, g): k_distribution(comp[(comp["age"] == a) & (comp["group"] == g)])
            for a in AGES for g in GROUPS}
    t = pd.DataFrame(rows).T
    t.index.names = ["age", "cluster"]
    log(t.round(1).to_string())

    # ---------------- 2. spread of each term ----------------
    log("\n" + "=" * 100)
    log("2. SPREAD OF EACH TERM, AND ITS SCALE-FREE ASSOCIATION WITH log r")
    log("   (variance share must match section A of the within-field report -- built-in check)")
    log("=" * 100)
    for a in AGES:
        sub = comp[comp["age"] == a]
        log(f"\n-- age {a} (n={len(sub):,}) --")
        log(spread_table(sub).round(3).to_string())

    # ---------------- 3. restricted to K >= k at onset ----------------
    log("\n" + "=" * 100)
    log("3. AGE 0, RESTRICTED TO DYADS WITH MORE THAN ONE JOINT WORK IN THEIR FIRST YEAR")
    log("=" * 100)
    s0 = comp[comp["age"] == 0]
    for kmin in [1, 2, 3]:
        sub = s0[s0["K"] >= kmin]
        shares = WF.variance_shares(sub)
        sizes = sub["group"].value_counts()
        pr = WF.pseudo_r2s(sub)
        log(f"\nK >= {kmin}: n={len(sub):,} (" +
            ", ".join(f"{g}={int(sizes.get(g, 0)):,}" for g in GROUPS) + ")")
        log("  variance shares %: " + ", ".join(f"{SHORT[t]} {v * 100:.1f}" for t, v in shares.items()))
        log(f"  SD of log K = {sub['logK'].std(ddof=1):.3f}; SD of log r = {sub['logr'].std(ddof=1):.3f}")
        log("  pseudo-R^2: " + ", ".join(f"{k}: {v:.3f}" for k, v in pr.items()))

    # ---------------- 4. median joint output by cluster ----------------
    log("\n" + "=" * 100)
    log("4. JOINT OUTPUT BY CLUSTER AND AGE (median K [p25, p75]; mean log K)")
    log("=" * 100)
    rows = {}
    for g in GROUPS:
        r = {}
        for a in AGES:
            K = comp.loc[(comp["age"] == a) & (comp["group"] == g), "K"]
            if len(K):
                r[f"age {a}"] = (f"{np.median(K):.0f} [{np.percentile(K, 25):.0f}, {np.percentile(K, 75):.0f}]"
                                 f"; {np.log(K).mean():.2f}")
        rows[g] = r
    log(pd.DataFrame(rows).T.to_string())

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()