#!/usr/bin/env python3
"""
Runs the full dyad-lifecycle pipeline with the CORRECTED W (Stage W3 output,
node_events_final) for MIN_ACTIVE_YEARS in {5, 8, 10}, age cap 15.

Outputs go to new run folders with the suffix _Wcorr, e.g.
run_min5_age15_Wcorr/, so the original results are never overwritten.

Steps per threshold (each is skipped if its output already exists, so the
sweep can simply be re-run after an interruption):
  1. build_series        (with --node-events-dir = node_events_final)
  2. cluster             (DTW k-means + elbow)
  3. add_first_year
  4. characterize_temporal   (Neo4j; slow)
  5. summary_table
  6. control_r0
  7. per-age statistics  (tamptry.py)
  8. Direction B decomposition (with the corrected W)

Place this script in the clustering folder (next to the pipeline scripts)
and check NODE_EVENTS_FINAL below. Just press Run in PyCharm.
"""

import os
import sys
import time
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# >>> folder produced by Stage W3 -- adjust if you used a different folder <<<
NODE_EVENTS_FINAL = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\W_correction\node_events_final"

MIN_ACTIVE_YEARS_SWEEP = [5, 8, 10]
MAX_DYAD_AGE = 15

S = lambda name: os.path.join(SCRIPT_DIR, name)
BUILD_SERIES   = S("Dyad_lifecycle_build_series.py")
CLUSTER        = S("Dyad_lifecycle_cluster.py")
ADD_FIRST_YEAR = S("Dyad_lifecycle_add_first_year.py")
CHARACTERIZE   = S("Dyad_lifecycle_characterize_temporal.py")
SUMMARY_TABLE  = S("Dyad_lifecycle_summary_table.py")
CONTROL_R0     = S("Dyad_lifecycle_control_r0.py")
PER_AGE_STATS  = S("tamptry.py")
DIRB           = S("Dyad_lifecycle_dirB_decomposition.py")


def run(cmd):
    print(f"\n{'=' * 70}\n$ {' '.join(cmd)}\n{'=' * 70}", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd)
    print(f"[exit code {result.returncode}, {(time.time() - t0) / 60:.1f} min]", flush=True)
    if result.returncode != 0:
        print("FAILED -- stopping the sweep. Fix the error and re-run; finished steps are skipped.")
        sys.exit(result.returncode)


def step(label, marker, cmd):
    if marker and os.path.exists(marker):
        print(f"[skip] {label}: output already exists ({os.path.basename(marker)})")
        return
    run(cmd)


def locate_node_events_final():
    """Use NODE_EVENTS_FINAL if it exists; otherwise search the project folder
    (the parent of this script's folder) for a directory named node_events_final."""
    if os.path.isdir(NODE_EVENTS_FINAL):
        return NODE_EVENTS_FINAL
    root = os.path.dirname(SCRIPT_DIR)
    print(f"{NODE_EVENTS_FINAL} not found -- searching {root} ...")
    hits = []
    for dirpath, dirnames, _ in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in (".venv", "venv", ".git", "dyad_events",
                                                        "node_events_corrected", "node_summary_corrected")
                       and not d.startswith("run_")]
        if os.path.basename(dirpath) == "node_events_final":
            hits.append(dirpath)
            dirnames[:] = []
    if len(hits) == 1:
        print(f"Found: {hits[0]}")
        return hits[0]
    if not hits:
        raise FileNotFoundError("No folder named node_events_final was found -- run Stage W3 first, "
                                "or set NODE_EVENTS_FINAL at the top of this script.")
    raise FileNotFoundError("Several node_events_final folders were found -- set NODE_EVENTS_FINAL "
                            "at the top of this script to the right one:\n  " + "\n  ".join(hits))


def check_neo4j():
    """Fail fast if Neo4j is not reachable, before any long step starts."""
    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "")
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(uri, auth=(user, password))
        driver.verify_connectivity()
        driver.close()
        print(f"Neo4j is reachable at {uri}.")
    except Exception as e:
        raise SystemExit(f"\nNeo4j is NOT reachable at {uri} ({type(e).__name__}).\n"
                         f"Start the database (Neo4j Desktop -> Start), wait until it shows as running,\n"
                         f"check that http://localhost:7474 opens in a browser, and re-run this script.")


def main():
    check_neo4j()
    node_events_final = locate_node_events_final()
    for f in [BUILD_SERIES, CLUSTER, ADD_FIRST_YEAR, CHARACTERIZE, SUMMARY_TABLE,
              CONTROL_R0, PER_AGE_STATS, DIRB]:
        if not os.path.exists(f):
            raise FileNotFoundError(f"{f} not found next to this script.")

    py = sys.executable
    for tau in MIN_ACTIVE_YEARS_SWEEP:
        suffix = f"_min{tau}_age{MAX_DYAD_AGE}_Wcorr"
        rd = os.path.join(SCRIPT_DIR, f"run{suffix}")
        tc = os.path.join(rd, "temporal_characterize")
        print(f"\n\n########## tau = {tau}   (RUN_SUFFIX = {suffix}) ##########", flush=True)

        step("build_series", os.path.join(rd, f"dyad_r_series{suffix}.pkl"),
             [py, BUILD_SERIES, "--min-active-years", str(tau), "--max-dyad-age", str(MAX_DYAD_AGE),
              "--node-events-dir", node_events_final, "--run-suffix", suffix])
        step("cluster", os.path.join(rd, f"dyad_cluster_assignments{suffix}.csv"),
             [py, CLUSTER, "--run-suffix", suffix])
        feats = os.path.join(tc, f"dyad_cluster_features_temporal{suffix}.csv")
        if not os.path.exists(feats):
            run([py, ADD_FIRST_YEAR, "--run-suffix", suffix])
        step("characterize_temporal", feats, [py, CHARACTERIZE, "--run-suffix", suffix])
        step("summary_table", os.path.join(tc, f"summary_table_pooled_gap{suffix}.csv"),
             [py, SUMMARY_TABLE, "--run-suffix", suffix])
        step("control_r0", os.path.join(rd, "control_r0", f"control_r0_report{suffix}.txt"),
             [py, CONTROL_R0, "--run-suffix", suffix])
        step("per-age statistics", os.path.join(rd, f"per_age_stats{suffix}.csv"),
             [py, PER_AGE_STATS, suffix])
        step("Direction B decomposition",
             os.path.join(SCRIPT_DIR, "dirB_decomposition", f"dirB_report{suffix}.txt"),
             [py, DIRB, "--run-suffix", suffix, "--node-events-dir", node_events_final])

    print("\n\nSweep complete. New run folders:")
    for tau in MIN_ACTIVE_YEARS_SWEEP:
        print(f"  run_min{tau}_age{MAX_DYAD_AGE}_Wcorr")


if __name__ == "__main__":
    main()