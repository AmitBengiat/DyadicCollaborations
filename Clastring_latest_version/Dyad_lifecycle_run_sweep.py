#!/usr/bin/env python3
"""
Runs the full pipeline for a sweep of MIN_ACTIVE_YEARS thresholds, with
MAX_DYAD_AGE uncapped: build_series -> cluster -> [optionally:
add_first_year -> characterize_temporal -> summary_table], by invoking
each script as a subprocess with the matching --run-suffix. Replaces
manually editing constants and re-running each script by hand for every
threshold.

Edit MIN_ACTIVE_YEARS_SWEEP and RUN_CHARACTERIZATION below to configure.

WARNING: with RUN_CHARACTERIZATION = True, every threshold re-fetches
each researcher's full publication record from Neo4j (the expensive step
also used for retirement detection) -- this multiplies total runtime by
roughly the number of thresholds swept. Consider running with
RUN_CHARACTERIZATION = False first to get all three clusterings quickly,
inspect which threshold(s) you actually want the bibliometric comparison
for, then re-run this script (or the characterize scripts directly) with
just those.

Run:
    python dyad_lifecycle_run_sweep.py
"""

import subprocess
import sys
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_SERIES          = os.path.join(SCRIPT_DIR, "dyad_lifecycle_build_series.py")
CLUSTER               = os.path.join(SCRIPT_DIR, "dyad_lifecycle_cluster.py")
ADD_FIRST_YEAR        = os.path.join(SCRIPT_DIR, "dyad_lifecycle_add_first_year.py")
CHARACTERIZE_TEMPORAL = os.path.join(SCRIPT_DIR, "dyad_lifecycle_characterize_temporal.py")
SUMMARY_TABLE         = os.path.join(SCRIPT_DIR, "dyad_lifecycle_summary_table.py")

MIN_ACTIVE_YEARS_SWEEP = [5, 8, 10]
MAX_DYAD_AGE = 15   # cap trajectories at 15 years of dyad age (0 would mean uncapped)

RUN_CHARACTERIZATION = True   # set False to only build+cluster, skip bibliometrics


def run(cmd):
    print(f"\n{'=' * 70}\n$ {' '.join(cmd)}\n{'=' * 70}")
    t0 = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - t0
    print(f"[exit code {result.returncode}, {elapsed:.1f}s]")
    if result.returncode != 0:
        print("FAILED -- stopping the sweep at this step.")
        sys.exit(result.returncode)


def run_suffix_for(min_active_years, max_dyad_age):
    age_part = "ageUncapped" if not max_dyad_age or max_dyad_age <= 0 else f"age{max_dyad_age}"
    return f"_min{min_active_years}_{age_part}"


def main():
    for min_active_years in MIN_ACTIVE_YEARS_SWEEP:
        run_suffix = run_suffix_for(min_active_years, MAX_DYAD_AGE)
        print(f"\n\n########## MIN_ACTIVE_YEARS={min_active_years}  "
              f"(RUN_SUFFIX={run_suffix}) ##########")

        run([sys.executable, BUILD_SERIES,
             "--min-active-years", str(min_active_years),
             "--max-dyad-age", str(MAX_DYAD_AGE)])

        run([sys.executable, CLUSTER,
             "--run-suffix", run_suffix])

        if RUN_CHARACTERIZATION:
            run([sys.executable, ADD_FIRST_YEAR,
                 "--run-suffix", run_suffix])
            run([sys.executable, CHARACTERIZE_TEMPORAL,
                 "--run-suffix", run_suffix])
            run([sys.executable, SUMMARY_TABLE,
                 "--run-suffix", run_suffix])

    print("\n\nSweep complete. Outputs are in files/folders suffixed with:")
    for min_active_years in MIN_ACTIVE_YEARS_SWEEP:
        print(f"  {run_suffix_for(min_active_years, MAX_DYAD_AGE)}")


if __name__ == "__main__":
    main()