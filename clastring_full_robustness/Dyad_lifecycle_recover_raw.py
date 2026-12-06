#!/usr/bin/env python3
"""
Recovers the RAW (pre-exponential-smoothing) r_ij(t) series from an
already-built smoothed series pickle, by algebraically inverting the
smoothing recursion:

    smoothed[0]   = raw[0]
    smoothed[t]   = alpha*raw[t] + (1-alpha)*smoothed[t-1]
    =>  raw[t]    = (smoothed[t] - (1-alpha)*smoothed[t-1]) / alpha

This is EXACT (not an approximation), so there's no need to re-run the
whole build_series pipeline (in particular, no need to re-query Neo4j
for retirement info again) just to get an unsmoothed comparison series
for the smoothing-sensitivity robustness check.

Run:
    python dyad_lifecycle_recover_raw.py
"""

import os
import pickle

import numpy as np

# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Must match the smoothed run you want to invert.
IN_RUN_SUFFIX  = "_min5_age15"
OUT_RUN_SUFFIX = "_min5_age15_raw"

ALPHA = 0.3   # MUST match the ALPHA used in dyad_lifecycle_build_series.py

IN_PATH  = os.path.join(SCRIPT_DIR, f"dyad_r_series{IN_RUN_SUFFIX}.pkl")
OUT_PATH = os.path.join(SCRIPT_DIR, f"dyad_r_series{OUT_RUN_SUFFIX}.pkl")


def invert_exponential_smooth(smoothed, alpha=ALPHA):
    raw = np.empty_like(smoothed, dtype=np.float64)
    raw[0] = smoothed[0]
    for t in range(1, len(smoothed)):
        raw[t] = (smoothed[t] - (1 - alpha) * smoothed[t - 1]) / alpha
    return raw


def main():
    print(f"Loading smoothed series from {IN_PATH} ...")
    with open(IN_PATH, "rb") as fh:
        payload = pickle.load(fh)

    series_dict = payload["series"]
    meta_dict = payload["meta"]

    print(f"Inverting exponential smoothing (alpha={ALPHA}) for "
          f"{len(series_dict):,} series ...")
    raw_series_dict = {}
    max_abs_recon_error = 0.0
    for key, smoothed in series_dict.items():
        raw = invert_exponential_smooth(np.asarray(smoothed))
        raw_series_dict[key] = raw

        # sanity check: re-smoothing the recovered raw series should
        # reproduce the original smoothed series almost exactly
        resmoothed = np.empty_like(raw)
        resmoothed[0] = raw[0]
        for t in range(1, len(raw)):
            resmoothed[t] = ALPHA * raw[t] + (1 - ALPHA) * resmoothed[t - 1]
        err = np.max(np.abs(resmoothed - smoothed))
        max_abs_recon_error = max(max_abs_recon_error, err)

    print(f"Max reconstruction round-trip error: {max_abs_recon_error:.2e} "
          f"(should be ~machine precision, e.g. < 1e-9)")

    with open(OUT_PATH, "wb") as fh:
        pickle.dump({"series": raw_series_dict, "meta": meta_dict}, fh)
    print(f"Saved raw (unsmoothed) series to {OUT_PATH}")
    print("Note: raw r_ij(t) can occasionally be slightly negative or exceed "
          "the [0,1] bound due to floating-point inversion noise on the "
          "very first couple of points if the original series was highly "
          "volatile -- inspect a few series if that matters for your analysis.")


if __name__ == "__main__":
    main()