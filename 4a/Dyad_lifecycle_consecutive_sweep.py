#!/usr/bin/env python3
r"""
Dyad_lifecycle_consecutive_sweep.py
===================================
Robustness check: lifecycle clustering of the dyads whose active years are
(nearly) consecutive, for every threshold tau = 3, 4, ..., 15, WITH the
advisor-advisee dyads kept (no TPFG filtering).

Selection rule for threshold tau
  A dyad is selected if it has at least tau active years (distinct years with
  a joint publication) of which some tau fall within a window of tau + 1
  consecutive calendar years, i.e., a run of tau active years with at most a
  single one-year gap inside it. Active years are counted over the dyad's
  entire history, as in the "five active years within six consecutive years"
  check of Appendix E.8. For tau = 5 this must reproduce the 130,522 dyads
  reported there; the script stops if it does not.

Everything else is taken unchanged from Dyad_lifecycle_noadvisor_sweep.py,
which this script imports (it must be in the same folder, Analysis_results):
the same tau = 2 trajectories (built once, verified against the existing
tau = 5, 8, 10 series), the same DTW time-series k-means, elbow scan on
5,000 trajectories, random state, cluster naming, report and plots, and the
comparison with the original clustering where it exists (tau = 5, 8, 10).
The only differences are EXCLUDE_ADVISORS = False and the selection mask.

Note: inside each tau folder the report keeps the original script's file
names (noadvisor_report.txt, noadvisor_vs_original.png), although no dyads
are removed here; the header of each report says so.

OUTPUT
  consecutive_sweep_age15_Wcorr\
      sweep_summary.txt / .csv     <- paste the .txt into the chat
      min03\ ... min15\            one folder per tau

Resumable, like the original sweep. Place in Analysis_results and press Run.
"""

import os
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

TAUS = list(range(15, 2, -1))      # 15, 14, ..., 3 (fast ones first)
MAX_MISSING_YEARS = 1              # gap allowed inside the run, in years (total)
RESULTS_DIR = os.path.join(SCRIPT_DIR, "consecutive_sweep_age15_Wcorr")

# Sanity check: tau = 5, consecutive, advisor pairs kept (Appendix E.8).
EXPECTED_TAU5 = 130_522
STOP_ON_MISMATCH = True


# ----------------------------------------------------------------------
def align(keys_df, a, b):
    """positions in keys_df (columns a, b, normalized) of the pairs (a, b); -1 if absent
    (same as Dyad_lifecycle_noadvisor_sweep.align)"""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    q = pd.DataFrame({"a": np.minimum(a, b), "b": np.maximum(a, b), "q": np.arange(len(a))})
    m = q.merge(keys_df.reset_index().rename(columns={"index": "pos"}), on=["a", "b"], how="left")
    out = np.full(len(a), -1, dtype=np.int64)
    ok = m.pos.notna().to_numpy()
    out[m.q.to_numpy()[ok]] = m.pos.to_numpy()[ok].astype(np.int64)
    return out


def runs_from_events(a, b, year, taus, max_missing=MAX_MISSING_YEARS):
    """For deduplicated (a, b, year) rows: unique pairs, their number of active
    years, and, for every tau, whether tau active years fall within
    tau + max_missing consecutive years."""
    a = np.minimum(np.asarray(a, np.int64), np.asarray(b, np.int64)), \
        np.maximum(np.asarray(a, np.int64), np.asarray(b, np.int64))
    ev = pd.DataFrame({"a": a[0], "b": a[1], "year": np.asarray(year, np.int64)})
    ev = ev.drop_duplicates().sort_values(["a", "b", "year"], kind="mergesort")
    A, B, Y = ev.a.to_numpy(), ev.b.to_numpy(), ev.year.to_numpy()
    new = np.r_[True, (A[1:] != A[:-1]) | (B[1:] != B[:-1])]
    gid = np.cumsum(new) - 1
    ng = int(gid[-1]) + 1
    first = np.flatnonzero(new)
    n_years = np.bincount(gid, minlength=ng)
    runs = {}
    for tau in taus:
        k = tau - 1
        if k == 0:
            runs[tau] = n_years >= 1
            continue
        if len(Y) <= k:
            runs[tau] = np.zeros(ng, dtype=bool)
            continue
        same = gid[k:] == gid[:-k]
        # span of tau consecutive active years (calendar years) <= tau + max_missing
        ok = same & (Y[k:] - Y[:-k] + 1 <= tau + max_missing)
        runs[tau] = np.bincount(gid[:-k][ok], minlength=ng) > 0
    return A[first], B[first], n_years, runs


def active_years_and_runs(dyad_events_dir, keys_df, taus, log):
    log(f"counting active years and consecutive runs per dyad from {dyad_events_dir} ...")
    if dyad_events_dir.endswith(".csv"):
        ev = pd.read_csv(dyad_events_dir, usecols=["a_idx", "b_idx", "year"])
    else:
        ev = pd.read_parquet(dyad_events_dir, columns=["a_idx", "b_idx", "year"])
    ua, ub, n_years, runs_g = runs_from_events(ev.a_idx.to_numpy(), ev.b_idx.to_numpy(),
                                               ev.year.to_numpy(), taus)
    del ev
    pos = align(keys_df, ua, ub)
    ok = pos >= 0
    ay = np.zeros(len(keys_df), dtype=np.int64)
    ay[pos[ok]] = n_years[ok]
    runs = {}
    for tau in taus:
        r = np.zeros(len(keys_df), dtype=bool)
        r[pos[ok]] = runs_g[tau][ok]
        runs[tau] = r
    return ay, runs


# ----------------------------------------------------------------------
def main():
    sys.path.insert(0, SCRIPT_DIR)
    import Dyad_lifecycle_noadvisor_sweep as base

    # the only changes to the original pipeline
    base.EXCLUDE_ADVISORS = False
    base.TAUS = TAUS
    base.RESULTS_DIR = RESULTS_DIR

    os.makedirs(RESULTS_DIR, exist_ok=True)
    log = base.Log()
    log.header(f"Consecutive active years (at most {MAX_MISSING_YEARS} missing year), "
               f"advisor-advisee dyads KEPT, tau = " + ", ".join(map(str, sorted(TAUS))))
    inp = base.locate(log)
    if not inp["dyad_events"]:
        raise SystemExit("dyad_events\\dyad_events not found; set DYAD_EVENTS_DIR in "
                         "Dyad_lifecycle_noadvisor_sweep.py.")

    base_path = base.ensure_base_series(inp, log)
    log(f"loading the tau = {base.BASE_TAU} trajectories: {base_path}")
    base_series, _ = base.load_pkl(base_path)
    keys_df = pd.DataFrame([base.norm_key(k) for k in base_series], columns=["a", "b"])
    values = list(base_series.values())
    del base_series
    log(f"  {len(keys_df):,} dyads")

    ay, runs = active_years_and_runs(inp["dyad_events"], keys_df, TAUS, log)
    base.verify(keys_df, ay, values, inp["series"], log)   # same check as the original sweep

    log("", f"selection: >= tau active years, tau of them within tau + {MAX_MISSING_YEARS} "
            "consecutive years")
    counts = {}
    for tau in sorted(TAUS):
        n_ge = int((ay >= tau).sum())
        n_con = int(((ay >= tau) & runs[tau]).sum())
        counts[tau] = (n_ge, n_con)
        log(f"  tau = {tau:>2}: >= tau active years {n_ge:,}; consecutive {n_con:,} "
            f"({100 * n_con / n_ge if n_ge else 0:.1f}%)")
    if 5 in counts:
        got = counts[5][1]
        status = "OK" if got == EXPECTED_TAU5 else "MISMATCH"
        log(f"  sanity check, tau = 5: {got:,} vs. {EXPECTED_TAU5:,} in Appendix E.8 -> {status}")
        if status != "OK" and STOP_ON_MISMATCH:
            log.save(os.path.join(RESULTS_DIR, "sweep_log.txt"))
            raise SystemExit("The selection does not reproduce Appendix E.8. Send sweep_log.txt "
                             "before going on (or set STOP_ON_MISMATCH = False).")

    excl_arr = np.zeros(len(keys_df), dtype=bool)          # advisor-advisee dyads kept
    log.save(os.path.join(RESULTS_DIR, "sweep_log.txt"))

    summary = []
    for tau in TAUS:
        select = (ay >= tau) & runs[tau]
        base.run_tau(tau, keys_df, values, ay, excl_arr, inp, summary, select=select,
                     title=f"tau = {tau}: >= {tau} active years, {tau} of them within "
                           f"{tau + MAX_MISSING_YEARS} consecutive years, "
                           "advisor-advisee dyads kept")
        s = pd.DataFrame(summary).sort_values("tau")
        s.insert(1, "with_tau_active_years", s.tau.map(lambda t: counts[int(t)][0]))
        s.insert(3, "consecutive_%", (100 * s.dyads / s.with_tau_active_years).round(1))
        s = s.drop(columns=[c for c in ("removed", "kept") if c in s.columns])
        s.to_csv(os.path.join(RESULTS_DIR, "sweep_summary.csv"), index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 60):
            txt = s.to_string(index=False)
        with open(os.path.join(RESULTS_DIR, "sweep_summary.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(log.lines) + "\n\nSUMMARY ACROSS THRESHOLDS\n" + txt + "\n")
    print(f"\nDone. Results in {RESULTS_DIR}")


if __name__ == "__main__":
    main()