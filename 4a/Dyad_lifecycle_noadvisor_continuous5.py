#!/usr/bin/env python3
r"""
Dyad_lifecycle_noadvisor_continuous5.py
=======================================
Lifecycle clustering, without advisor-advisee dyads, of the dyads that have
FIVE active years that are (almost) consecutive, at any point of their
history: five years with joint work within a window of six calendar years,
i.e. at most ONE year without joint work among them.

Rule (WHERE = "anywhere", default): with the dyad's distinct active years
sorted, y_(k+4) - y_k <= 4 + MAX_GAPS = 5 for some k. Examples:
    2001 2002 2003 2004 2005             -> kept (no gap)
    2001 2002 2003 _ 2005 2006 2007      -> kept (one gap)
    1990 1995 2001 2002 2003 _ 2005 2006 -> kept (the window 2001-2006)
    2001 _ _ 2004 2005 2006 2007         -> dropped (a two-year gap)
    2001 _ 2003 _ 2005 2006 _ 2008       -> dropped (two gaps in every window)
WHERE = "start" requires the window to begin at the dyad's first joint year.
This differs from tau = 5, which counts five active years anywhere with any
gaps between them (e.g. 2000, 2005, 2010, 2015, 2020 qualifies for tau = 5).
Every kept dyad has >= 5 active years, so it is part of the tau = 5 sample,
and its original tau = 5 cluster is used for comparison.

Everything else (trajectories, advisor exclusion, DTW k-means, elbow, naming
of the clusters by level, report and figures) is exactly as in
Dyad_lifecycle_noadvisor_sweep.py, whose functions are used here. Put both
files in Analysis_results and press Run. If the sweep already built the
tau = 2 trajectories, they are reused (no Neo4j needed).

OUTPUT: noadvisor_continuous5_age15_Wcorr\  (report, figures, assignments)
"""

import os

import numpy as np
import pandas as pd

import Dyad_lifecycle_noadvisor_sweep as S

MIN_ACTIVE = 5         # number of active years required
MAX_GAPS = 1           # years without joint work allowed inside the window
WHERE = "anywhere"     # "anywhere" in the dyad's history, or "start" (from age 0)

OUT_DIR = os.path.join(
    S.SCRIPT_DIR, f"{'noadvisor' if S.EXCLUDE_ADVISORS else 'alldyads'}"
                  f"_continuous{MIN_ACTIVE}_gap{MAX_GAPS}_{WHERE}_age{S.MAX_DYAD_AGE}_Wcorr")


def shortest_span(dyad_events_dir, keys_df, k, from_start, log):
    """Calendar span minus one of the tightest run of k active years
    (y_(i+k-1) - y_i, minimized over i; only i = 0 when from_start), per dyad;
    a large number when the dyad has fewer than k active years."""
    log(f"finding the tightest window of {k} active years of every dyad "
        f"({'from the first year' if from_start else 'anywhere'}) ...")
    if dyad_events_dir.endswith(".csv"):
        ev = pd.read_csv(dyad_events_dir, usecols=["a_idx", "b_idx", "year"])
    else:
        ev = pd.read_parquet(dyad_events_dir, columns=["a_idx", "b_idx", "year"])
    a = ev.a_idx.to_numpy(np.int64)
    b = ev.b_idx.to_numpy(np.int64)
    ev = (pd.DataFrame({"a": np.minimum(a, b), "b": np.maximum(a, b),
                        "year": ev.year.to_numpy(np.int64)})
            .drop_duplicates().sort_values(["a", "b", "year"], kind="stable"))
    g = ev.groupby(["a", "b"], sort=False)
    ev["span"] = g.year.shift(-(k - 1)) - ev.year          # y_(i+k-1) - y_i
    if from_start:
        ev = ev[g.cumcount() == 0]
    best = ev.dropna(subset=["span"]).groupby(["a", "b"]).span.min().reset_index()
    out = np.full(len(keys_df), 10**6, dtype=np.int64)
    pos = S.align(keys_df, best.a, best.b)
    ok = pos >= 0
    out[pos[ok]] = best.span.to_numpy()[ok].astype(np.int64)
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log = S.Log()
    log.header(f"Near-continuous dyads: {MIN_ACTIVE} active years with at most "
               f"{MAX_GAPS} gap year(s), window {WHERE}")
    inp = S.locate(log)
    if S.EXCLUDE_ADVISORS and not inp["candidates"]:
        raise SystemExit("candidates_tpfg.csv of a kulc+ir run not found; set TPFG_CANDIDATES "
                         "in Dyad_lifecycle_noadvisor_sweep.py.")
    if not inp["dyad_events"]:
        raise SystemExit("dyad_events not found; set DYAD_EVENTS_DIR in "
                         "Dyad_lifecycle_noadvisor_sweep.py.")

    base_path = S.ensure_base_series(inp, log)
    series, _ = S.load_pkl(base_path)
    keys_df = pd.DataFrame([S.norm_key(k) for k in series], columns=["a", "b"])
    values = list(series.values())
    del series
    ay = S.active_years(inp["dyad_events"], keys_df, log)
    S.verify(keys_df, ay, values, {t: p for t, p in inp["series"].items() if t == 5}, log)

    span = shortest_span(inp["dyad_events"], keys_df, MIN_ACTIVE, WHERE == "start", log)
    select = span <= MIN_ACTIVE - 1 + MAX_GAPS
    tau5 = ay >= MIN_ACTIVE
    log("", f"tau = {MIN_ACTIVE} dyads: {int(tau5.sum()):,}",
        f"  of which have {MIN_ACTIVE} active years within {MIN_ACTIVE + MAX_GAPS} calendar years "
        f"({WHERE}) (selected): {int(select.sum()):,} "
        f"({100 * select.sum() / tau5.sum():.1f}%)",
        f"  calendar years needed for the tightest {MIN_ACTIVE} active years (tau = 5 dyads), %:")
    dist = pd.Series(np.minimum(span[tau5] + 1, 16)).value_counts().sort_index()
    dist.index = [str(i) if i < 16 else "16+" for i in dist.index]
    log((100 * dist / dist.sum()).round(1).rename("%").to_frame().T.to_string())

    excl_arr = np.zeros(len(keys_df), dtype=bool)
    if S.EXCLUDE_ADVISORS:
        c = pd.read_csv(inp["candidates"], usecols=["advisee", "advisor", S.EXCLUDE_COLUMN])
        f = c[S.EXCLUDE_COLUMN].astype(str).str.lower().isin(["true", "1"]).to_numpy()
        p_ = S.align(keys_df, c.advisee.to_numpy()[f], c.advisor.to_numpy()[f])
        excl_arr[p_[p_ >= 0]] = True
    log.save(os.path.join(OUT_DIR, "selection_log.txt"))

    summary = []
    S.run_tau(MIN_ACTIVE, keys_df, values, ay, excl_arr, inp, summary,
              select=select, out_dir=OUT_DIR,
              title=f"{MIN_ACTIVE} active years with at most {MAX_GAPS} gap year(s), window {WHERE}")
    print(f"\nDone. Results in {OUT_DIR}")


if __name__ == "__main__":
    main()