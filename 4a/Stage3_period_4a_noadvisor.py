#!/usr/bin/env python3
"""
Paper 4a -- Stage 3, analysis P: collaboration intensity and the lifecycle
patterns by the PERIOD in which a dyad began (RQ1, and the abstract's claim
that the high-intensity pattern has become rarer over the decades).

With EXCLUDE_ADVISORS = True, the dyads identified as advisor-advisee pairs
(TPFG rule P@(2, theta), Kulczynski + IR likelihood, column adv_theta of
candidates_tpfg.csv) are removed before every analysis below. With
EXCLUDE_ADVISORS = False the script is identical to the original Stage 3
analysis.

Figures are saved WITHOUT an in-figure title (the paper's caption describes
them).

  P1  Intensity at formation, r(0), for EVERY dyad formed 1950-2024
      (the first year is always observed): median and quartiles by year and
      period of formation.
  P2  Early-intensity group for every dyad with >= 3 active years in its
      first five years, formed 1950-2020 (ages 0-4 observed by 2024):
      smoothed intensity over ages 0-4, nearest cluster profile.
      NOTE: the profiles are read from run_min5_age15_Wcorr (the clustering
      WITH the advisor-advisee pairs). For the paper (RQ2), P2 must use the
      profiles of the clustering WITHOUT them -- to be updated in the RQ2 step.

Inputs (no Neo4j; found automatically in the project):
  <pipeline>/dyad_events/dyad_events      joint works of every dyad
  node_events_final                       corrected W
  run_min5_age15_Wcorr/per_age_stats_min5_age15_Wcorr.csv   cluster profiles
  candidates_tpfg.csv of the kulc+ir TPFG run (only if EXCLUDE_ADVISORS)
Just press Run in PyCharm. Runtime: about 10-20 minutes (all 5.9M dyads).

Output (in a new folder next to this script):
  stage3_period_4a_noadvisor/   (or stage3_period_4a/ if EXCLUDE_ADVISORS = False)
  stage3_period_report.txt, P1_r0_by_year.png, P2_groups_by_period.png, *.csv
"""

import os
import time
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

EXCLUDE_ADVISORS    = True        # False = the original analysis
TPFG_CANDIDATES     = r""         # candidates_tpfg.csv of the kulc+ir run; empty = search
EXPECTED_LIKELIHOOD = "kulc+ir"
OUT_DIR = os.path.join(SCRIPT_DIR, "stage3_period_4a_noadvisor" if EXCLUDE_ADVISORS
                       else "stage3_period_4a")

RUN_DIR           = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\4a\rq2_noadvisor_min5"
V3_DIR            = r""   # rq1_outcomes_v3_Wcorr (its parent folder holds dyad_events/)
NODE_EVENTS_FINAL = r""   # node_events_final
RUN_SUFFIX = "_min5_age15_Wcorr_noadvisor"

ALPHA            = 0.3     # exponential smoothing, as in the paper
EXPOSURE_YEARS   = 5       # ages 0..4
MIN_EARLY_ACTIVE = 3       # active years required within the first five years
FIRST_YEAR       = 1950
LAST_T0_R0       = 2024    # P1: 2025 is a partial year (data collected in May 2025)
LAST_T0_GROUPS   = 2020    # P2: ages 0-4 observed by 2024
CAREER_LAST_T0   = 2011    # career analysis (check)
PAPER_CAREER     = {"n": 159_664, "LS": 73.6, "MR": 22.3, "HD": 4.0}
PERIOD_BINS      = list(range(1950, 2030, 5))      # 5-year periods
GROUPS           = ["LS", "MR", "HD"]
COLORS           = dict(zip(GROUPS, plt.cm.tab10([0, 1, 2])))
PAIR             = ["a_idx", "b_idx"]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events",
             "node_events", "node_events_corrected", "node_summary_corrected"}

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
REP = []


def log(line=""):
    print(line, flush=True)
    REP.append(str(line))


def log_table(df, name, digits=3):
    df.to_csv(os.path.join(OUT_DIR, f"{name}.csv"))
    log(f"[{name}]")
    log(df.round(digits).to_string())


def find_dir(name, configured=""):
    if configured:
        if os.path.isdir(configured):
            return configured
        raise FileNotFoundError(f"{configured} (set at the top of this script) does not exist.")
    local = os.path.join(SCRIPT_DIR, name)
    if os.path.isdir(local):
        return local
    print(f"Searching {PROJECT_ROOT} for a folder named {name} ...")
    hits = []
    for dirpath, dirnames, _ in os.walk(PROJECT_ROOT):
        if os.path.basename(dirpath) == name:
            hits.append(dirpath)
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames
                       if d == name or (d not in SKIP_DIRS and not d.startswith("run_")
                                        and not d.startswith("node_events"))]
    if len(hits) == 1:
        print(f"  found: {hits[0]}")
        return hits[0]
    if not hits:
        raise FileNotFoundError(f"No folder named {name} under {PROJECT_ROOT}; set it at the top.")
    raise FileNotFoundError(f"Several folders named {name}; set the right one at the top:\n  "
                            + "\n  ".join(hits))


def find_tpfg():
    """candidates_tpfg.csv of the run whose tpfg_summary.txt says likelihood = kulc+ir"""
    if TPFG_CANDIDATES:
        if os.path.exists(TPFG_CANDIDATES):
            return TPFG_CANDIDATES
        raise FileNotFoundError(f"{TPFG_CANDIDATES} (set at the top of this script) does not exist.")
    print(f"Searching {PROJECT_ROOT} for candidates_tpfg.csv ({EXPECTED_LIKELIHOOD}) ...")
    hits, skipped = [], []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if "candidates_tpfg.csv" in filenames:
            path = os.path.join(dirpath, "candidates_tpfg.csv")
            summ = os.path.join(dirpath, "tpfg_summary.txt")
            ok = False
            if os.path.exists(summ):
                with open(summ, encoding="utf-8", errors="ignore") as fh:
                    ok = f"likelihood = {EXPECTED_LIKELIHOOD}," in fh.read()
            (hits if ok else skipped).append(path)
    for s in skipped:
        print(f"  (skipped, not a likelihood = {EXPECTED_LIKELIHOOD} run: {s})")
    if not hits:
        raise FileNotFoundError(f"candidates_tpfg.csv of a {EXPECTED_LIKELIHOOD} run not found; "
                                "set TPFG_CANDIDATES at the top.")
    hits = sorted(hits, key=os.path.getmtime, reverse=True)
    for h in hits[1:]:
        print(f"  (also found, not used: {h})")
    print(f"  using: {hits[0]}")
    return hits[0]


def drop_advisor_pairs(ev, path):
    """Remove every event row of a dyad identified as advisor-advisee (adv_theta)."""
    c = pd.read_csv(path, usecols=["advisee", "advisor", "adv_theta"])
    f = c["adv_theta"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    a = c["advisee"].to_numpy(np.int64)[f]
    b = c["advisor"].to_numpy(np.int64)[f]
    ea = ev["a_idx"].to_numpy(np.int64)
    eb = ev["b_idx"].to_numpy(np.int64)
    n = int(max(ea.max(), eb.max(), a.max() if len(a) else 0, b.max() if len(b) else 0)) + 1
    adv = np.unique(np.minimum(a, b) * n + np.maximum(a, b))
    is_adv = np.isin(np.minimum(ea, eb) * n + np.maximum(ea, eb), adv)
    n_d = ev[PAIR].drop_duplicates().shape[0]
    n_adv = ev.loc[is_adv, PAIR].drop_duplicates().shape[0]
    log(f"TPFG candidates: {path}")
    log(f"Advisor-advisee pairs (adv_theta, {EXPECTED_LIKELIHOOD}) in the network: {int(f.sum()):,}; "
        f"removed here: {n_adv:,} of {n_d:,} dyads formed {FIRST_YEAR}-{LAST_T0_R0} "
        f"({100 * n_adv / n_d:.1f}%); kept: {n_d - n_adv:,}")
    return ev[~is_adv]


def node_cum(ne):
    nc = (ne.groupby(["node_idx", "year"], as_index=False)["contrib"].sum()
            .sort_values(["node_idx", "year"]))
    nc["cum"] = nc.groupby("node_idx")["contrib"].cumsum()
    return nc[["node_idx", "year", "cum"]]


def attach(left, nc, node_col, out_col):
    """Cumulative W of node_col at left['year'] (last value at or before that year)."""
    l = left[[node_col, "year"]].copy()
    l["row"] = np.arange(len(l))
    l["node_idx"] = l[node_col].astype("int64")
    m = pd.merge_asof(l.sort_values("year"), nc.sort_values("year"), on="year", by="node_idx",
                      direction="backward")
    return m.sort_values("row")["cum"].to_numpy()


def period_label(years):
    b = pd.cut(years, PERIOD_BINS, right=False, labels=[f"{y}-{y + 4}" for y in PERIOD_BINS[:-1]])
    return b.astype(str)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()
    try:
        run_dir = find_dir(f"run{RUN_SUFFIX}", RUN_DIR)
        v3_dir = find_dir("rq1_outcomes_v3_Wcorr", V3_DIR)
        events_dir = os.path.join(os.path.dirname(v3_dir), "dyad_events")
        final_dir = find_dir("node_events_final", NODE_EVENTS_FINAL)
        tpfg_path = find_tpfg() if EXCLUDE_ADVISORS else None
        log("STAGE 3 (paper 4a) -- P: intensity and lifecycle patterns by period of formation"
            + ("  [ADVISOR-ADVISEE DYADS REMOVED]" if EXCLUDE_ADVISORS else ""))
        log(f"Event tables:      {events_dir}")
        log(f"node_events_final: {final_dir}")
        log(f"Cluster profiles:  {run_dir}")
        log(f"Output:            {OUT_DIR}")

        # ---------------- events ----------------
        print("Loading dyad_events ...")
        ev = pd.read_parquet(os.path.join(events_dir, "dyad_events"),
                             columns=["a_idx", "b_idx", "year", "contrib"])
        for c in ["a_idx", "b_idx", "year"]:
            ev[c] = ev[c].astype("int64")
        ev["t0"] = ev.groupby(PAIR)["year"].transform("min")
        n_all = ev[PAIR].drop_duplicates().shape[0]
        ev = ev[(ev["t0"] >= FIRST_YEAR) & (ev["t0"] <= LAST_T0_R0)]
        log(f"\nDyads with a dated joint work: {n_all:,}; formed {FIRST_YEAR}-{LAST_T0_R0}: "
            f"{ev[PAIR].drop_duplicates().shape[0]:,}")
        if EXCLUDE_ADVISORS:
            ev = drop_advisor_pairs(ev, tpfg_path)

        print("Loading corrected output (node_events_final) ...")
        ne = pd.read_parquet(final_dir, columns=["node_idx", "year", "contrib"])
        ne["node_idx"] = ne["node_idx"].astype("int64")
        ne["year"] = ne["year"].astype("int64")
        nodes = pd.unique(pd.concat([ev["a_idx"], ev["b_idx"]]))
        nc = node_cum(ne[ne["node_idx"].isin(nodes)])
        del ne

        # ================= P1: intensity at formation, every dyad =================
        log("\n" + "=" * 90)
        log("P1. INTENSITY AT FORMATION, r(0), BY PERIOD OF FORMATION (all dyads"
            + (", advisor-advisee dyads removed)" if EXCLUDE_ADVISORS else ")"))
        log("=" * 90)
        d0 = (ev[ev["year"] == ev["t0"]].groupby(PAIR, as_index=False)
                .agg(t0=("t0", "first"), w0=("contrib", "sum")))
        d0["year"] = d0["t0"]
        d0["Wa"] = attach(d0, nc, "a_idx", "Wa")
        d0["Wb"] = attach(d0, nc, "b_idx", "Wb")
        den = np.sqrt(d0["Wa"] * d0["Wb"])
        d0["r0"] = np.where(den > 0, d0["w0"] / den.where(den > 0, 1), np.nan)
        bad = d0["r0"].isna() | ~np.isfinite(d0["r0"])
        if bad.any():
            log(f"NOTE: {int(bad.sum()):,} dyads without a valid r(0) are set aside.")
        d0 = d0[~bad]
        log(f"Dyads with r(0): {len(d0):,}; overall median r(0) = {d0['r0'].median():.4f}")
        rho = d0[["t0", "r0"]].corr(method="spearman").iloc[0, 1]
        log(f"Spearman correlation of formation year with r(0): {rho:.3f}")

        def r0_summary(df, key):
            g = df.groupby(key)["r0"]
            out = pd.DataFrame({"n": g.size(), "median": g.median(), "p25": g.quantile(.25),
                                "p75": g.quantile(.75), "share_r0>0.1_%": g.apply(lambda s: (s > 0.1).mean() * 100)})
            return out

        d0["decade"] = (d0["t0"] // 10 * 10).astype(int)
        d0["period"] = period_label(d0["t0"])
        log_table(r0_summary(d0, "decade"), "P1_r0_by_decade", 4)
        r0_summary(d0, "period").to_csv(os.path.join(OUT_DIR, "P1_r0_by_period.csv"))
        by_year = r0_summary(d0, "t0")
        by_year.to_csv(os.path.join(OUT_DIR, "P1_r0_by_year.csv"))

        # ================= P2: early-intensity groups =================
        log("\n" + "=" * 90)
        log(f"P2. EARLY-INTENSITY GROUPS BY PERIOD OF FORMATION ({FIRST_YEAR}-{LAST_T0_GROUPS}; "
            f">= {MIN_EARLY_ACTIVE} active years in the first {EXPOSURE_YEARS})")
        log("=" * 90)
        e = ev[(ev["t0"] <= LAST_T0_GROUPS) & (ev["year"] <= ev["t0"] + EXPOSURE_YEARS - 1)]
        act = e.groupby(PAIR)["year"].nunique().rename("active").reset_index()
        t0s = e.groupby(PAIR)["t0"].first().reset_index()
        n_form = len(t0s)
        elig = act[act["active"] >= MIN_EARLY_ACTIVE].merge(t0s, on=PAIR)
        log(f"Dyads formed {FIRST_YEAR}-{LAST_T0_GROUPS}: {n_form:,}; eligible: {len(elig):,}")
        e = e.merge(elig[PAIR], on=PAIR)
        dy = e.groupby(PAIR + ["year"], as_index=False)["contrib"].sum().sort_values(PAIR + ["year"])
        dy["w"] = dy.groupby(PAIR)["contrib"].cumsum()
        del e

        ages = np.arange(EXPOSURE_YEARS)
        sk = elig[PAIR + ["t0"]].loc[elig.index.repeat(EXPOSURE_YEARS)].reset_index(drop=True)
        sk["age"] = np.tile(ages, len(elig))
        sk["year"] = (sk["t0"] + sk["age"]).astype("int64")
        sk = sk.merge(dy[PAIR + ["year", "w"]], on=PAIR + ["year"], how="left")
        sk = sk.sort_values(PAIR + ["age"]).reset_index(drop=True)
        sk["w"] = sk.groupby(PAIR)["w"].ffill()
        sk["Wa"] = attach(sk, nc, "a_idx", "Wa")
        sk["Wb"] = attach(sk, nc, "b_idx", "Wb")
        den = np.sqrt(sk["Wa"].to_numpy() * sk["Wb"].to_numpy())
        sk["r"] = np.where(den > 0, sk["w"].to_numpy() / np.where(den > 0, den, 1), 0.0)
        wide = sk.pivot_table(index=PAIR, columns="age", values="r").reindex(columns=ages)
        raw = wide.to_numpy()
        sm = raw.copy()
        for a in range(1, EXPOSURE_YEARS):
            sm[:, a] = ALPHA * raw[:, a] + (1 - ALPHA) * sm[:, a - 1]
        grp = wide.index.to_frame(index=False)
        del sk, dy

        prof = pd.read_csv(os.path.join(run_dir, f"per_age_stats{RUN_SUFFIX}.csv"))
        prof = (prof[prof["age"] < EXPOSURE_YEARS].pivot(index="cluster", columns="age", values="mean")
                .reindex(columns=range(EXPOSURE_YEARS)))
        order = prof[0].sort_values().index.tolist()
        P = prof.loc[order].to_numpy()
        dist = ((sm[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
        grp["group"] = np.array(GROUPS)[dist.argmin(axis=1)]
        grp = grp.merge(elig[PAIR + ["t0"]], on=PAIR)
        grp["rs4"] = sm[:, -1]

        # ---- check against the career analysis ----
        c = grp[grp["t0"] <= CAREER_LAST_T0]
        sh = c["group"].value_counts(normalize=True).reindex(GROUPS).fillna(0) * 100
        same = (len(c) == PAPER_CAREER["n"] and all(abs(sh[g] - PAPER_CAREER[g]) < 0.15 for g in GROUPS))
        log(f"CHECK {FIRST_YEAR}-{CAREER_LAST_T0}: {len(c):,} eligible dyads; " +
            ", ".join(f"{g} {sh[g]:.1f}%" for g in GROUPS) +
            f"   [career analysis: {PAPER_CAREER['n']:,}; LS 73.6, MR 22.3, HD 4.0] -> "
            + ("(not applicable: advisor-advisee dyads removed)" if EXCLUDE_ADVISORS
               else "OK" if same else "DIFFERENT -- check the inputs"))

        def group_summary(df, key, n_formed):
            ct = pd.crosstab(df[key], df["group"]).reindex(columns=GROUPS, fill_value=0)
            out = ct.div(ct.sum(axis=1), axis=0) * 100
            out.columns = [f"{g} %" for g in GROUPS]
            out.insert(0, "eligible", ct.sum(axis=1))
            out.insert(0, "formed", n_formed)
            out["eligible % of formed"] = out["eligible"] / out["formed"] * 100
            return out

        grp["decade"] = (grp["t0"] // 10 * 10).astype(int)
        grp["period"] = period_label(grp["t0"])
        formed = t0s.assign(decade=(t0s["t0"] // 10 * 10).astype(int), period=period_label(t0s["t0"]))
        gd = group_summary(grp, "decade", formed.groupby("decade").size())
        log_table(gd, "P2_groups_by_decade", 2)
        gp = group_summary(grp, "period", formed.groupby("period").size())
        log_table(gp, "P2_groups_by_period", 2)
        rho_hd = pd.Series((grp["group"] == "HD").astype(float)).corr(grp["t0"].astype(float), method="spearman")
        log(f"Spearman correlation of formation year with being HD (eligible dyads): {rho_hd:.3f}")

        # ================= figures (no in-figure titles: the paper's captions describe them) =================
        yrs = by_year[(by_year.index >= FIRST_YEAR) & (by_year["n"] >= 100)]
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        ax.fill_between(yrs.index, yrs["p25"], yrs["p75"], alpha=0.2, color="tab:blue", label="interquartile range")
        ax.plot(yrs.index, yrs["median"], color="tab:blue", lw=2, label="median")
        ax.set_yscale("log")
        ax.set_xlabel("Year of the dyad's first joint publication")
        ax.set_ylabel("Intensity at formation, $r_{ij}(0)$")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "P1_r0_by_year.png"), dpi=300)
        plt.close(fig)

        gp_plot = gp[gp["eligible"] >= 100]
        x = [int(s.split("-")[0]) + 2 for s in gp_plot.index]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for g in GROUPS:
            ax[0 if g == "LS" else 1].plot(x, gp_plot[f"{g} %"], marker="o", color=COLORS[g], label=g)
        ax[0].set_ylabel("Share of eligible dyads (%)")
        ax[0].set_title("LS", fontsize=9)
        ax[1].set_title("MR and HD", fontsize=9)
        for a in ax:
            a.set_xlabel("Period of formation (midpoint)")
            a.legend(frameon=False, fontsize=8)
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "P2_groups_by_period.png"), dpi=300)
        plt.close(fig)
        log(f"\nDone in {time.time() - t_start:.0f}s")
    finally:
        with open(os.path.join(OUT_DIR, "stage3_period_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")
        print(f"\nSaved report to {OUT_DIR}")


if __name__ == "__main__":
    main()