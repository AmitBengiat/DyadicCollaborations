#!/usr/bin/env python3
"""
Sub-question 4 -- are the career differences between intensity patterns
explained by collaboration STRUCTURE?

Works on the Wcorr v3 table (rq1_outcomes_v3_Wcorr/rq1_outcomes_v3_long.csv);
no Neo4j needed. Outcomes are measured in the H years after the exposure
window: pubs, indep, cits, hgain (log scale, reported as % difference) and
active (percentage points). Seniors and juniors separately.

By default the script now runs BOTH outcome windows, H = 5 and H = 10
(paper 4a, Stage 2 round 2, A4). --horizon 10 (or 5) runs one of them only.

VARIANTS (paper 4a, Stage 2 round 3), each with H = 10:
  main       the analysis of the paper (H = 5 and 10, as above);
  noweights  each partner's W at t0 measured WITHOUT the completeness
             weights (record counts, in-graph lower bound);
  ingraph    each partner's W at t0 summed over the network's edges;
  cscore     the paper's analysis restricted to the CS core: both partners'
             CS relevance >= 95.9 (the upper-quartile cut-off of the paper).
  The noweights / ingraph values are read from career_W_alt.csv, written by
  Dyad_lifecycle_4a_round3.py (run it first; the file is found in the
  project). Only the W controls change; groups and outcomes stay the same.
  pre        each partner's W measured BEFORE the collaboration began
             (up to t0 - 1) instead of at t0, so that the control contains
             no publication of the collaboration itself. Values are read
             from career_W_pre.csv, written by Dyad_lifecycle_4a_stage4_pre_onset.py.
  Default: all five variants. --variants main (etc.) runs a subset.

NEWCOMERS (paper 4a, stage 4), in every variant: junior partners with an
academic age of 0 at t0 only, so that all compared researchers are at the
same career stage. HD vs MR and HD vs LS under M0, M1, M1 + team + field,
M2 without W (team, network, field; no collaborative output), and M3.

1. STEPWISE ATTRIBUTION (all three groups, reference LS, the same sample in
   every step):
     M0               group only
     M1               + onset standing (own pubs, h, academic age, partner
                        pubs, formation year)
     M1 + field       + CS relevance of both partners
     M1 + team        + team size (log mean, share of two-author works)
     M1 + own W       + own corrected W at t0              (new)
     M1 + partner W   + partner's corrected W at t0        (new)
     M1 + W           + corrected W at t0 of both partners (new; "M1+W" in the paper)
     M1 + team + W    + team size + W of both partners
     M1 + structure   + network breadth of both partners
     M3               structure + field ("M2" in the paper)
   Shows which block closes the gap, and whether field alone closes it.

2. OVERLAP DIAGNOSTICS: team size and W by group; share of rows whose
   structure stratum (team size x own W x partner W x decade) also holds
   the comparison group; propensity-score trimming counts.

3. COMMON-SUPPORT COMPARISONS (effect of HD):
   a. HD vs MR (the two groups overlap well): M0, M1, M1 + W, M1 + own W,
      M1 + partner W (new), M3, M3 in small teams, and (juniors) M3 among
      newcomers.
   b. Structure CEM: exact matching on the structure strata; stratum fixed
      effects alone, and with the M3 controls added. HD vs LS and HD vs MR.
   c. Propensity trimming (Crump et al. 2009): logit of HD vs the comparison
      group on all M3 covariates; rows with 0.1 <= ps <= 0.9 are kept and
      M3 is fitted on them. HD vs LS and HD vs MR.

4. SUMMARY TABLES per role (HD effect with 95% CI) and all estimates in a CSV.

5. CHECK (H = 10 only): the estimates reported in the paper (junior partners,
   publications) are compared with this run, line by line (OK / DIFF).

Standard errors are clustered by researcher with the same small-sample
correction as statsmodels, so the estimates match the v3 report. Only numpy,
pandas and scipy are needed. Just press Run in PyCharm (no parameters).

Output (sq4_structure_Wcorr/): sq4_report_H5.txt, sq4_report_H10.txt,
  sq4_report_H10_noweights.txt, sq4_report_H10_ingraph.txt,
  sq4_report_H10_cscore.txt, and a CSV of estimates for each
"""

import os
import argparse

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CAREER_W_ALT = r""     # career_W_alt.csv from round 3; empty = search the project
CAREER_W_PRE = r""     # career_W_pre.csv from stage 4; empty = search the project
CS_CORE_CUT  = 95.9    # upper-quartile cut-off of the dyad's mean CS relevance (paper)
VARIANTS     = ["main", "noweights", "ingraph", "cscore", "pre"]
V3_LONG    = os.path.join(SCRIPT_DIR, "rq1_outcomes_v3_Wcorr", "rq1_outcomes_v3_long.csv")
OUT_DIR    = os.path.join(SCRIPT_DIR, "sq4_structure_Wcorr")

GROUPS        = ["LS", "MR", "HD"]
SMALL_TEAM    = 3                      # mean early team size <= 3
PS_TRIM       = (0.1, 0.9)             # Crump et al. (2009) rule of thumb
MIN_PER_GROUP = 100                    # skip a comparison with fewer rows in a group
TEAM_BINS     = [0, 2.5, 3.5, 5, 8, np.inf]
W_BINS        = [-np.inf, 2, 4, 8, 16, 32, 64, 128, np.inf]
Z             = stats.norm.ppf(0.975)

ONSET  = ["l_pubs", "l_h", "acad_age_t0", "l_ppubs", "fy_c", "fy_c2"]
FIELD  = ["cs_f", "partner_cs_f", "cs_miss", "partner_cs_miss"]
TEAM   = ["l_team", "share_two"]
WCOR   = ["l_W", "l_pW"]
NET    = ["l_deg", "l_pdeg"]
STRUCT = TEAM + WCOR + NET
M3     = ONSET + STRUCT + FIELD

NEWCOMER_SPECS = [("M0", []), ("M1", ONSET), ("M1+team+field", ONSET + TEAM + FIELD),
                  ("M2 without W", ONSET + TEAM + NET + FIELD), ("M3", M3)]

STEPS = [("M0", "M0  group only", []),
         ("M1", "M1  + onset standing", ONSET),
         ("M1+field", "    M1 + field", ONSET + FIELD),
         ("M1+team", "    M1 + team size", ONSET + TEAM),
         ("M1+ownW", "    M1 + own W", ONSET + ["l_W"]),
         ("M1+partnerW", "    M1 + partner W", ONSET + ["l_pW"]),
         ("M1+W", "    M1 + W (both partners)", ONSET + WCOR),
         ("M1+team+W", "    M1 + team size + W", ONSET + TEAM + WCOR),
         ("M1+structure", "    M1 + structure (team, W, network)", ONSET + STRUCT),
         ("M3", "M3  structure + field", M3)]

REQUIRED = ["l_pubs", "l_h", "acad_age_t0", "l_ppubs", "fy_c", "l_team", "share_two",
            "l_deg", "l_pdeg", "l_W", "l_pW", "group", "eid"]

# Estimates reported in the paper (H = 10, junior partners, publications, % difference).
# (comparison, analysis): value. Used only for the built-in check.
PAPER_H10_JUNIOR_PUBS = {
    ("HD vs LS", "M0"): -65.9,
    ("HD vs LS", "M1"): -45.6,
    ("HD vs LS", "M1+field"): -40.1,
    ("HD vs LS", "M1+team"): -56.9,
    ("HD vs LS", "M1+team+W"): +6.4,
    ("HD vs LS", "M1+ownW"): +26.9,
    ("HD vs LS", "M1+partnerW"): -50.9,
    ("HD vs LS", "M3"): +7.8,
    ("HD vs MR", "M1"): -11.1,
    ("HD vs MR", "M1+ownW"): +8.0,
    ("HD vs MR", "M1+partnerW"): -17.4,
    ("HD vs MR", "M1+W"): +1.7,
    ("HD vs MR", "CEM-struct+M3"): +4.6,
    ("HD vs MR", "Trimmed M3"): +6.5,
}
CHECK_TOL = 0.15   # percentage points of rounding

pd.set_option("display.width", 300)
pd.set_option("display.max_columns", 20)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--horizon", type=int, nargs="+", default=[5, 10], choices=[5, 10],
                   help="Outcome window(s) of the main variant (years). Default: both.")
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS,
                   help="Which variants to run (default: all).")
    return p.parse_args()


def find_in_project(name, configured=""):
    if configured:
        return configured if os.path.exists(configured) else None
    hits = []
    for dirpath, dirnames, files in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in {".venv", "venv", ".git", "dyad_events"}
                       and not d.startswith("node_events")]
        if name in files:
            hits.append(os.path.join(dirpath, name))
    return max(hits, key=os.path.getmtime) if hits else None


def find_career_w_alt():
    return find_in_project("career_W_alt.csv", CAREER_W_ALT)


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def prepare(df):
    d = df.copy()
    d["l_pubs"] = np.log1p(d["pubs_t0"])
    d["l_h"] = np.log1p(d["h_t0"])
    d["l_ppubs"] = np.log1p(d["partner_pubs_t0"])
    d["fy_c"] = d["first_year"] - 2000
    d["fy_c2"] = d["fy_c"] ** 2
    d["l_team"] = np.log(d["team_mean"].clip(lower=2))
    d["l_deg"] = np.log1p(d["deg_t0"])
    d["l_pdeg"] = np.log1p(d["partner_deg_t0"])
    d["l_W"] = np.log1p(d["W_t0"].clip(lower=0))
    d["l_pW"] = np.log1p(d["partner_W_t0"].clip(lower=0))
    for col in ["cs", "partner_cs"]:
        med = d[col].median()
        d[f"{col}_miss"] = d[col].isna().astype(float)
        d[f"{col}_f"] = d[col].fillna(med if pd.notna(med) else 0.0)
    d = d.dropna(subset=REQUIRED).copy()
    d["decade"] = (d["first_year"] // 10) * 10
    tb = pd.cut(d["team_mean"], TEAM_BINS, labels=False)
    wb = pd.cut(d["W_t0"], W_BINS, labels=False)
    pb = pd.cut(d["partner_W_t0"], W_BINS, labels=False)
    d["struct_stratum"] = (tb.astype(str) + "_" + wb.astype(str) + "_" + pb.astype(str)
                           + "_" + d["decade"].astype(str))
    return d


def with_y(d, outcome, log_y):
    e = d.copy()
    e["y"] = np.log1p(e[outcome].clip(lower=0)) if log_y else e[outcome].astype(float)
    return e.dropna(subset=["y"])


def usable(terms, d):
    return [t for t in terms if t in d.columns and d[t].std() > 0]


def counts(sub, groups):
    vc = sub["group"].value_counts()
    return {g: int(vc.get(g, 0)) for g in groups}


# ----------------------------------------------------------------------
# Estimation (OLS with researcher-clustered SEs, as statsmodels 'cluster')
# ----------------------------------------------------------------------
def demean(A, codes):
    return A - pd.DataFrame(A).groupby(codes).transform("mean").to_numpy()


def ols_cluster(y, X, clusters, extra_cols=0):
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    S = pd.DataFrame(X * e[:, None]).groupby(clusters).sum().to_numpy()
    n, k, G = len(y), X.shape[1] + extra_cols, S.shape[0]
    corr = (G / (G - 1)) * ((n - 1) / (n - k))
    cov = corr * (XtX_inv @ (S.T @ S) @ XtX_inv)
    return b, np.sqrt(np.clip(np.diag(cov), 0, None))


def fit(d, ref, terms, absorb=None):
    """y on group dummies (reference `ref`) + terms; optional absorbed
    fixed effects. Returns {group: (b, lo, hi, p)}, n."""
    terms = usable(terms, d)
    others = [g for g in GROUPS if g != ref and (d["group"] == g).any()]
    parts = [(d["group"] == g).to_numpy(float)[:, None] for g in others]
    if terms:
        parts.append(d[terms].to_numpy(float))
    X = np.hstack(parts)
    y = d["y"].to_numpy(float)
    if absorb is None:
        X = np.hstack([np.ones((len(d), 1)), X])
        extra, off = 0, 1
    else:
        codes = pd.factorize(d[absorb])[0]
        X = demean(X, codes)
        y = y - pd.Series(y).groupby(codes).transform("mean").to_numpy()
        extra, off = int(codes.max()) + 1, 0
    b, se = ols_cluster(y, X, pd.factorize(d["eid"])[0], extra)
    out = {}
    for j, g in enumerate(others):
        bj, sj = b[off + j], se[off + j]
        p = 2 * stats.norm.sf(abs(bj / sj)) if sj > 0 else np.nan
        out[g] = (bj, bj - Z * sj, bj + Z * sj, p)
    return out, len(d)


def logit_ps(sub, treat, terms):
    """Propensity of `treat` (vs the other group in `sub`); Newton-Raphson
    on standardized covariates with a tiny ridge for numerical stability."""
    t = (sub["group"] == treat).to_numpy(float)
    terms = usable(terms, sub)
    Xr = sub[terms].to_numpy(float)
    mu, sd = Xr.mean(axis=0), Xr.std(axis=0)
    sd[sd == 0] = 1.0
    X = np.hstack([np.ones((len(sub), 1)), (Xr - mu) / sd])
    beta = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], 1e-3)
    pen[0] = 0.0
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        grad = X.T @ (t - p) - pen * beta
        H = X.T @ (X * (p * (1 - p))[:, None]) + np.diag(pen)
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))


def cem_pair(d, treat, ref):
    """Rows of treat/ref in structure strata that contain both groups."""
    sub = d[d["group"].isin([treat, ref])]
    ct = pd.crosstab(sub["struct_stratum"], sub["group"])
    both = ct.index[(ct.get(treat, 0) > 0) & (ct.get(ref, 0) > 0)]
    return sub[sub["struct_stratum"].isin(both)], len(both)


# ----------------------------------------------------------------------
# Formatting and recording
# ----------------------------------------------------------------------
def to_units(res, log_y):
    b, lo, hi, p = res
    if log_y:
        return (np.exp(b) - 1) * 100, (np.exp(lo) - 1) * 100, (np.exp(hi) - 1) * 100, p
    return b * 100, lo * 100, hi * 100, p


def fmt(res, log_y):
    e, lo, hi, p = to_units(res, log_y)
    unit = "%" if log_y else "pp"
    return f"{e:+6.1f}{unit} [{lo:+6.1f},{hi:+6.1f}] p={p:.2g}"


def cell(rec):
    return f"{rec['est']:+.1f} [{rec['lo']:+.1f},{rec['hi']:+.1f}]"


# ----------------------------------------------------------------------
def run_horizon(H, df, tag="", note=""):
    report_path = os.path.join(OUT_DIR, f"sq4_report_H{H}{tag}.txt")
    est_path = os.path.join(OUT_DIR, f"sq4_estimates_H{H}{tag}.csv")
    rep, recs = [], []

    def log(line=""):
        print(line)
        rep.append(line)

    def record(role, outcome, comparison, analysis, res, n, log_y):
        e, lo, hi, p = to_units(res, log_y)
        recs.append({"role": role, "outcome": outcome, "comparison": comparison,
                     "analysis": analysis, "est": e, "lo": lo, "hi": hi, "p": p, "n": n,
                     "unit": "%" if log_y else "pp"})

    outcomes = [(f"pubs_{H}", True), (f"indep_{H}", True), (f"cits_{H}", True),
                (f"hgain_{H}", True), (f"active_{H}", False)]

    log("SUB-QUESTION 4 -- career differences vs collaboration structure (corrected W)")
    if note:
        log(f"VARIANT{tag}: {note}")
    log(f"Input: {V3_LONG}")
    log(f"Outcomes: {H} years after the exposure window. Log outcomes: % difference; "
        f"active: percentage points. SEs clustered by researcher.")
    log("Structure = team size + corrected W of both partners + network breadth of both partners; "
        "field = CS relevance.")

    for role in ["senior", "junior"]:
        d = prepare(df[df["role"] == role])
        log("\n" + "=" * 100)
        log(f"{role.upper()} PARTNERS  (rows: " +
            ", ".join(f"{g}={c:,}" for g, c in counts(d, GROUPS).items()) + ")")
        log("=" * 100)

        # ---------------- overlap diagnostics ----------------
        log("\nA. OVERLAP DIAGNOSTICS")
        q = (d.groupby("group")[["team_mean", "W_t0", "partner_W_t0"]]
               .quantile([0.1, 0.5, 0.9]).unstack().reindex(GROUPS).round(1))
        q.columns = [f"{c}_p{int(p * 100)}" for c, p in q.columns]
        log("Quantiles (p10 / p50 / p90):")
        log(q.to_string())

        trim_idx = {}
        for ref in ["LS", "MR"]:
            matched, n_str = cem_pair(d, "HD", ref)
            tot, mt = counts(d, ["HD", ref]), counts(matched, ["HD", ref])
            log(f"\nHD vs {ref} -- structure strata holding both groups: {n_str:,}. Rows matched: "
                f"HD {mt['HD']:,}/{tot['HD']:,} ({mt['HD'] / max(tot['HD'], 1) * 100:.0f}%), "
                f"{ref} {mt[ref]:,}/{tot[ref]:,} ({mt[ref] / max(tot[ref], 1) * 100:.0f}%)")
            sub = d[d["group"].isin(["HD", ref])]
            ps = logit_ps(sub, "HD", M3)
            keep = (ps >= PS_TRIM[0]) & (ps <= PS_TRIM[1])
            trim_idx[ref] = sub.index[keep]
            kt = counts(sub[keep], ["HD", ref])
            log(f"HD vs {ref} -- propensity trimming [{PS_TRIM[0]}, {PS_TRIM[1]}]: kept "
                f"HD {kt['HD']:,}/{tot['HD']:,} ({kt['HD'] / max(tot['HD'], 1) * 100:.0f}%), "
                f"{ref} {kt[ref]:,}/{tot[ref]:,} ({kt[ref] / max(tot[ref], 1) * 100:.0f}%); "
                f"median ps: HD {np.median(ps[sub['group'].to_numpy() == 'HD']):.2f}, "
                f"{ref} {np.median(ps[sub['group'].to_numpy() == ref]):.2f}")

        # ---------------- per outcome ----------------
        for outcome, log_y in outcomes:
            e = with_y(d, outcome, log_y)
            log("\n" + "-" * 100)
            log(f"{role} -- {outcome}")
            log("-" * 100)

            log(f"B. Stepwise, reference LS (n={len(e):,} in every step)")
            for key, label, terms in STEPS:
                try:
                    res, n = fit(e, "LS", terms)
                except Exception as ex:
                    log(f"  {label:40s} failed ({type(ex).__name__}: {ex})")
                    continue
                log(f"  {label:40s} " + "   ".join(f"{g}: {fmt(res[g], log_y)}" for g in ["MR", "HD"] if g in res))
                for g in [x for x in ["MR", "HD"] if x in res]:
                    record(role, outcome, f"{g} vs LS", key, res[g], n, log_y)

            log("C1. HD vs MR (reference MR)")
            hm = e[e["group"].isin(["MR", "HD"])]
            specs = [("M0", hm, []), ("M1", hm, ONSET),
                     ("M1+W", hm, ONSET + WCOR), ("M1+ownW", hm, ONSET + ["l_W"]),
                     ("M1+partnerW", hm, ONSET + ["l_pW"]),
                     ("M3", hm, M3),
                     ("M3 small", hm[hm["team_mean"] <= SMALL_TEAM], M3)]
            if role == "junior":
                specs.append(("M3 newcomers", hm[hm["acad_age_t0"] == 0], M3))
            for key, sub, terms in specs:
                c = counts(sub, ["MR", "HD"])
                if min(c.values()) < MIN_PER_GROUP:
                    log(f"  {key:16s} skipped (MR={c['MR']:,}, HD={c['HD']:,})")
                    continue
                res, n = fit(sub, "MR", terms)
                log(f"  {key:16s} n={n:,} (MR={c['MR']:,}, HD={c['HD']:,})  HD: {fmt(res['HD'], log_y)}")
                record(role, outcome, "HD vs MR", key, res["HD"], n, log_y)

            log("C2. Structure CEM (stratum FE; team size x own W x partner W x decade)")
            for ref in ["LS", "MR"]:
                matched, n_str = cem_pair(e, "HD", ref)
                c = counts(matched, ["HD", ref])
                if min(c.values()) < MIN_PER_GROUP:
                    log(f"  HD vs {ref}: skipped (HD={c['HD']:,}, {ref}={c[ref]:,})")
                    continue
                for key, terms in [("CEM-struct", []), ("CEM-struct+M3", M3)]:
                    res, n = fit(matched, ref, terms, absorb="struct_stratum")
                    log(f"  HD vs {ref} {key:14s} n={n:,} (HD={c['HD']:,}, {ref}={c[ref]:,}, "
                        f"strata={n_str:,})  HD: {fmt(res['HD'], log_y)}")
                    record(role, outcome, f"HD vs {ref}", key, res["HD"], n, log_y)

            log("C3. Propensity-trimmed, M3")
            for ref in ["LS", "MR"]:
                sub = e.loc[e.index.intersection(trim_idx[ref])]
                c = counts(sub, ["HD", ref])
                if min(c.values()) < MIN_PER_GROUP:
                    log(f"  HD vs {ref}: skipped (HD={c['HD']:,}, {ref}={c[ref]:,})")
                    continue
                res, n = fit(sub, ref, M3)
                log(f"  HD vs {ref} trimmed M3    n={n:,} (HD={c['HD']:,}, {ref}={c[ref]:,})  "
                    f"HD: {fmt(res['HD'], log_y)}")
                record(role, outcome, f"HD vs {ref}", "Trimmed M3", res["HD"], n, log_y)

            if role == "junior":
                log("D. Newcomers only (junior partners with academic age 0 at t0)")
                nw = e[e["acad_age_t0"] == 0]
                for ref in ["MR", "LS"]:
                    sub = nw[nw["group"].isin(["HD", ref])]
                    c = counts(sub, ["HD", ref])
                    if min(c.values()) < MIN_PER_GROUP:
                        log(f"  HD vs {ref}: skipped (HD={c['HD']:,}, {ref}={c[ref]:,})")
                        continue
                    for key, terms in NEWCOMER_SPECS:
                        res, n = fit(sub, ref, terms)
                        log(f"  HD vs {ref} {key:18s} n={n:,} (HD={c['HD']:,}, {ref}={c[ref]:,})  "
                            f"HD: {fmt(res['HD'], log_y)}")
                        record(role, outcome, f"HD vs {ref} (newcomers)", key, res["HD"], n, log_y)

    # ---------------- summary ----------------
    est = pd.DataFrame(recs)
    est.to_csv(est_path, index=False)
    log("\n" + "=" * 100)
    log(f"SUMMARY (H = {H}) -- effect of HD, 95% CI (% for log outcomes, pp for active)")
    log("=" * 100)
    newcomer_cols = [k for k, _ in NEWCOMER_SPECS]
    layouts = {
        "HD vs MR (newcomers)": newcomer_cols,
        "HD vs LS (newcomers)": newcomer_cols,
        "HD vs LS": ["M0", "M1", "M1+field", "M1+team", "M1+ownW", "M1+partnerW", "M1+W",
                     "M1+team+W", "M3", "CEM-struct+M3", "Trimmed M3"],
        "HD vs MR": ["M0", "M1", "M1+W", "M1+ownW", "M1+partnerW", "M3", "M3 small",
                     "M3 newcomers", "CEM-struct+M3", "Trimmed M3"],
    }
    for role in ["senior", "junior"]:
        for comp, cols in layouts.items():
            sub = est[(est["role"] == role) & (est["comparison"] == comp)]
            cols = [c for c in cols if c in set(sub["analysis"])]
            if not cols:
                continue
            table = pd.DataFrame(index=[o for o, _ in outcomes], columns=cols, dtype=object)
            for r in sub.itertuples(index=False):
                if r.analysis in cols:
                    table.loc[r.outcome, r.analysis] = cell(r._asdict())
            log(f"\n{role} -- {comp}")
            log(table.fillna("-").to_string())

    # ---------------- check against the paper ----------------
    if H == 10 and tag == "" and len(est):
        log("\n" + "=" * 100)
        log("CHECK against the paper (H = 10, junior partners, pubs_10, % difference)")
        log("=" * 100)
        jr = est[(est["role"] == "junior") & (est["outcome"] == "pubs_10")]
        n_ok = 0
        for (comp, analysis), paper in PAPER_H10_JUNIOR_PUBS.items():
            row = jr[(jr["comparison"] == comp) & (jr["analysis"] == analysis)]
            if row.empty:
                log(f"  {comp:9s} {analysis:14s} paper {paper:+6.1f}   this run: missing")
                continue
            val = float(row["est"].iloc[0])
            ok = abs(val - paper) <= CHECK_TOL
            n_ok += ok
            log(f"  {comp:9s} {analysis:14s} paper {paper:+6.1f}   this run {val:+6.1f}   "
                f"{'OK' if ok else 'DIFF'}")
        log(f"{n_ok} of {len(PAPER_H10_JUNIOR_PUBS)} paper values reproduced.")

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")
    print(f"Saved estimates to {est_path}")


def main():
    args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.path.exists(V3_LONG):
        raise FileNotFoundError(f"{V3_LONG} not found -- run Dyad_lifecycle_rq1_outcomes_v3_Wcorr.py first.")
    df = pd.read_csv(V3_LONG)
    if "main" in args.variants:
        for H in sorted(set(args.horizon)):
            print(f"\n\n######## MAIN, OUTCOME WINDOW H = {H} ########")
            run_horizon(H, df)

    w_variants = [v for v in ["noweights", "ingraph"] if v in args.variants]
    if w_variants:
        path = find_career_w_alt()
        if path is None:
            print("\ncareer_W_alt.csv not found -- run Dyad_lifecycle_4a_round3.py first. "
                  f"Skipping {w_variants}.")
        else:
            alt = pd.read_csv(path)
            for v in w_variants:
                cols = [f"W_t0_{v}", f"partner_W_t0_{v}"]
                if not set(cols) <= set(alt.columns):
                    print(f"\n{path} has no {v} columns -- skipping {v}.")
                    continue
                d = df.drop(columns=["W_t0", "partner_W_t0"]).merge(
                    alt[["a_idx", "b_idx", "role"] + cols], on=["a_idx", "b_idx", "role"], how="left")
                d = d.rename(columns={cols[0]: "W_t0", cols[1]: "partner_W_t0"})
                miss = d["W_t0"].isna().mean() * 100
                label = {"noweights": "W at t0 without the completeness weights (record counts, "
                                      "in-graph lower bound)",
                         "ingraph": "W at t0 summed over the network's edges (no correction)"}[v]
                print(f"\n\n######## VARIANT {v}, H = 10 ########")
                run_horizon(10, d, tag=f"_{v}",
                            note=f"{label}; source {path}; rows without a value: {miss:.1f}%")

    if "pre" in args.variants:
        path = find_in_project("career_W_pre.csv", CAREER_W_PRE)
        if path is None:
            print("\ncareer_W_pre.csv not found -- run Dyad_lifecycle_4a_stage4_pre_onset.py first. Skipping pre.")
        else:
            pre = pd.read_csv(path)
            d = df.drop(columns=["W_t0", "partner_W_t0"]).merge(
                pre[["a_idx", "b_idx", "role", "W_pre", "partner_W_pre"]],
                on=["a_idx", "b_idx", "role"], how="left")
            d = d.rename(columns={"W_pre": "W_t0", "partner_W_pre": "partner_W_t0"})
            miss = d["W_t0"].isna().mean() * 100
            print("\n\n######## VARIANT pre, H = 10 ########")
            run_horizon(10, d, tag="_pre",
                        note=f"W of both partners up to t0 - 1 (before the collaboration began) instead of at t0; "
                             f"source {path}; rows without a value: {miss:.1f}%")

    if "cscore" in args.variants:
        cs_a = df["cs"].fillna(0.0)
        cs_b = df["partner_cs"].fillna(0.0)
        d = df[(cs_a >= CS_CORE_CUT) & (cs_b >= CS_CORE_CUT)].copy()
        print(f"\n\n######## VARIANT cscore, H = 10 ########")
        run_horizon(10, d, tag="_cscore",
                    note=f"CS core only: both partners' CS relevance >= {CS_CORE_CUT} "
                         f"({len(d):,} of {len(df):,} rows)")


if __name__ == "__main__":
    main()