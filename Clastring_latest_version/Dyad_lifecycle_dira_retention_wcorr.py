#!/usr/bin/env python3
"""
Direction A -- does an intensive first collaboration keep newcomers in science?
Version with the CORRECTED W (Wcorr).

Builds on the Wcorr v3 sample and covariates
(rq1_outcomes_v3_Wcorr/rq1_outcomes_v3_long.csv): early-intensity group
(LS / MR / HD) from dyad ages 0-4 computed with the corrected W, junior
partners only, with team size, network breadth, corrected W at t0, CS
relevance and onset standing already computed.

Changes from the previous version:
  1. Input is the Wcorr v3 table; output goes to dirA_retention_Wcorr/.
  2. Publication years are read from the cache written by the Wcorr v3
     script; Neo4j is queried only for researchers missing from it.
  3. Cox standard errors are now CLUSTERED BY RESEARCHER (the same junior
     can appear in several dyads). The previous run fell back to
     model-based SEs because statsmodels returns NaN score residuals for
     observations that are never in a risk set at any event time; those
     observations contribute nothing to the partial likelihood, so their
     residuals are set to 0 and the sandwich (Lin-Wei) covariance is
     computed directly. Each line states which SE type was used.
  4. Structure controls: the partner's corrected W at t0 (and the junior's
     own, in sample (i)) is added to the Cox model.
  5. New section 0: raw difference in "still publishing at the end of the
     10-year window" (no controls), so the report shows the raw gap next to
     the matched (CEM) estimate.

Retention is analysed as SURVIVAL in science, with a landmark design so that
nothing inside the exposure window is counted as an outcome:
  - At risk: juniors who published in the last two years of the exposure
    window (t0+3 or t0+4). Juniors who stopped earlier are reported but
    excluded (their exit could itself have shaped the early intensity).
  - Clock starts at t0+3. Exit = no publication in the last 3 data years
    (2023-2025), the same rule used for retirement in the pipeline; the
    exit time is the last publication year. Follow-up is capped at 15 years.

Samples: (i) all juniors, (ii) newcomers (academic age 0 at t0),
(iii) strict newcomers (academic age 0 and all first-year works joint with
this partner). Reported per sample: raw gap, share not at risk, Kaplan-Meier,
Cox (vs LS and vs MR), CEM (vs LS and vs MR), small teams HD vs MR.

Just press Run in PyCharm (after the Wcorr v3 script has finished).
Output: dirA_retention_Wcorr/dirA_report.txt
"""

import os
import re
import json
import time

import numpy as np
import pandas as pd

SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
V3_DIR          = os.path.join(SCRIPT_DIR, "rq1_outcomes_v3_Wcorr")
V3_LONG         = os.path.join(V3_DIR, "rq1_outcomes_v3_long.csv")
PUB_YEARS_CACHE = os.path.join(V3_DIR, "pub_years_cache.pkl")
OUT_DIR         = os.path.join(SCRIPT_DIR, "dirA_retention_Wcorr")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

EXPOSURE_YEARS = 5
DATA_LAST_YEAR = 2025
EXIT_GAP       = 3        # no publication in the last 3 data years = exited
FOLLOW_UP      = 15       # years after the landmark
KM_POINTS      = [5, 10, 12]
GROUPS         = ["LS", "MR", "HD"]

pd.set_option("display.width", 200)


# ----------------------------------------------------------------------
# Work records (only used for researchers missing from the cache)
# ----------------------------------------------------------------------
def parse_works(raw):
    if raw is None:
        return []
    if isinstance(raw, list):
        if len(raw) == 0:
            return []
        if isinstance(raw[0], dict):
            return raw
        works = []
        for item in raw:
            works.extend(_parse_one(str(item)))
        return works
    return _parse_one(str(raw))


def _parse_one(raw):
    candidate = raw.strip()
    if not candidate:
        return []
    if not candidate.startswith("["):
        candidate = "[" + candidate + "]"
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        dates = re.findall(r'"publication_date":\s*"(\d{4})-\d{2}-\d{2}"', raw)
        return [{"publication_date": f"{y}-01-01"} for y in dates]


def extract_year(date_str):
    if not date_str:
        return None
    m = re.match(r"(\d{4})", str(date_str))
    return int(m.group(1)) if m else None


def check_neo4j():
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        driver.close()
        print(f"Neo4j is reachable at {NEO4J_URI}.")
    except Exception as e:
        raise SystemExit(f"\nNeo4j is NOT reachable at {NEO4J_URI} ({type(e).__name__}).\n"
                         f"Start the database (Neo4j Desktop -> Start), wait until it shows as running,\n"
                         f"and re-run this script.")


def fetch_years(element_ids):
    from neo4j import GraphDatabase
    element_ids = list(element_ids)
    print(f"Fetching publication years for {len(element_ids):,} researchers ...")
    BATCH, MAX_RETRIES = 5_000, 6
    out = {}
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    for i in range(0, len(element_ids), BATCH):
        batch_ids = element_ids[i:i + BATCH]
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                batch = {}
                with driver.session(database=NEO4J_DATABASE) as session:
                    result = session.run(
                        "MATCH (n) WHERE elementId(n) IN $ids "
                        "RETURN elementId(n) AS element_id, n.works AS works",
                        ids=batch_ids)
                    for rec in result:
                        ys = [extract_year(w.get("publication_date"))
                              for w in parse_works(rec["works"]) if isinstance(w, dict)]
                        batch[rec["element_id"]] = np.asarray([y for y in ys if y is not None],
                                                              dtype=np.int32)
                out.update(batch)
                break
            except Exception as e:
                wait = min(30 * attempt, 180)
                print(f"  WARNING: batch at {i:,} failed (attempt {attempt}/{MAX_RETRIES}): "
                      f"{type(e).__name__}: {str(e)[:160]}")
                if attempt == MAX_RETRIES:
                    driver.close()
                    raise RuntimeError("Neo4j did not respond after several attempts. "
                                       "Restart Neo4j and re-run.")
                print(f"  retrying in {wait}s (if Neo4j crashed, restart it now) ...")
                try:
                    driver.close()
                except Exception:
                    pass
                time.sleep(wait)
                driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        print(f"  fetched {min(i + BATCH, len(element_ids)):,} / {len(element_ids):,}")
    driver.close()
    return out


def load_years(eids):
    """Publication years per researcher: from the v3 cache, Neo4j for the rest."""
    eids = list(eids)
    years = {}
    if os.path.exists(PUB_YEARS_CACHE):
        cache = pd.read_pickle(PUB_YEARS_CACHE)
        years = {e: cache[e] for e in eids if e in cache.index}
        print(f"Publication years from cache: {len(years):,} / {len(eids):,} researchers")
    missing = [e for e in eids if e not in years]
    if missing:
        check_neo4j()
        years.update(fetch_years(missing))
    return years


# ----------------------------------------------------------------------
# Survival variables
# ----------------------------------------------------------------------
def survival_vars(years, t0):
    """Returns (at_risk, duration, event) for one junior in one dyad.
    Clock starts at t0+3; at risk if they published in t0+3 or t0+4."""
    if years is None or len(years) == 0:
        return 0, np.nan, np.nan
    start = t0 + EXPOSURE_YEARS - 2           # t0 + 3
    landmark_end = t0 + EXPOSURE_YEARS - 1    # t0 + 4
    at_risk = int(((years >= start) & (years <= landmark_end)).any())
    if not at_risk:
        return 0, np.nan, np.nan
    last = int(years.max())
    exited = last <= DATA_LAST_YEAR - EXIT_GAP
    dur = (last - start + 1) if exited else (DATA_LAST_YEAR - start + 1)
    event = int(exited and dur <= FOLLOW_UP)
    return 1, float(min(dur, FOLLOW_UP)), event


def km_at(durations, events, points):
    """Kaplan-Meier survival probability at the given times."""
    d = np.asarray(durations, float)
    e = np.asarray(events, int)
    S, out, times = 1.0, {}, np.unique(d[e == 1])
    s_at = []
    for u in times:
        n = (d >= u).sum()
        k = ((d == u) & (e == 1)).sum()
        S *= (1 - k / n) if n > 0 else 1.0
        s_at.append((u, S))
    for p in points:
        prior = [s for (u, s) in s_at if u <= p]
        out[p] = prior[-1] if prior else 1.0
    return out


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
def prepare(df):
    d = df.copy()
    d["l_pubs"] = np.log1p(d["pubs_t0"])
    d["l_ppubs"] = np.log1p(d["partner_pubs_t0"])
    d["l_pdeg"] = np.log1p(d["partner_deg_t0"])
    d["l_team"] = np.log(d["team_mean"].clip(lower=2))
    d["l_W"] = np.log1p(d["W_t0"].clip(lower=0))
    d["l_pW"] = np.log1p(d["partner_W_t0"].clip(lower=0))
    for col in ["cs", "partner_cs"]:
        med = d[col].median()
        d[f"{col}_miss"] = d[col].isna().astype(float)
        d[f"{col}_f"] = d[col].fillna(med if pd.notna(med) else 0.0)
    d["period"] = (d["first_year"] // 5) * 5
    return d


def covariates(d, include_own=True):
    terms = ["l_ppubs", "l_pdeg", "l_pW", "l_team", "share_two"]
    if include_own:
        if d["l_pubs"].std() > 0:
            terms.insert(0, "l_pubs")
        if d["l_W"].std() > 0:
            terms.insert(1, "l_W")
    for col in ["cs", "partner_cs"]:
        if d[f"{col}_f"].std() > 0:
            terms.append(f"{col}_f")
        if 0 < d[f"{col}_miss"].mean() < 1:
            terms.append(f"{col}_miss")
    return terms


def cluster_cov_cox(mod, res, groups):
    """Lin-Wei sandwich covariance clustered by `groups`.
    Rows whose score residuals are NaN (never in a risk set at any event
    time) contribute nothing to the score and are set to 0."""
    params = np.asarray(res.params, dtype=float)
    try:
        U = np.asarray(res.score_residuals, dtype=float)
    except Exception:
        U = np.asarray(mod.score_residuals(params), dtype=float)
    nan_rows = np.isnan(U).any(axis=1)
    U = np.where(np.isnan(U), 0.0, U)
    G = pd.DataFrame(U).groupby(np.asarray(groups)).sum().to_numpy()
    V = np.asarray(res.cov_params(), dtype=float)
    cov = V @ (G.T @ G) @ V
    return cov, int(nan_rows.sum()), G.shape[0]


def fit_cox(d, ref, terms):
    from scipy import stats
    from statsmodels.duration.hazard_regression import PHReg
    d = d.dropna(subset=["duration", "event"] + terms).copy()
    formula = f"duration ~ C(group, Treatment(reference='{ref}')) + " + " + ".join(terms)
    mod = PHReg.from_formula(formula, data=d, status=d["event"].to_numpy(),
                             strata=d["period"].to_numpy())
    res = mod.fit()
    params = np.asarray(res.params, dtype=float)
    try:
        cov, n_zero, n_clusters = cluster_cov_cox(mod, res, pd.factorize(d["eid"])[0])
        diag = np.diag(cov)
        if not np.all(np.isfinite(diag)) or np.any(diag <= 0):
            raise ValueError("non-finite clustered variance")
        se_type = f"SE clustered ({n_clusters:,} researchers; {n_zero:,} rows never at risk)"
    except Exception as e:
        cov = np.asarray(res.cov_params(), dtype=float)
        se_type = f"SE model-based -- clustered failed ({type(e).__name__}: {str(e)[:80]})"
    se = np.sqrt(np.diag(cov))
    names = list(mod.exog_names)
    out = {}
    for g in GROUPS:
        keys = [i for i, n in enumerate(names) if f"[T.{g}]" in n]
        if keys:
            i = keys[0]
            b, s = params[i], se[i]
            p = 2 * stats.norm.sf(abs(b / s))
            out[g] = (np.exp(b), np.exp(b - 1.96 * s), np.exp(b + 1.96 * s), p)
    return out, len(d), int(d["event"].sum()), se_type


def cem_strata(d, include_own_pubs=True):
    tb = pd.cut(d["team_mean"], [0, 2.5, 3.5, 5, 8, np.inf], labels=False)
    pp = pd.cut(d["partner_pubs_t0"], [-1, 5, 15, 40, 100, np.inf], labels=False)
    pd_ = pd.cut(d["partner_deg_t0"], [-1, 2, 5, 15, 50, np.inf], labels=False)
    s = tb.astype(str) + "_" + pp.astype(str) + "_" + pd_.astype(str) + "_" + d["period"].astype(str)
    if include_own_pubs:
        op = pd.cut(d["pubs_t0"], [-1, 0, 1, 3, 6, 15, np.inf], labels=False)
        s = s + "_" + op.astype(str)
    return s


def lpm_effects(m):
    ci = m.conf_int()
    out = {}
    for g in GROUPS:
        keys = [k for k in m.params.index if f"[T.{g}]" in k]
        if keys:
            k = keys[0]
            out[g] = (m.params[k], ci.loc[k, 0], ci.loc[k, 1], m.pvalues[k])
    return out


def fit_raw(d, ref):
    """Raw difference in active_10 (group only), SEs clustered by researcher."""
    import statsmodels.formula.api as smf
    d = d.dropna(subset=["active_10"])
    m = smf.ols(f"active_10 ~ C(group, Treatment(reference='{ref}'))", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["eid"])[0]})
    return lpm_effects(m), int(m.nobs)


def fit_cem(d, ref, include_own_pubs=True):
    import statsmodels.formula.api as smf
    d = d.dropna(subset=["active_10"]).copy()
    d["stratum"] = cem_strata(d, include_own_pubs)
    has_ref = d.groupby("stratum")["group"].apply(lambda s: (s == ref).any())
    has_oth = d.groupby("stratum")["group"].apply(lambda s: (s != ref).any())
    keep = has_ref[has_ref & has_oth].index
    d = d[d["stratum"].isin(keep)]
    m = smf.ols(f"active_10 ~ C(group, Treatment(reference='{ref}')) + C(stratum)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["eid"])[0]})
    return lpm_effects(m), int(m.nobs), d["stratum"].nunique()


def fmt_hr(hr, lo, hi, p):
    return f"HR={hr:.2f} [{lo:.2f},{hi:.2f}] p={p:.2g}"


def fmt_pp(b, lo, hi, p):
    return f"{b * 100:+.1f}pp [{lo * 100:+.1f},{hi * 100:+.1f}] p={p:.2g}"


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, "dirA_report.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    if not os.path.exists(V3_LONG):
        raise FileNotFoundError(f"{V3_LONG} not found -- run Dyad_lifecycle_rq1_outcomes_v3_Wcorr.py first.")
    df = pd.read_csv(V3_LONG)
    jr = df[df["role"] == "junior"].copy()

    years = load_years(pd.unique(jr["eid"].dropna()))
    sv = [survival_vars(years.get(e), int(t0)) for e, t0 in zip(jr["eid"], jr["first_year"])]
    jr["at_risk"], jr["duration"], jr["event"] = zip(*sv)
    jr = prepare(jr)

    log("DIRECTION A (corrected W) -- retention of junior partners (landmark survival analysis)")
    log(f"Input: {V3_LONG}")
    log(f"Clock starts at t0+3; at risk = published in t0+3 or t0+4; exit = no publication "
        f"in {DATA_LAST_YEAR - EXIT_GAP + 1}-{DATA_LAST_YEAR}; follow-up capped at {FOLLOW_UP} years.")

    samples = {
        "(i) all juniors": (jr, True),
        "(ii) newcomers (academic age 0)": (jr[jr["acad_age_t0"] == 0], False),
        "(iii) strict newcomers (age 0, first-year works all with this partner)":
            (jr[(jr["acad_age_t0"] == 0) & (jr["pubs_in_t0"] <= jr["joint_t0"])], False),
    }

    for label, (s, own) in samples.items():
        log("\n" + "=" * 78)
        log(f"SAMPLE {label}")
        log("=" * 78)

        log("\n1. Juniors per group and share NOT at risk at the landmark "
            "(stopped publishing during years 0-4):")
        for g in GROUPS:
            sg = s[s["group"] == g]
            if len(sg):
                log(f"  {g}: n={len(sg):,}  not at risk: {(1 - sg['at_risk'].mean()) * 100:.1f}%")

        r = s[s["at_risk"] == 1]

        log("\n0. Raw difference, still publishing at end of 10-year window (no controls):")
        for ref in ["LS", "MR"]:
            try:
                res, n = fit_raw(r, ref)
                log(f"  vs {ref} (n={n:,}): " +
                    "  ".join(f"{g}: {fmt_pp(*res[g])}" for g in GROUPS if g in res))
            except Exception as e:
                log(f"  vs {ref}: failed ({type(e).__name__}: {e})")

        log(f"\n2. Kaplan-Meier: share still publishing, by years since landmark (at-risk n={len(r):,})")
        for g in GROUPS:
            rg = r[r["group"] == g]
            if len(rg):
                km = km_at(rg["duration"], rg["event"], KM_POINTS)
                log(f"  {g}: n={len(rg):,}  " + "  ".join(f"{p}y: {km[p] * 100:.1f}%" for p in KM_POINTS))

        terms = covariates(r, include_own=own)
        log(f"\n3. Cox model of exit (controls: {', '.join(terms)}; strata: 5-yr period)")
        for ref in ["LS", "MR"]:
            try:
                res, n, ne, se_type = fit_cox(r, ref, terms)
                log(f"  vs {ref} (n={n:,}, exits={ne:,}): " +
                    "  ".join(f"{g}: {fmt_hr(*res[g])}" for g in GROUPS if g in res))
                log(f"      [{se_type}]")
            except Exception as e:
                log(f"  vs {ref}: failed ({type(e).__name__}: {e})")

        log("\n4. CEM, outcome = still publishing at end of 10-year window (linear probability)")
        for ref in ["LS", "MR"]:
            try:
                res, n, ns = fit_cem(r, ref, include_own_pubs=own)
                log(f"  vs {ref} (n={n:,}, strata={ns:,}): " +
                    "  ".join(f"{g}: {fmt_pp(*res[g])}" for g in GROUPS if g in res))
            except Exception as e:
                log(f"  vs {ref}: failed ({type(e).__name__}: {e})")

        small = r[(r["team_mean"] <= 3) & (r["group"].isin(["MR", "HD"]))]
        log(f"\n5. Small teams only (mean early team size <= 3), HD vs MR "
            f"(MR n={int((small['group'] == 'MR').sum()):,}, HD n={int((small['group'] == 'HD').sum()):,})")
        for g in ["MR", "HD"]:
            sg = small[small["group"] == g]
            if len(sg):
                km = km_at(sg["duration"], sg["event"], KM_POINTS)
                log(f"  KM {g}: " + "  ".join(f"{p}y: {km[p] * 100:.1f}%" for p in KM_POINTS))
        try:
            res, n, ne, se_type = fit_cox(small, "MR", covariates(small, include_own=own))
            if "HD" in res:
                log(f"  Cox HD vs MR (n={n:,}, exits={ne:,}): {fmt_hr(*res['HD'])}")
                log(f"      [{se_type}]")
        except Exception as e:
            log(f"  Cox: failed ({type(e).__name__}: {e})")
        try:
            res, n, ns = fit_cem(small, "MR", include_own_pubs=own)
            if "HD" in res:
                log(f"  CEM HD vs MR (n={n:,}, strata={ns:,}): {fmt_pp(*res['HD'])}")
        except Exception as e:
            log(f"  CEM: failed ({type(e).__name__}: {e})")

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()