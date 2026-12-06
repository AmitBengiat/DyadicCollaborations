#!/usr/bin/env python3
"""
Direction A -- does an intensive first collaboration keep newcomers in science?

Builds on the v3 sample and covariates (rq1_outcomes_v3/rq1_outcomes_v3_long.csv):
early-intensity group (LS / MR / HD) from dyad ages 0-4, junior partners only,
with team size, network breadth, CS relevance, and onset standing already
computed. The only new data fetched from Neo4j are the juniors' publication
years (to know when each one stopped publishing).

Retention is analysed as SURVIVAL in science, with a landmark design so that
nothing inside the exposure window is counted as an outcome:
  - At risk: juniors who published in the last two years of the exposure
    window (t0+3 or t0+4). Juniors who stopped earlier are reported but
    excluded (their exit could itself have shaped the early intensity).
  - Clock starts at t0+3. Exit = no publication in the last 3 data years
    (2023-2025), the same rule used for retirement in the pipeline; the
    exit time is the last publication year. Follow-up is capped at 15 years.

For three samples -- (i) all juniors, (ii) newcomers (academic age 0 at t0),
(iii) strict newcomers (academic age 0 and all first-year works joint with
this partner) -- the script reports:
  1. Share not at risk at the landmark (exited during the exposure window).
  2. Kaplan-Meier share still publishing 5, 10 and 12 years after the
     landmark, by group.
  3. Cox proportional-hazards model of exit: group + controls (own pubs at
     t0, partner's pubs and network breadth, team size, share of two-author
     works, CS relevance of both partners), baseline hazard stratified by
     5-year formation period, SEs clustered by researcher. HR < 1 = lower
     exit risk than LS = better retention.
  4. Strict matching (CEM) on the binary outcome "still publishing in the
     last 3 years of the 10-year window" (active_10): strata = team size x
     partner's pubs x partner's network breadth x 5-year period
     (x own pubs for sample (i)); linear probability model with stratum
     fixed effects. Reported vs LS and HD vs MR.
  5. Small teams only (mean early team size <= 3): HD vs MR, Cox and CEM.

Requires Neo4j to be running. Just press Run in PyCharm.
Output: dirA_retention/dirA_report.txt
"""

import os
import re
import json
import time

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V3_LONG    = os.path.join(SCRIPT_DIR, "rq1_outcomes_v3", "rq1_outcomes_v3_long.csv")
OUT_DIR    = os.path.join(SCRIPT_DIR, "dirA_retention")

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
# Work records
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


def fetch_years(element_ids):
    from neo4j import GraphDatabase
    element_ids = list(element_ids)
    print(f"Fetching publication years for {len(element_ids):,} researchers ...")
    BATCH, MAX_RETRIES = 5_000, 4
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
                print(f"  WARNING: batch at {i:,} failed (attempt {attempt}/{MAX_RETRIES}): "
                      f"{type(e).__name__}: {e}")
                if attempt == MAX_RETRIES:
                    driver.close()
                    raise
                try:
                    driver.close()
                except Exception:
                    pass
                time.sleep(5 * attempt)
                driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        print(f"  fetched {min(i + BATCH, len(element_ids)):,} / {len(element_ids):,}")
    driver.close()
    return out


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
    for col in ["cs", "partner_cs"]:
        med = d[col].median()
        d[f"{col}_miss"] = d[col].isna().astype(float)
        d[f"{col}_f"] = d[col].fillna(med if pd.notna(med) else 0.0)
    d["period"] = (d["first_year"] // 5) * 5
    return d


def covariates(d, include_own_pubs=True):
    terms = ["l_ppubs", "l_pdeg", "l_team", "share_two"]
    if include_own_pubs and d["l_pubs"].std() > 0:
        terms.insert(0, "l_pubs")
    for col in ["cs", "partner_cs"]:
        if d[f"{col}_f"].std() > 0:
            terms.append(f"{col}_f")
        if 0 < d[f"{col}_miss"].mean() < 1:
            terms.append(f"{col}_miss")
    return terms


def fit_cox(d, ref, terms):
    from statsmodels.duration.hazard_regression import PHReg
    d = d.dropna(subset=["duration", "event"] + terms).copy()
    formula = f"duration ~ C(group, Treatment(reference='{ref}')) + " + " + ".join(terms)
    mod = PHReg.from_formula(formula, data=d, status=d["event"].to_numpy(),
                             strata=d["period"].to_numpy())
    # Researcher-clustered SEs can come back as NaN when combined with
    # strata; in that case fall back to model-based SEs.
    res = None
    try:
        res = mod.fit(groups=pd.factorize(d["eid"])[0])
        if np.isnan(np.asarray(res.conf_int(), dtype=float)).any():
            res = None
    except TypeError:
        res = None
    if res is None:
        res = mod.fit()
    names = list(mod.exog_names)
    params = np.asarray(res.params)
    ci = np.asarray(res.conf_int())
    pv = np.asarray(res.pvalues)
    out = {}
    for g in GROUPS:
        keys = [i for i, n in enumerate(names) if f"[T.{g}]" in n]
        if keys:
            i = keys[0]
            out[g] = (np.exp(params[i]), np.exp(ci[i, 0]), np.exp(ci[i, 1]), pv[i])
    return out, len(d), int(d["event"].sum())


def cem_strata(d, include_own_pubs=True):
    tb = pd.cut(d["team_mean"], [0, 2.5, 3.5, 5, 8, np.inf], labels=False)
    pp = pd.cut(d["partner_pubs_t0"], [-1, 5, 15, 40, 100, np.inf], labels=False)
    pd_ = pd.cut(d["partner_deg_t0"], [-1, 2, 5, 15, 50, np.inf], labels=False)
    s = tb.astype(str) + "_" + pp.astype(str) + "_" + pd_.astype(str) + "_" + d["period"].astype(str)
    if include_own_pubs:
        op = pd.cut(d["pubs_t0"], [-1, 0, 1, 3, 6, 15, np.inf], labels=False)
        s = s + "_" + op.astype(str)
    return s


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
    ci = m.conf_int()
    out = {}
    for g in GROUPS:
        keys = [k for k in m.params.index if f"[T.{g}]" in k]
        if keys:
            k = keys[0]
            out[g] = (m.params[k], ci.loc[k, 0], ci.loc[k, 1], m.pvalues[k])
    return out, int(m.nobs), d["stratum"].nunique()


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
        raise FileNotFoundError(f"{V3_LONG} not found -- run Dyad_lifecycle_rq1_outcomes_v3.py first.")
    df = pd.read_csv(V3_LONG)
    jr = df[df["role"] == "junior"].copy()

    years = fetch_years(pd.unique(jr["eid"].dropna()))
    sv = [survival_vars(years.get(e), int(t0)) for e, t0 in zip(jr["eid"], jr["first_year"])]
    jr["at_risk"], jr["duration"], jr["event"] = zip(*sv)
    jr = prepare(jr)

    log("DIRECTION A -- retention of junior partners (landmark survival analysis)")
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
        log(f"\n2. Kaplan-Meier: share still publishing, by years since landmark (at-risk n={len(r):,})")
        for g in GROUPS:
            rg = r[r["group"] == g]
            if len(rg):
                km = km_at(rg["duration"], rg["event"], KM_POINTS)
                log(f"  {g}: n={len(rg):,}  " + "  ".join(f"{p}y: {km[p] * 100:.1f}%" for p in KM_POINTS))

        terms = covariates(r, include_own_pubs=own)
        log(f"\n3. Cox model of exit (controls: {', '.join(terms)}; strata: 5-yr period)")
        for ref in ["LS", "MR"]:
            try:
                res, n, ne = fit_cox(r, ref, terms)
                log(f"  vs {ref} (n={n:,}, exits={ne:,}): " +
                    "  ".join(f"{g}: {fmt_hr(*res[g])}" for g in GROUPS if g in res))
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
            res, n, ne = fit_cox(small, "MR", covariates(small, include_own_pubs=own))
            if "HD" in res:
                log(f"  Cox HD vs MR (n={n:,}, exits={ne:,}): {fmt_hr(*res['HD'])}")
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