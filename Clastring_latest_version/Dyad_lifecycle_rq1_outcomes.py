#!/usr/bin/env python3
"""
RQ1 outcome analysis -- v2, with TEMPORAL SEPARATION between the exposure
(how intense the collaboration was early on) and the outcomes (what
happened to each partner afterwards).

Why a v2: in v1, the lifecycle cluster was defined from the trajectory over
dyad ages 0-15, and that trajectory is computed from the partners'
cumulative output W -- the very output that v1 then used as the outcome
over ages 0-10. A partner whose output grew quickly had a quickly growing W,
hence a falling r, hence a higher chance of being classified LS: the
outcome partly determined the cluster. v1 also selected dyads by their
number of active years over their ENTIRE history, i.e. conditioned on the
future.

v2 design
---------
Exposure window : dyad ages 0..4 (calendar years t0..t0+4)
Selection       : dyads formed 1950-2011 with >= 3 active years (years with
                  a new joint work) WITHIN the exposure window. Nothing after
                  year t0+4 is used to select or classify dyads.
Exposure        : the smoothed cumulative intensity r~(a) for a = 0..4,
                  computed exactly as in the paper (cumulative w_ij and W_i,
                  Salton normalization, exponential smoothing with
                  alpha = 0.3 initialized at the first value). Each dyad is
                  assigned to the EARLY-INTENSITY GROUP (LS / MR / HD) whose
                  mean profile over ages 0-4 in the paper's tau=5 clustering
                  is closest (Euclidean). Also computed: r~(0) and the early
                  slope r~(4) - r~(0).
Outcomes        : over the H years AFTER the exposure window,
                  i.e. years (t0+4, t0+4+H], H = 5 and 10:
                    pubs_H   works published in the window
                    indep_H  pubs_H minus the dyad's joint works in the window
                    cits_H   citations of works published in the window
                             (2025 totals -- formation year is controlled)
                    hgain_H  h-index at t0+4+H minus h-index at t0+4
                    active_H published anything in the last 3 years of the
                             window
Roles           : "senior" = more publications at t0 (ties: higher h),
                  "junior" = the other partner.
Models (per role x outcome x horizon; SEs clustered by researcher):
  M1  : outcome ~ group + own log pubs, log h, academic age at t0
        + partner's log pubs at t0 + formation year (+ square)
  M2  : M1 + standardized early slope (does trajectory SHAPE in years 0-4
        matter beyond its level?)
  CEM : coarsened exact matching -- outcome ~ group + stratum fixed
        effects, where strata = publications at t0 (8 bins) x academic age
        at t0 (6 bins) x 5-year formation period; only strata containing LS
        and at least one other group are kept. Compares like with like,
        which matters most for junior partners.
Log outcomes are reported as % differences vs LS; active_H in percentage
points.

Inputs (all already produced by the pipeline):
  dyad_events/dyad_events/, dyad_events/node_events/, dyad_events/node_index.csv
  run_min5_age15/per_age_stats_min5_age15.csv   (from tamptry.py)
Requires Neo4j to be running. Just press Run in PyCharm.

Outputs (in rq1_outcomes_v2/):
  rq1_outcomes_v2_report.txt  -- the report to send back
  rq1_outcomes_v2_long.csv    -- one row per (dyad, partner)
"""

import os
import re
import json
import time
import argparse

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
EVENTS_DIR      = os.path.join(SCRIPT_DIR, "dyad_events")
DYAD_EVENTS_DIR = os.path.join(EVENTS_DIR, "dyad_events")
NODE_EVENTS_DIR = os.path.join(EVENTS_DIR, "node_events")
NODE_INDEX_PATH = os.path.join(EVENTS_DIR, "node_index.csv")
PROFILE_RUN     = "_min5_age15"
PROFILE_PATH    = os.path.join(SCRIPT_DIR, f"run{PROFILE_RUN}", f"per_age_stats{PROFILE_RUN}.csv")
OUT_DIR         = os.path.join(SCRIPT_DIR, "rq1_outcomes_v2")

NEO4J_URI      = os.environ.get("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.environ.get("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

EXPOSURE_YEARS   = 5          # ages 0..4
MIN_EARLY_ACTIVE = 3          # active years required within the exposure window
OUTCOME_HORIZONS = [5, 10]    # years after the exposure window
ALPHA            = 0.3        # exponential smoothing, as in the paper
DATA_LAST_YEAR   = 2025
MIN_FIRST_YEAR   = 1950
RANDOM_STATE     = 42
GROUPS           = ["LS", "MR", "HD"]
PAIR             = ["a_idx", "b_idx"]

pd.set_option("display.width", 200)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-per-group", type=int, default=15_000,
                   help="Max dyads sampled per early-intensity group.")
    return p.parse_args()


def last_t0():
    return DATA_LAST_YEAR - (EXPOSURE_YEARS - 1) - max(OUTCOME_HORIZONS)


# ----------------------------------------------------------------------
# Step 1: eligible dyads (selection uses the exposure window only)
# ----------------------------------------------------------------------
def build_eligible(ev):
    ev = ev.copy()
    ev["t0"] = ev.groupby(PAIR)["year"].transform("min")
    ev = ev[(ev["t0"] >= MIN_FIRST_YEAR) & (ev["t0"] <= last_t0())]
    early = ev[ev["year"] <= ev["t0"] + EXPOSURE_YEARS - 1]
    n_act = early.groupby(PAIR)["year"].nunique().rename("early_active_years").reset_index()
    t0 = early.groupby(PAIR)["t0"].first().reset_index()
    elig = n_act[n_act["early_active_years"] >= MIN_EARLY_ACTIVE].merge(t0, on=PAIR)
    return ev, early, elig


# ----------------------------------------------------------------------
# Step 2: smoothed cumulative intensity over ages 0..4
# ----------------------------------------------------------------------
def attach_cum(skel, node_cum, node_col, out_col):
    left = skel.sort_values("year").copy()
    left["node_idx"] = left[node_col].astype("int64")
    left["year"] = left["year"].astype("int64")
    right = node_cum[["node_idx", "year", "cum"]].sort_values("year")
    m = pd.merge_asof(left, right, on="year", by="node_idx", direction="backward")
    return m.drop(columns=["node_idx"]).rename(columns={"cum": out_col})


def early_intensity(early, node_ev, elig):
    early = early.merge(elig[PAIR], on=PAIR)
    dy = (early.groupby(PAIR + ["year"], as_index=False)["contrib"].sum()
               .sort_values(PAIR + ["year"]))
    dy["w"] = dy.groupby(PAIR)["contrib"].cumsum()

    ages = np.arange(EXPOSURE_YEARS)
    skel = elig[PAIR + ["t0"]].loc[elig.index.repeat(EXPOSURE_YEARS)].reset_index(drop=True)
    skel["age"] = np.tile(ages, len(elig))
    skel["year"] = (skel["t0"] + skel["age"]).astype("int64")
    dy["year"] = dy["year"].astype("int64")
    skel = skel.merge(dy[PAIR + ["year", "w"]], on=PAIR + ["year"], how="left")
    skel = skel.sort_values(PAIR + ["age"])
    skel["w"] = skel.groupby(PAIR)["w"].ffill()

    nodes = pd.unique(pd.concat([elig["a_idx"], elig["b_idx"]]))
    ne = node_ev[node_ev["node_idx"].isin(nodes) & (node_ev["year"] <= skel["year"].max())]
    nc = (ne.groupby(["node_idx", "year"], as_index=False)["contrib"].sum()
            .sort_values(["node_idx", "year"]))
    nc["cum"] = nc.groupby("node_idx")["contrib"].cumsum()
    nc["node_idx"] = nc["node_idx"].astype("int64")
    nc["year"] = nc["year"].astype("int64")

    skel = attach_cum(skel, nc, "a_idx", "Wa")
    skel = attach_cum(skel, nc, "b_idx", "Wb")
    denom = np.sqrt(skel["Wa"].to_numpy() * skel["Wb"].to_numpy())
    skel["r"] = np.where(denom > 0, skel["w"].to_numpy() / np.where(denom > 0, denom, 1), 0.0)

    wide = skel.pivot_table(index=PAIR, columns="age", values="r").reindex(columns=ages)
    raw = wide.to_numpy()
    sm = raw.copy()
    for a in range(1, EXPOSURE_YEARS):
        sm[:, a] = ALPHA * raw[:, a] + (1 - ALPHA) * sm[:, a - 1]

    out = wide.index.to_frame(index=False)
    for a in ages:
        out[f"rs_{a}"] = sm[:, a]
    out["r0"] = sm[:, 0]
    out["slope"] = sm[:, -1] - sm[:, 0]
    return out.merge(elig, on=PAIR)


# ----------------------------------------------------------------------
# Step 3: early-intensity group = nearest paper-cluster profile (ages 0..4)
# ----------------------------------------------------------------------
def assign_groups(exp_df, profile):
    prof = (profile[profile["age"] < EXPOSURE_YEARS]
            .pivot(index="cluster", columns="age", values="mean")
            .reindex(columns=range(EXPOSURE_YEARS)))
    order = prof[0].sort_values().index.tolist()
    P = prof.loc[order].to_numpy()
    X = exp_df[[f"rs_{a}" for a in range(EXPOSURE_YEARS)]].to_numpy()
    dist = ((X[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
    exp_df = exp_df.copy()
    exp_df["group"] = np.array(GROUPS)[dist.argmin(axis=1)]
    prof_named = prof.loc[order]
    prof_named.index = [f"{g} (paper cluster {c})" for g, c in zip(GROUPS, order)]
    return exp_df, prof_named


# ----------------------------------------------------------------------
# Step 4: joint works per window
# ----------------------------------------------------------------------
def joint_counts(ev, sample):
    e = ev.merge(sample[PAIR], on=PAIR)
    end = e["t0"] + EXPOSURE_YEARS - 1
    e["joint_t0"] = (e["year"] == e["t0"]).astype(int)
    e["joint_exp"] = (e["year"] <= end).astype(int)
    cols = ["joint_t0", "joint_exp"]
    for H in OUTCOME_HORIZONS:
        e[f"joint_{H}"] = ((e["year"] > end) & (e["year"] <= end + H)).astype(int)
        cols.append(f"joint_{H}")
    return e.groupby(PAIR)[cols].sum().reset_index()


# ----------------------------------------------------------------------
# Work records (same parser as the other pipeline scripts)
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
        return [{"publication_date": f"{y}-01-01", "citations": 0} for y in dates]


def extract_year(date_str):
    if not date_str:
        return None
    m = re.match(r"(\d{4})", str(date_str))
    return int(m.group(1)) if m else None


def h_index(cits):
    if len(cits) == 0:
        return 0
    c = np.sort(np.asarray(cits))[::-1]
    return int(np.sum(c >= np.arange(1, len(c) + 1)))


def fetch_works(element_ids):
    from neo4j import GraphDatabase
    element_ids = list(element_ids)
    print(f"Fetching publication records for {len(element_ids):,} researchers ...")
    BATCH, MAX_RETRIES = 5_000, 4
    records = {}
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    for i in range(0, len(element_ids), BATCH):
        batch_ids = element_ids[i:i + BATCH]
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                batch_records = {}
                with driver.session(database=NEO4J_DATABASE) as session:
                    result = session.run(
                        "MATCH (n) WHERE elementId(n) IN $ids "
                        "RETURN elementId(n) AS element_id, n.works AS works",
                        ids=batch_ids,
                    )
                    for rec in result:
                        years, cits = [], []
                        for w in parse_works(rec["works"]):
                            if not isinstance(w, dict):
                                continue
                            y = extract_year(w.get("publication_date"))
                            if y is None:
                                continue
                            c = w.get("citations")
                            years.append(y)
                            cits.append(c if isinstance(c, (int, float)) else 0)
                        batch_records[rec["element_id"]] = (
                            np.asarray(years, dtype=np.int32),
                            np.asarray(cits, dtype=np.float64),
                        )
                records.update(batch_records)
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
    return records


def researcher_features(rec, t0):
    if rec is None:
        return None
    years, cits = rec
    if len(years) == 0:
        return None
    end_exp = t0 + EXPOSURE_YEARS - 1
    upto0 = years <= t0
    f = {
        "pubs_t0": int(upto0.sum()),
        "h_t0": h_index(cits[upto0]),
        "acad_age_t0": max(int(t0 - years.min()), 0),
        "pubs_in_t0": int((years == t0).sum()),
    }
    h_exp = h_index(cits[years <= end_exp])
    for H in OUTCOME_HORIZONS:
        win = (years > end_exp) & (years <= end_exp + H)
        f[f"pubs_{H}"] = int(win.sum())
        f[f"cits_{H}"] = float(cits[win].sum())
        f[f"hgain_{H}"] = h_index(cits[years <= end_exp + H]) - h_exp
        f[f"active_{H}"] = int(((years > end_exp + H - 3) & (years <= end_exp + H)).any())
    return f


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
GROUP_TERM = "C(group, Treatment(reference='LS'))"
CONTROLS = "l_pubs + l_h + acad_age_t0 + l_ppubs + fy_c + I(fy_c ** 2)"


def add_strata(df):
    pb = pd.cut(df["pubs_t0"], [-1, 0, 1, 3, 6, 10, 20, 50, np.inf], labels=False)
    ab = pd.cut(df["acad_age_t0"], [-1, 0, 1, 3, 7, 15, np.inf], labels=False)
    fb = (df["first_year"] // 5) * 5
    df = df.copy()
    df["stratum"] = pb.astype(str) + "_" + ab.astype(str) + "_" + fb.astype(str)
    return df


def prepare(df, outcome, log_y):
    d = df.copy()
    d["y"] = np.log1p(d[outcome].clip(lower=0)) if log_y else d[outcome]
    d["l_pubs"] = np.log1p(d["pubs_t0"])
    d["l_h"] = np.log1p(d["h_t0"])
    d["l_ppubs"] = np.log1p(d["partner_pubs_t0"])
    d["fy_c"] = d["first_year"] - 2000
    d["slope_z"] = (d["slope"] - d["slope"].mean()) / d["slope"].std()
    return d.dropna(subset=["y", "l_pubs", "l_h", "acad_age_t0", "l_ppubs", "fy_c",
                            "slope_z", "group", "eid"])


def fit(d, rhs):
    import statsmodels.formula.api as smf
    m = smf.ols("y ~ " + rhs, data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["eid"])[0]})
    ci = m.conf_int()
    out = {}
    for name in ["MR", "HD"]:
        keys = [k for k in m.params.index if f"[T.{name}]" in k]
        if keys:
            k = keys[0]
            out[name] = (m.params[k], ci.loc[k, 0], ci.loc[k, 1], m.pvalues[k])
    if "slope_z" in m.params.index:
        out["slope(1SD)"] = (m.params["slope_z"], ci.loc["slope_z", 0],
                             ci.loc["slope_z", 1], m.pvalues["slope_z"])
    return out, int(m.nobs)


def fmt_effect(b, lo, hi, p, log_y):
    if log_y:
        e, l, h = (np.exp(b) - 1) * 100, (np.exp(lo) - 1) * 100, (np.exp(hi) - 1) * 100
        return f"{e:+6.1f}% [{l:+6.1f},{h:+6.1f}] p={p:.2g}"
    return f"{b * 100:+6.1f}pp [{lo * 100:+5.1f},{hi * 100:+5.1f}] p={p:.2g}"


# ----------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, "rq1_outcomes_v2_report.txt")
    long_path = os.path.join(OUT_DIR, "rq1_outcomes_v2_long.csv")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    log("RQ1 OUTCOME ANALYSIS v2 -- temporal separation")
    log(f"Exposure: ages 0-{EXPOSURE_YEARS - 1}; selection: >= {MIN_EARLY_ACTIVE} active years "
        f"within the exposure window; formation years {MIN_FIRST_YEAR}-{last_t0()}.")
    log(f"Outcomes: {OUTCOME_HORIZONS} years after the exposure window.")

    if not os.path.exists(PROFILE_PATH):
        raise FileNotFoundError(f"{PROFILE_PATH} not found -- run tamptry.py first.")
    profile = pd.read_csv(PROFILE_PATH)

    # ---- events ----
    print("Loading dyad_events ...")
    ev = pd.read_parquet(DYAD_EVENTS_DIR, columns=["a_idx", "b_idx", "year", "contrib"])
    ev["a_idx"] = ev["a_idx"].astype("int64")
    ev["b_idx"] = ev["b_idx"].astype("int64")
    ev["year"] = ev["year"].astype("int64")
    n_all = ev[PAIR].drop_duplicates().shape[0]
    ev, early, elig = build_eligible(ev)
    log(f"\nDyads in dyad_events: {n_all:,}")
    log(f"Formed {MIN_FIRST_YEAR}-{last_t0()}: {ev[PAIR].drop_duplicates().shape[0]:,}")
    log(f"... of which >= {MIN_EARLY_ACTIVE} active years in the exposure window (eligible): {len(elig):,}")

    print("Loading node_events ...")
    node_ev = pd.read_parquet(NODE_EVENTS_DIR, columns=["node_idx", "year", "contrib"])
    node_ev["node_idx"] = node_ev["node_idx"].astype("int64")
    node_ev["year"] = node_ev["year"].astype("int64")
    print("Computing early intensity trajectories ...")
    exp_df = early_intensity(early, node_ev, elig)
    del node_ev, early

    exp_df, prof_named = assign_groups(exp_df, profile)
    log("\nReference profiles (paper tau=5 cluster means, ages 0-4):")
    log(prof_named.round(4).to_string())
    log("\nEarly-intensity groups among eligible dyads:")
    g = exp_df.groupby("group").agg(n=("r0", "size"), r0_mean=("r0", "mean"),
                                    slope_mean=("slope", "mean"))
    g["share_%"] = (g["n"] / g["n"].sum() * 100).round(1)
    log(g.reindex(GROUPS).round(4).to_string())
    log("Mean smoothed intensity by age in each group:")
    log(exp_df.groupby("group")[[f"rs_{a}" for a in range(EXPOSURE_YEARS)]]
          .mean().reindex(GROUPS).round(4).to_string())

    # ---- sample ----
    parts = []
    for grp, sub in exp_df.groupby("group"):
        n = min(len(sub), args.max_per_group)
        parts.append(sub.sample(n=n, random_state=RANDOM_STATE))
    sample = pd.concat(parts, ignore_index=True)
    sample = sample.merge(joint_counts(ev, sample), on=PAIR, how="left")
    del ev
    log("\nSampled dyads per group: " +
        ", ".join(f"{k}={v:,}" for k, v in sample["group"].value_counts().reindex(GROUPS).items()))

    node_index = pd.read_csv(NODE_INDEX_PATH)
    id_map = dict(zip(node_index["node_idx"], node_index["element_id"]))
    sample["a_eid"] = sample["a_idx"].map(id_map)
    sample["b_eid"] = sample["b_idx"].map(id_map)

    eids = pd.unique(pd.concat([sample["a_eid"], sample["b_eid"]]).dropna())
    records = fetch_works(eids)

    # ---- long table ----
    rows = []
    for d in sample.itertuples(index=False):
        t0 = int(d.t0)
        fa = researcher_features(records.get(d.a_eid), t0)
        fb = researcher_features(records.get(d.b_eid), t0)
        if fa is None or fb is None:
            continue
        a_senior = (fa["pubs_t0"], fa["h_t0"]) >= (fb["pubs_t0"], fb["h_t0"])
        for self_f, part_f, eid, senior in [(fa, fb, d.a_eid, a_senior),
                                            (fb, fa, d.b_eid, not a_senior)]:
            row = {"a_idx": d.a_idx, "b_idx": d.b_idx, "group": d.group,
                   "r0": d.r0, "slope": d.slope, "first_year": t0, "eid": eid,
                   "role": "senior" if senior else "junior",
                   "partner_pubs_t0": part_f["pubs_t0"],
                   "joint_t0": d.joint_t0, "joint_exp": d.joint_exp}
            row.update(self_f)
            for H in OUTCOME_HORIZONS:
                jH = getattr(d, f"joint_{H}")
                row[f"joint_{H}"] = jH
                row[f"indep_{H}"] = max(self_f[f"pubs_{H}"] - jH, 0)
            rows.append(row)
    df = add_strata(pd.DataFrame(rows))
    df.to_csv(long_path, index=False)
    log(f"Researcher-dyad rows with complete records: {len(df):,}")

    outcomes = []
    for H in OUTCOME_HORIZONS:
        outcomes += [(f"pubs_{H}", True), (f"indep_{H}", True), (f"cits_{H}", True),
                     (f"hgain_{H}", True), (f"active_{H}", False)]

    # ---- descriptives ----
    log("\n=== Onset standing by role and group (mean) ===")
    log(df.groupby(["role", "group"])[["pubs_t0", "h_t0", "acad_age_t0", "r0", "slope"]]
          .mean().round(3).to_string())
    log("\n=== Raw outcomes by role and group (mean / median) ===")
    for role in ["senior", "junior"]:
        tab = (df[df["role"] == role].groupby("group")[[o for o, _ in outcomes]]
               .agg(["mean", "median"]).round(2).reindex(GROUPS))
        log(f"\n-- {role} --")
        log(tab.T.to_string())

    # ---- models ----
    log("\n=== Differences relative to LS (early-intensity groups) ===")
    log("M1 : group + onset controls.   M2 : M1 + standardized early slope.")
    log("CEM: group + stratum fixed effects (pubs x academic age x 5-yr period at t0).")
    log("Log outcomes: % difference; active_H: percentage points. SEs clustered by researcher.")
    for role in ["senior", "junior"]:
        sub = df[df["role"] == role]
        log(f"\n-- {role} partners --")
        for outcome, log_y in outcomes:
            d = prepare(sub, outcome, log_y)
            specs = [("M1 ", f"{GROUP_TERM} + {CONTROLS}"),
                     ("M2 ", f"{GROUP_TERM} + {CONTROLS} + slope_z")]
            has_ls = d.groupby("stratum")["group"].apply(lambda s: (s == "LS").any())
            has_other = d.groupby("stratum")["group"].apply(lambda s: (s != "LS").any())
            keep = has_ls[has_ls & has_other].index
            d_cem = d[d["stratum"].isin(keep)]
            for name, rhs in specs + [("CEM", f"{GROUP_TERM} + C(stratum)")]:
                data = d_cem if name == "CEM" else d
                try:
                    res, n = fit(data, rhs)
                except Exception as e:
                    log(f"  {outcome:9s} {name}: failed ({type(e).__name__}: {e})")
                    continue
                txt = "  ".join(f"{k}: {fmt_effect(*res[k], log_y)}"
                                for k in ["MR", "HD", "slope(1SD)"] if k in res)
                log(f"  {outcome:9s} {name} n={n:,}  {txt}")

    # ---- sub-question check ----
    log("\n=== Junior partners' first publications ===")
    jr = df[df["role"] == "junior"]
    for grp in GROUPS:
        s = jr[jr["group"] == grp]
        if len(s) == 0:
            continue
        age0 = s["acad_age_t0"] == 0
        first_with = age0 & (s["pubs_in_t0"] <= s["joint_t0"])
        log(f"  {grp}: n={len(s):,} | median academic age = {s['acad_age_t0'].median():.0f} | "
            f"academic age 0: {age0.mean() * 100:.1f}% | "
            f"first-year works all joint with this partner: {first_with.mean() * 100:.1f}%")

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")
    print(f"Saved per-researcher table to {long_path}")


if __name__ == "__main__":
    main()