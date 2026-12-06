#!/usr/bin/env python3
"""
Sub-question 4 -- follow-up checks on the corrected W, before writing.

Works on rq1_outcomes_v3_Wcorr/rq1_outcomes_v3_long.csv; no Neo4j needed.
Takes seconds. Only numpy, pandas and scipy are needed.

1. WHICH W CLOSES THE GAP? Stepwise models that add the researcher's OWN
   corrected W and the PARTNER's corrected W separately (with and without
   team size). If the partner's W closes the gap, the gap reflects
   collaboration structure; if the researcher's own W closes it, it reflects
   individual standing, measured better by W than by pubs_t0. Effect of HD:
   vs LS (all three groups, reference LS) and vs MR (common support).

2. W_t0 vs pubs_t0. W counts co-authored works only, so W_t0 <= pubs_t0
   whenever both are measured on the same set of works. Reported by
   role x group, role x decade and role x academic age: medians, the ratio
   W_t0 / pubs_t0 and the share of rows with W_t0 > pubs_t0.

3. JOINT WORK IN THE OUTCOME WINDOW (junior rows, one per dyad): the dyad's
   joint works in the H-year window by group, the share of the junior's
   works that are joint, and the effect of HD vs MR on log(1 + joint works)
   with M3 and with the structure CEM + M3. If HD juniors' extra output
   comes through the joint work, the HD effect appears here and not in
   independent output.

Output: sq4_structure_Wcorr/sq4_Wcheck_report_H10.txt
"""

import os
import argparse

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V3_LONG    = os.path.join(SCRIPT_DIR, "rq1_outcomes_v3_Wcorr", "rq1_outcomes_v3_long.csv")
OUT_DIR    = os.path.join(SCRIPT_DIR, "sq4_structure_Wcorr")

GROUPS    = ["LS", "MR", "HD"]
TEAM_BINS = [0, 2.5, 3.5, 5, 8, np.inf]
W_BINS    = [-np.inf, 2, 4, 8, 16, 32, 64, 128, np.inf]
Z         = stats.norm.ppf(0.975)

ONSET = ["l_pubs", "l_h", "acad_age_t0", "l_ppubs", "fy_c", "fy_c2"]
FIELD = ["cs_f", "partner_cs_f", "cs_miss", "partner_cs_miss"]
TEAM  = ["l_team", "share_two"]
WCOR  = ["l_W", "l_pW"]
NET   = ["l_deg", "l_pdeg"]
M3    = ONSET + TEAM + WCOR + NET + FIELD

W_STEPS = [("M1", ONSET),
           ("M1 + own W", ONSET + ["l_W"]),
           ("M1 + partner W", ONSET + ["l_pW"]),
           ("M1 + both W", ONSET + WCOR),
           ("M1 + team", ONSET + TEAM),
           ("M1 + team + own W", ONSET + TEAM + ["l_W"]),
           ("M1 + team + partner W", ONSET + TEAM + ["l_pW"]),
           ("M1 + team + both W", ONSET + TEAM + WCOR),
           ("M3 (all)", M3)]

REQUIRED = ["l_pubs", "l_h", "acad_age_t0", "l_ppubs", "fy_c", "l_team", "share_two",
            "l_deg", "l_pdeg", "l_W", "l_pW", "group", "eid"]

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--horizon", type=int, default=10, choices=[5, 10])
    return p.parse_args()


# ----------------------------------------------------------------------
# Data and estimation (identical to Dyad_lifecycle_sq4_structure_Wcorr.py)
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


def cem_pair(d, treat, ref):
    sub = d[d["group"].isin([treat, ref])]
    ct = pd.crosstab(sub["struct_stratum"], sub["group"])
    both = ct.index[(ct.get(treat, 0) > 0) & (ct.get(ref, 0) > 0)]
    return sub[sub["struct_stratum"].isin(both)]


def to_units(res, log_y):
    b, lo, hi, p = res
    if log_y:
        return (np.exp(b) - 1) * 100, (np.exp(lo) - 1) * 100, (np.exp(hi) - 1) * 100, p
    return b * 100, lo * 100, hi * 100, p


def cell(res, log_y):
    e, lo, hi, _ = to_units(res, log_y)
    return f"{e:+.1f} [{lo:+.1f},{hi:+.1f}]"


def fmt(res, log_y):
    e, lo, hi, p = to_units(res, log_y)
    return f"{e:+.1f}{'%' if log_y else 'pp'} [{lo:+.1f},{hi:+.1f}] p={p:.2g}"


# ----------------------------------------------------------------------
# Part 2 helper
# ----------------------------------------------------------------------
def w_vs_pubs_table(x, by):
    rows = []
    for keys, g in x.groupby(by, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        r = g["ratio"].dropna()
        rows.append(dict(zip(by, keys)) | {
            "n": len(g),
            "pubs_t0_p50": g["pubs_t0"].median(),
            "W_t0_p50": g["W_t0"].median(),
            "ratio_p10": r.quantile(0.1) if len(r) else np.nan,
            "ratio_p50": r.median() if len(r) else np.nan,
            "ratio_p90": r.quantile(0.9) if len(r) else np.nan,
            "W>pubs_%": (g["W_t0"] > g["pubs_t0"]).mean() * 100,
            "W>1.5pubs_%": (g["W_t0"] > 1.5 * g["pubs_t0"]).mean() * 100,
            "pubs0_%": (g["pubs_t0"] == 0).mean() * 100,
        })
    return pd.DataFrame(rows).set_index(by).round(2)


# ----------------------------------------------------------------------
def main():
    args = parse_args()
    H = args.horizon
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, f"sq4_Wcheck_report_H{H}.txt")
    rep = []

    def log(line=""):
        print(line)
        rep.append(line)

    if not os.path.exists(V3_LONG):
        raise FileNotFoundError(f"{V3_LONG} not found -- run Dyad_lifecycle_rq1_outcomes_v3_Wcorr.py first.")
    df = pd.read_csv(V3_LONG)
    outcomes = [(f"pubs_{H}", True), (f"indep_{H}", True), (f"cits_{H}", True),
                (f"hgain_{H}", True), (f"active_{H}", False)]

    log("SUB-QUESTION 4 -- follow-up checks on the corrected W")
    log(f"Input: {V3_LONG}")
    log(f"Outcome window: {H} years after the exposure window.")

    # ================= 1. own vs partner W =================
    log("\n" + "=" * 110)
    log("1. WHICH W CLOSES THE GAP?  Effect of HD, 95% CI (% for log outcomes, pp for active)")
    log("   own W = the researcher's corrected W at t0; partner W = the partner's corrected W at t0")
    log("=" * 110)
    for role in ["senior", "junior"]:
        d = prepare(df[df["role"] == role])
        for comp, ref, groups in [("HD vs LS (all groups, ref LS)", "LS", GROUPS),
                                  ("HD vs MR (common support)", "MR", ["MR", "HD"])]:
            table = pd.DataFrame(index=[k for k, _ in W_STEPS],
                                 columns=[o for o, _ in outcomes], dtype=object)
            n_used = None
            for outcome, log_y in outcomes:
                e = with_y(d[d["group"].isin(groups)], outcome, log_y)
                n_used = len(e)
                for key, terms in W_STEPS:
                    try:
                        res, _ = fit(e, ref, terms)
                        table.loc[key, outcome] = cell(res["HD"], log_y)
                    except Exception as ex:
                        table.loc[key, outcome] = f"failed ({type(ex).__name__})"
            log(f"\n{role} -- {comp}  (n={n_used:,})")
            log(table.to_string())

    # ================= 2. W_t0 vs pubs_t0 =================
    log("\n" + "=" * 110)
    log("2. W_t0 vs pubs_t0  (W counts co-authored works only, so W_t0 > pubs_t0 means the two")
    log("   measures do not count the same works)")
    log("=" * 110)
    x = df.dropna(subset=["W_t0", "pubs_t0"]).copy()
    x["decade"] = (x["first_year"] // 10) * 10
    x["ratio"] = np.where(x["pubs_t0"] > 0, x["W_t0"] / x["pubs_t0"].where(x["pubs_t0"] > 0), np.nan)
    x["acad_age_bin"] = pd.cut(x["acad_age_t0"], [-1, 0, 3, 10, np.inf],
                               labels=["0", "1-3", "4-10", "11+"]).astype(str)
    for role in ["senior", "junior"]:
        xr = x[x["role"] == role]
        rho = stats.spearmanr(xr["W_t0"], xr["pubs_t0"]).statistic
        log(f"\n{role}: Spearman correlation of W_t0 with pubs_t0 = {rho:.3f}")
    log("\nBy role x group:")
    log(w_vs_pubs_table(x, ["role", "group"]).to_string())
    log("\nBy role x decade of dyad formation:")
    log(w_vs_pubs_table(x, ["role", "decade"]).to_string())
    log("\nBy role x academic age at t0:")
    log(w_vs_pubs_table(x, ["role", "acad_age_bin"]).to_string())

    # ================= 3. joint work in the outcome window =================
    log("\n" + "=" * 110)
    log(f"3. JOINT WORK IN THE OUTCOME WINDOW (junior rows, one per dyad; joint = joint works of the dyad "
        f"in the {H}-year window)")
    log("=" * 110)
    jr = prepare(df[df["role"] == "junior"])
    jH, pH, iH = f"joint_{H}", f"pubs_{H}", f"indep_{H}"
    desc = []
    for g in GROUPS:
        s = jr[jr["group"] == g]
        has = s[pH] > 0
        desc.append({"group": g, "n": len(s),
                     "joint_exp_mean": s["joint_exp"].mean(),
                     f"{jH}_mean": s[jH].mean(), f"{jH}_p50": s[jH].median(),
                     f"{jH}>=1_%": (s[jH] >= 1).mean() * 100,
                     f"{pH}_mean": s[pH].mean(), f"{iH}_mean": s[iH].mean(),
                     "joint_share_of_pubs_%": (s.loc[has, jH] / s.loc[has, pH]).clip(upper=1).mean() * 100,
                     f"{jH}>{pH}_%": (s[jH] > s[pH]).mean() * 100})
    log(pd.DataFrame(desc).set_index("group").round(2).to_string())
    log(f"(last column: dyads whose joint works in the window exceed the junior's works counted from n.works)")

    log("\nEffect of HD vs MR (junior rows), 95% CI:")
    hm = jr[jr["group"].isin(["MR", "HD"])]
    for outcome, label in [(jH, "log(1 + joint works)"), (pH, "log(1 + all works)"),
                           (iH, "log(1 + independent works)")]:
        e = with_y(hm, outcome, True)
        res, n = fit(e, "MR", M3)
        c = cem_pair(e, "HD", "MR")
        res_c, n_c = fit(c, "MR", M3, absorb="struct_stratum")
        log(f"  {label:28s} M3: {fmt(res['HD'], True)} (n={n:,})   "
            f"CEM-struct+M3: {fmt(res_c['HD'], True)} (n={n_c:,})")
    e = hm.copy()
    e["y"] = (e[jH] >= 1).astype(float)
    res, n = fit(e, "MR", M3)
    log(f"  {'any joint work (pp)':28s} M3: {fmt(res['HD'], False)} (n={n:,})")

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep) + "\n")
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()