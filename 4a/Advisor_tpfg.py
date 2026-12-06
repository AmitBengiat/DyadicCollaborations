#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Advisor_TPFG.py
===============
Advisor-advisee identification with the Time-constrained Probabilistic Factor
Graph (TPFG) of Wang, Han, Jia, Tang, Zhang, Yu & Guo (KDD 2010), "Mining
advisor-advisee relationships from research publication networks", applied to
the OpenAlex co-authorship network of the dyad-lifecycle paper.

Question answered: of the tau = 5 dyads (n = 188,099), how many are
advisor-advisee pairs, overall and within each lifecycle cluster (LS, MR, HD)?

The model runs on the WHOLE co-authorship network (every edge), because the
time constraints link the advisor choices of different researchers; the
results are then reported for the labelled dyads.

PIPELINE (section numbers refer to Wang et al. 2010)
  Stage 1 (Sec. 4.2)  candidate graph H'
    - Assumption 2: j can advise i only if j started publishing first
      (py1_j < py1_i). Pairs with the same first year are never candidates.
    - yearly cumulative Kulczynski and IR measures (Eqs. 1-2)
    - filtering rules R1-R4 (default R3, the paper's final choice)
    - st_ij = first joint year; ed_ij by YEAR2 (default) / YEAR1 / YEAR
    - local likelihood l_ij = mean of (kulc + IR) / 2 over [st, ed] (Eq. 3)
  Stage 2 (Sec. 4.3-4.4)  TPFG with the two-phase message passing
    - Assumption 1: once a researcher advises, s/he is no longer advised:
      ed_{j, y_j} < st_ij for every advisee i of j
    - phase 1 (advisees -> advisors) and phase 2 (advisors -> advisees);
      r_ij = normalized exp(sent_ij + recv_ij)  (Eq. 20)
  Decision (Sec. 3): j is i's advisor if j is among i's top-k candidates
    (k = 2) and r_ij > theta, theta = 3rd quartile of all r_ij (the paper's
    default without training data). Also reported: r_ij > r_i0, and the
    IndMAX baseline (local likelihood only, no network).

IMPLEMENTATION CHOICES WHERE THE PAPER IS NOT EXPLICIT (all documented in the
summary file):
  - l_i0 (likelihood of "no advisor in the data") = 1 - max_j l_ij, then all
    likelihoods of i are normalized to sum to 1, as in Fig. 3 of the paper.
  - YEAR2: the year y in [st, last joint year - 1] that maximizes
    mean(kulc over [st, y]) - mean(kulc over [y+1, last]).
  - ed_ij is forced to be > st_ij (Assumption 1 requires st < ed).
  - Phase 2 is derived from Eqs. (11)-(16); in the second term of Eq. (19)
    the local likelihood log l_xj' of the other candidate advisors is included
    (it is missing from the printed equation but present in its first term).
    On tree-shaped candidate graphs this phase is exact (tested).
  - Records in OpenAlex can miss joint publications, so n_i(<=t) is bounded
    from below by n_ij(<=t) (otherwise kulc could exceed 1).

INPUT FILES (.csv or .parquet; column names are set in COL below)
  --joint   one row per joint publication of two researchers in the network:
                i, j, year [, work_id]          (duplicates dropped by work_id)
            or one row per dyad-year:  i, j, year, n
            Must cover ALL edges of the network, not only the 188K dyads.
            'year' may also be a date; the year is extracted.
  --pubs    the researchers' own publication records:
                author_id, year [, work_id]
            or per researcher-year:  author_id, year, n
  --labels  the main tau = 5 cluster labels:
                dyad_id, cluster [, i, j]
  --dyads   (only if --labels has no i, j columns) dyad_id, i, j
            If neither is available, dyad_id is split on DYAD_SEP.
  --truth   (optional) known pairs for validation, e.g. from the Academic
            Family Tree matched to OpenAlex:  advisee, advisor

USAGE
  python Advisor_TPFG.py --joint joint.parquet --pubs pubs.parquet \
                         --labels labels.csv --out tpfg
  robustness:  --likelihood ir        (IR only; see note on circularity)
               --rules R2 R3          --ed-method YEAR1

OUTPUT (in --out)
  tpfg_summary.txt    <- paste this into the chat
  dyads_tpfg.csv      one row per labelled dyad
  candidates_tpfg.csv every candidate edge of the network (advisee, advisor,
                      st, ed, l, r, decisions) - large

REQUIREMENTS: numpy, pandas (+ pyarrow for .parquet)
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
# ---- paths: fill these in to run with the PyCharm "Run" button, no arguments ----
# (command-line arguments, if given, override them). A folder of parquet parts
# (e.g. events/dyad_events) is fine.
# Leave empty to search the project folder automatically (see find_inputs).
JOINT_PATH = r""      # folder dyad_events\dyad_events
PUBS_PATH = r""       # folder node_events_final
LABELS_PATH = r""     # dyad_cluster_assignments_min5_age15_Wcorr.csv
TRUTH_PATH = r""      # optional
OUT_DIR = "tpfg_ir"
LABELS_NAMES = ["dyad_cluster_assignments_min5_age15_Wcorr.csv",
                "dyad_cluster_assignments_min5_age15.csv"]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules"}

# Column names. The defaults match the project's event tables:
#   dyad_events: a_idx, b_idx, year, contrib   (one row per joint work)
#   node_events: node_idx, year, contrib
# joint_n is deliberately NOT 'contrib': TPFG needs raw counts of joint works,
# so with one row per work the rows are counted. pubs_n = 'contrib' sums the
# researcher's (corrected) output per year.
COL = dict(
    joint_i="a_idx", joint_j="b_idx", joint_year="year", joint_work="work_id", joint_n="n",
    pubs_author="node_idx", pubs_year="year", pubs_work="work_id", pubs_n="contrib",
    lab_dyad="dyad_id", lab_cluster="cluster", lab_i="a_idx", lab_j="b_idx",
    truth_advisee="advisee", truth_advisor="advisor",
)
DYAD_SEP = "|"
YEAR_MIN, YEAR_MAX = 1900, 2025   # publications outside this range are ignored
RULES = ("R3",)                   # paper's final choice; any of R1 R2 R3 R4
ED_METHOD = "YEAR2"               # paper's final choice; YEAR1 / YEAR2 / YEAR
LIKELIHOOD = "ir"            # paper's final choice; kulc / ir / kulc+ir
TOP_K = 2                         # P@(k, theta) with k = 2 as in Table 1
THETA_QUANTILE = 0.75             # theta = 3rd quartile of all r_ij
EARLY_START_YEARS = 2             # secondary flag: st_ij - py1_advisee <= this
EPS = 1e-6
CLUSTERS = ["LS", "MR", "HD"]
# numeric labels in dyad_cluster_assignments_*: inferred from the cluster sizes
# (152,017 / 31,572 / 4,510 = 80.8% / 16.8% / 2.4%, as in the paper)
CLUSTER_MAP = {0: "LS", 1: "MR", 2: "HD"}

KT = YEAR_MAX - YEAR_MIN + 3      # width of the year slot in sort keys
NEG = -np.inf

REPORT = []


def say(*lines):
    for line in lines:
        print(line, flush=True)
        REPORT.append(str(line))


def header(title):
    say("", "=" * 78, title, "=" * 78)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def is_parquet(path):
    path = Path(path)
    return path.is_dir() or path.suffix == ".parquet"


def columns_of(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"not found: {path}")
    if is_parquet(path):
        import pyarrow.dataset as ds
        return ds.dataset(str(path), format="parquet").schema.names
    return list(pd.read_csv(path, nrows=0).columns)


def read_table(path, cols):
    if is_parquet(path):
        return pd.read_parquet(path, columns=cols)
    return pd.read_csv(path, usecols=cols)


def to_year(s):
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    return pd.to_datetime(s, errors="coerce").dt.year


def load_events(path, c_ids, c_year, c_work, c_n):
    """Read (ids..., year) events; return per-(ids, year) counts."""
    have = columns_of(path)
    missing = [c for c in c_ids + [c_year] if c not in have]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing} (have {have})")
    extra = [c for c in (c_work, c_n) if c in have]
    df = read_table(path, c_ids + [c_year] + extra)
    df["year"] = to_year(df[c_year])
    df = df.dropna(subset=c_ids + ["year"])
    df["year"] = df["year"].astype(np.int64)
    df = df[(df.year >= YEAR_MIN) & (df.year <= YEAR_MAX)]
    mode = "work_id" if c_work in df.columns else ("n" if c_n in df.columns else "rows")
    return df, mode


def build_index(*series):
    ids = pd.unique(pd.concat([pd.Series(s, dtype=object) for s in series],
                              ignore_index=True))
    return pd.Index(ids)


# ---------------------------------------------------------------------------
# Cumulative counts lookup: value of sum_{year <= t} n for (entity, t)
# ---------------------------------------------------------------------------
class CumCounts:
    def __init__(self, ent, year, n):
        order = np.lexsort((year, ent))
        self.ent = ent[order].astype(np.int64)
        yr = year[order].astype(np.int64)
        n = n[order].astype(np.float64)
        self.key = self.ent * KT + (yr - YEAR_MIN)
        c = np.cumsum(n)
        start = np.r_[True, self.ent[1:] != self.ent[:-1]]
        base = np.where(start, c - n, np.nan)
        base = pd.Series(base).ffill().to_numpy()
        self.cum = c - base

    def __call__(self, ent, t):
        q = ent.astype(np.int64) * KT + (t.astype(np.int64) - YEAR_MIN)
        pos = np.searchsorted(self.key, q, side="right") - 1
        out = np.zeros(len(q))
        ok = pos >= 0
        ok[ok] = self.ent[pos[ok]] == ent[ok]
        out[ok] = self.cum[pos[ok]]
        return out


# ---------------------------------------------------------------------------
# Stage 1: candidate graph H'
# ---------------------------------------------------------------------------
def stage1(joint, auth_cum, py1, rules, ed_method, likelihood):
    """joint: DataFrame a, b, year, n (a < b, integer codes).
    Returns the pair table with direction, exclusion reason and, for the
    candidates, st, ed, l."""
    pairs = (joint.groupby(["a", "b"], sort=True)
                  .agg(f=("year", "min"), L=("year", "max"))
                  .reset_index())
    pa, pb = py1[pairs.a.values], py1[pairs.b.values]
    pairs["advisee"] = np.where(pa > pb, pairs.a, pairs.b)
    pairs["advisor"] = np.where(pa > pb, pairs.b, pairs.a)
    pairs["reason"] = ""
    pairs.loc[pa == pb, "reason"] = "same_first_year"
    ok = pairs.reason == ""
    if "R3" in rules:
        pairs.loc[ok & (pairs.f == pairs.L), "reason"] = "R3_one_year"
        ok = pairs.reason == ""
    if "R4" in rules:
        r4 = py1[pairs.advisor.values] + 2 > pairs.f.values
        pairs.loc[ok & r4, "reason"] = "R4"
        ok = pairs.reason == ""

    pairs["pid"] = np.arange(len(pairs))
    jp = joint.merge(pairs[["a", "b", "pid"]], on=["a", "b"], how="left")
    pair_cum = CumCounts(jp.pid.values, jp.year.values, jp.n.values)

    cand = pairs[ok]
    f = cand.f.values.astype(np.int64)
    L = cand.L.values.astype(np.int64)
    span = L - f + 1
    starts = np.cumsum(span) - span
    rows = int(span.sum())
    say(f"  yearly rows for {len(cand):,} candidate pairs: {rows:,}")
    gidx = np.repeat(np.arange(len(cand)), span)
    offs = np.arange(rows) - np.repeat(starts, span)
    t = np.repeat(f, span) + offs
    pid = cand.pid.values[gidx]
    adv = cand.advisee.values[gidx].astype(np.int64)
    sup = cand.advisor.values[gidx].astype(np.int64)

    nij = pair_cum(pid, t)
    ni = np.maximum(auth_cum(adv, t), nij)
    nj = np.maximum(auth_cum(sup, t), nij)
    kulc = nij / 2.0 * (1.0 / ni + 1.0 / nj)                     # Eq. (1)
    ir = (nj - ni) / (ni + nj - nij)                              # Eq. (2)
    del nij, ni, nj, adv, sup, pid

    last = np.r_[gidx[1:] != gidx[:-1], True]                     # last row of group
    nxt = np.r_[kulc[1:], np.nan]
    inc = (~last) & (nxt > kulc + 1e-12)
    dec = (~last) & (nxt < kulc - 1e-12)

    reason = np.array([""] * len(cand), dtype=object)
    if "R1" in rules:
        reason[np.minimum.reduceat(ir, starts) < 0] = "R1_IR_negative"
    if "R2" in rules:
        no_inc = np.maximum.reduceat(inc.astype(np.int8), starts) == 0
        reason[(reason == "") & no_inc] = "R2_no_kulc_increase"

    # ed: YEAR1 = first year after which kulc decreases (else last year)
    big = np.iinfo(np.int64).max
    first_dec = np.minimum.reduceat(np.where(dec, np.arange(rows), big), starts)
    year1 = np.where(first_dec == big, L, t[np.minimum(first_dec, rows - 1)])
    # YEAR2 = year with the largest drop of mean kulc before vs. after it
    cs = np.cumsum(kulc)
    cs_base = np.repeat(cs[starts] - kulc[starts], span)
    csg = cs - cs_base
    tot = np.repeat(np.add.reduceat(kulc, starts), span)
    cnt = offs + 1
    nn = np.repeat(span, span)
    with np.errstate(divide="ignore", invalid="ignore"):
        diff = np.where(cnt < nn, csg / cnt - (tot - csg) / (nn - cnt), -np.inf)
    best = pd.Series(diff).groupby(gidx).idxmax().to_numpy()
    year2 = t[best]
    year2 = np.where(span == 1, f, year2)
    ed = {"YEAR1": year1, "YEAR2": year2, "YEAR": np.minimum(year1, year2)}[ed_method]
    ed = np.where(L > f, np.minimum(np.maximum(ed, f + 1), L), f)

    if likelihood == "kulc":
        val = kulc
    elif likelihood == "ir":
        val = ir
    else:
        val = (kulc + ir) / 2.0                                   # Eq. (3)
    inper = t <= np.repeat(ed, span)
    lsum = np.add.reduceat(np.where(inper, val, 0.0), starts)
    lcnt = np.add.reduceat(inper.astype(np.int64), starts)
    l = np.clip(lsum / lcnt, EPS, 1.0)
    kmean = np.add.reduceat(np.where(inper, kulc, 0.0), starts) / lcnt
    imean = np.add.reduceat(np.where(inper, ir, 0.0), starts) / lcnt

    pairs.loc[cand.index, "reason"] = reason
    pairs["st"] = np.nan
    pairs["ed"] = np.nan
    pairs["l"] = np.nan
    pairs["kulc_mean"] = np.nan
    pairs["ir_mean"] = np.nan
    pairs.loc[cand.index, "st"] = f
    pairs.loc[cand.index, "ed"] = ed
    pairs.loc[cand.index, "l"] = l
    pairs.loc[cand.index, "kulc_mean"] = kmean
    pairs.loc[cand.index, "ir_mean"] = imean
    return pairs


# ---------------------------------------------------------------------------
# Stage 2: TPFG two-phase message passing
# ---------------------------------------------------------------------------
def group_runs(keys):
    """start index of every run of equal values in a sorted array"""
    if len(keys) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])


def tpfg(src, dst, st, ed, l, py1, n_auth):
    """src = advisee, dst = advisor (-1 = virtual node a0, 'no advisor').
    l must already contain one virtual edge per author.
    Returns (order, M, logl_sorted, arrays in out-order)."""
    E = len(src)
    rank = np.empty(n_auth, dtype=np.int64)
    rank[np.lexsort((np.arange(n_auth), py1))] = np.arange(n_auth)

    real = dst >= 0
    ed_sh = np.where(real, np.clip(ed - YEAR_MIN + 1, 0, KT - 1), 0).astype(np.int64)
    okey = rank[src] * KT + ed_sh
    order = np.argsort(okey, kind="stable")
    src, dst, st, ed, l = src[order], dst[order], st[order], ed[order], l[order]
    real, okey, ed_sh = real[order], okey[order], ed_sh[order]

    # normalized log local likelihood per advisee (Fig. 3)
    gstart_runs = group_runs(src)
    lsum = np.add.reduceat(l, gstart_runs)
    sizes = np.diff(np.r_[gstart_runs, E])
    logl = np.log(l) - np.log(np.repeat(lsum, sizes))

    gstart = np.full(n_auth, -1, dtype=np.int64)
    gend = np.full(n_auth, -1, dtype=np.int64)
    gstart[src[gstart_runs]] = gstart_runs
    gend[src[gstart_runs]] = gstart_runs + sizes

    # in-order of real edges: by (advisor rank, st)
    ridx = np.flatnonzero(real)
    st_sh = (st[ridx] - YEAR_MIN + 1).astype(np.int64)
    ikey_all = rank[dst[ridx]] * KT + st_sh
    io = np.argsort(ikey_all, kind="stable")
    iedges = ridx[io]                    # edge positions, sorted by (rank[dst], st)
    ikey = ikey_all[io]

    py_src = py1[src]
    py_in = py1[dst[iedges]]
    years = np.unique(py1)

    sent = np.zeros(E)
    B = np.zeros(E)
    gain = np.zeros(E)
    T1 = np.full(n_auth, NEG)
    T1dst = np.full(n_auth, -2, dtype=np.int64)
    T2 = np.full(n_auth, NEG)

    # ---------------- phase 1: youngest layer first ----------------
    for Y in years[::-1]:
        o0, o1 = np.searchsorted(py_src, Y, "left"), np.searchsorted(py_src, Y, "right")
        if o0 == o1:
            continue
        i0, i1 = np.searchsorted(py_in, Y, "left"), np.searchsorted(py_in, Y, "right")
        oi = src[o0:o1]
        S_part = np.zeros(o1 - o0)
        suffix = np.zeros(o1 - o0)
        if i1 > i0:
            ie = iedges[i0:i1]
            keys = ikey[i0:i1]
            d = dst[ie]
            runs = group_runs(d)
            Sval = np.add.reduceat(B[ie], runs)
            # map author -> S via searchsorted on the run authors
            run_auth = d[runs]
            ra_rank = rank[run_auth]
            pos = np.searchsorted(ra_rank, rank[oi])
            hit = (pos < len(ra_rank))
            hit[hit] = ra_rank[pos[hit]] == rank[oi[hit]]
            S_part[hit] = Sval[pos[hit]]
            csum = np.r_[0.0, np.cumsum(gain[ie])]
            e_ed = ed[o0:o1]
            thr = np.where(real[o0:o1],
                           np.clip(e_ed - YEAR_MIN + 2, 0, KT - 1), 0).astype(np.int64)
            base = rank[oi] * KT
            p_lo = np.searchsorted(keys, base + thr, "left")
            p_hi = np.searchsorted(keys, base + KT, "left")
            suffix = csum[p_hi] - csum[p_lo]
        sent[o0:o1] = logl[o0:o1] + S_part + suffix               # Eq. (18)

        # top-1 / top-2 of every advisee of this layer
        s = sent[o0:o1]
        so = np.lexsort((-s, rank[oi]))
        sa = oi[so]
        runs = group_runs(sa)
        auth = sa[runs]
        T1[auth] = s[so][runs]
        T1dst[auth] = dst[o0:o1][so][runs]
        sz = np.diff(np.r_[runs, len(sa)])
        two = sz >= 2
        T2[auth[two]] = s[so][runs[two] + 1]
        # Normalize each advisee's messages by their maximum. A constant per
        # advisee cancels in every advisor's ranking, but without it the values
        # grow with the number of paths in the DAG and float precision is lost
        # (all options of an author then tie at r = 1/k).
        sent[o0:o1] -= T1[oi]
        T2[auth] -= T1[auth]
        T1[auth] = 0.0
        rr = real[o0:o1]
        idx = np.arange(o0, o1)[rr]
        a_ = src[idx]
        B[idx] = np.where(T1dst[a_] == dst[idx], T2[a_], T1[a_])
        gain[idx] = np.maximum(0.0, sent[idx] - B[idx])

    # ---------------- phase 2: oldest layer first ----------------
    M = np.zeros(E)
    PM = np.full(E, NEG)
    SM = np.full(E, NEG)
    for Y in years:
        o0, o1 = np.searchsorted(py_src, Y, "left"), np.searchsorted(py_src, Y, "right")
        if o0 == o1:
            continue
        oi = src[o0:o1]
        recv = np.zeros(o1 - o0)
        rr = real[o0:o1]
        if rr.any():
            idx = np.arange(o0, o1)[rr]
            i_ = src[idx]
            x = dst[idx]
            sthr = (st[idx] - YEAR_MIN + 1).astype(np.int64)
            p = np.searchsorted(okey, rank[x] * KT + sthr, "left")
            pmax = PM[p - 1]                                      # ed_xj' < st_ix
            smax = np.where(p < gend[x], SM[np.minimum(p, E - 1)], NEG)
            term1 = pmax - T1[i_]
            Q = np.maximum(smax, pmax - gain[idx]) - B[idx]
            runs = group_runs(i_)
            SQ = np.add.reduceat(Q, runs)
            SQ_rep = np.repeat(SQ, np.diff(np.r_[runs, len(i_)]))
            recv_real = term1 + SQ_rep - Q                        # Eq. (19)
            recv[rr] = recv_real
            # virtual edge of each author with real candidates: sum of all Q
            virt_pos = np.arange(o0, o1)[~rr]
            va = src[virt_pos]
            run_auth = i_[runs]
            pos = np.searchsorted(rank[run_auth], rank[va])
            hit = pos < len(run_auth)
            hit[hit] = run_auth[pos[hit]] == va[hit]
            vr = np.zeros(len(va))
            vr[hit] = SQ[pos[hit]]
            recv[~rr] = vr
        Mo = sent[o0:o1] + recv
        mmax = pd.Series(Mo).groupby(oi).transform("max").to_numpy()
        M[o0:o1] = Mo - mmax      # same normalization in phase 2
        # prefix / suffix maxima of M within each advisee's edges (sorted by ed)
        g = pd.Series(M[o0:o1]).groupby(oi)
        PM[o0:o1] = g.cummax().to_numpy()
        SM[o0:o1] = (pd.Series(M[o0:o1][::-1]).groupby(oi[::-1]).cummax()
                     .to_numpy()[::-1])

    # normalized ranking score (Eq. 20 + normalization)
    gmax = np.maximum.reduceat(M, gstart_runs)
    ex = np.exp(M - np.repeat(gmax, sizes))
    r = ex / np.repeat(np.add.reduceat(ex, gstart_runs), sizes)
    r_ind = np.exp(logl)                                          # IndMAX
    return dict(src=src, dst=dst, st=st, ed=ed, real=real, r=r, r_ind=r_ind,
                sent=sent, M=M, gstart=gstart_runs, sizes=sizes)


def decide(res, score_key):
    """P@(k, theta) and P@(k, r_i0) decisions for the real edges."""
    src, real, r = res["src"], res["real"], res[score_key]
    r0 = np.full(src.max() + 1, np.nan)
    r0[src[~real]] = r[~real]
    ridx = np.flatnonzero(real)
    o = np.lexsort((-r[ridx], src[ridx]))
    s_sorted = src[ridx][o]
    runs = group_runs(s_sorted)
    rank_in = np.arange(len(o)) - np.repeat(runs, np.diff(np.r_[runs, len(o)]))
    rk = np.empty(len(ridx), dtype=np.int64)
    rk[o] = rank_in
    theta = float(np.quantile(r[ridx], THETA_QUANTILE)) if len(ridx) else np.nan
    rr = r[ridx]
    top = rk < TOP_K
    return dict(idx=ridx, rank=rk, theta=theta, r=rr, r0=r0[src[ridx]],
                adv_theta=top & (rr > theta), adv_r0=top & (rr > r0[src[ridx]]))


# ---------------------------------------------------------------------------
# Brute-force check on tiny tree-shaped graphs (run with --selftest)
# ---------------------------------------------------------------------------
def selftest(n_trials=200, seed=0):
    import itertools
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_trials):
        n = int(rng.integers(3, 9))
        py1 = np.sort(rng.integers(1990, 2000, n))
        src, dst, st, ed, l = [], [], [], [], []
        for i in range(n):
            older = [j for j in range(n) if py1[j] < py1[i]]
            if older and rng.random() < 0.9:
                j = int(rng.choice(older))                      # one candidate: tree
                s = int(py1[i] + rng.integers(0, 3))
                e = int(s + rng.integers(1, 6))
                src.append(i); dst.append(j); st.append(s); ed.append(e)
                l.append(float(rng.uniform(0.05, 0.95)))
        lmax = {}
        for s_, v in zip(src, l):
            lmax[s_] = max(lmax.get(s_, 0), v)
        for i in range(n):
            src.append(i); dst.append(-1); st.append(0); ed.append(-10**6)
            l.append(max(EPS, 1 - lmax.get(i, 0)) if i in lmax else 1.0)
        src, dst, st, ed, l = map(np.array, (src, dst, st, ed, l))
        res = tpfg(src, dst, st.astype(np.int64), ed.astype(np.int64),
                   l.astype(float), py1, n)
        # exact max-marginals by enumeration
        opts = {i: [k for k in range(len(src)) if src[k] == i] for i in range(n)}
        lsum = {i: sum(l[k] for k in opts[i]) for i in range(n)}
        best = {}
        for combo in itertools.product(*[opts[i] for i in range(n)]):
            okc = True
            score = 0.0
            for i, k in enumerate(combo):
                score += np.log(l[k] / lsum[i])
                j = dst[k]
                if j >= 0:
                    kj = combo[j]
                    if not (ed[kj] < st[k]):
                        okc = False
                        break
            if not okc:
                continue
            for i, k in enumerate(combo):
                best[k] = max(best.get(k, -np.inf), score)
        # compare normalized scores per advisee
        for i in range(n):
            ks = [k for k in range(len(res["src"]))
                  if res["src"][k] == i]
            pos = {}
            for k in ks:   # map sorted edges back to original edge ids
                cand = [q for q in opts[i] if dst[q] == res["dst"][k]
                        and (dst[q] >= 0 or res["dst"][k] < 0)]
                pos[k] = cand[0]
            ex = np.array([best.get(pos[k], -np.inf) for k in ks])
            ex = np.exp(ex - ex.max())
            ex /= ex.sum()
            worst = max(worst, float(np.max(np.abs(ex - res["r"][ks]))))
    print(f"selftest: max |TPFG - exact| on {n_trials} tree graphs = {worst:.2e}")
    return worst


# ---------------------------------------------------------------------------
# Locating the inputs in the project folder
# ---------------------------------------------------------------------------
def _has_parquet(d):
    try:
        return any(f.endswith(".parquet") for f in os.listdir(d))
    except OSError:
        return False


def find_inputs():
    """Search the project folder (the parent of this script's folder) for the
    dyad_events/dyad_events and node_events_final folders and the labels file."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    say(f"searching for inputs under {root} ...")
    joint, pubs, labels = [], [], {n: [] for n in LABELS_NAMES}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        base = os.path.basename(dirpath)
        parent = os.path.basename(os.path.dirname(dirpath))
        if base == "dyad_events" and parent == "dyad_events" and _has_parquet(dirpath):
            joint.append(dirpath)
        if base == "node_events_final" and _has_parquet(dirpath):
            pubs.append(dirpath)
        for n in LABELS_NAMES:
            if n in filenames:
                labels[n].append(os.path.join(dirpath, n))

    def pick(cands, what):
        if not cands:
            return None
        cands = sorted(cands, key=os.path.getmtime, reverse=True)
        say(f"  {what}: {cands[0]}")
        for c in cands[1:]:
            say(f"      (also found, not used: {c})")
        return cands[0]

    j = pick(joint, "joint  (dyad_events)")
    p = pick(pubs, "pubs   (node_events_final)")
    lab = None
    for n in LABELS_NAMES:
        lab = pick(labels[n], "labels")
        if lab:
            break
    return j, p, lab


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint", default=JOINT_PATH or None)
    ap.add_argument("--pubs", default=PUBS_PATH or None)
    ap.add_argument("--labels", default=LABELS_PATH or None)
    ap.add_argument("--dyads")
    ap.add_argument("--truth", default=TRUTH_PATH or None)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--rules", nargs="*", default=list(RULES))
    ap.add_argument("--ed-method", default=ED_METHOD, choices=["YEAR1", "YEAR2", "YEAR"])
    ap.add_argument("--likelihood", default=LIKELIHOOD, choices=["kulc", "ir", "kulc+ir"])
    ap.add_argument("--no-candidates-file", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return
    if not (a.joint and a.pubs and a.labels):
        j, p, lab = find_inputs()
        a.joint, a.pubs, a.labels = a.joint or j, a.pubs or p, a.labels or lab
        missing = [n for n, v in (("dyad_events/dyad_events", a.joint),
                                  ("node_events_final", a.pubs),
                                  ("labels file", a.labels)) if not v]
        if missing:
            raise SystemExit("Could not find: " + ", ".join(missing) +
                             ". Paste the full path(s) into JOINT_PATH / PUBS_PATH / "
                             "LABELS_PATH at the top of this file.")
    if not os.path.isabs(a.out):
        a.out = os.path.join(os.path.dirname(os.path.abspath(__file__)), a.out)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    header("TPFG advisor-advisee identification (Wang et al., KDD 2010)")
    say(f"rules = {a.rules}, ed = {a.ed_method}, likelihood = {a.likelihood}, "
        f"k = {TOP_K}, theta = quantile {THETA_QUANTILE} of r",
        f"years {YEAR_MIN}-{YEAR_MAX}")

    # ---- load ----
    joint, jmode = load_events(a.joint, [COL["joint_i"], COL["joint_j"]],
                               COL["joint_year"], COL["joint_work"], COL["joint_n"])
    pubs, pmode = load_events(a.pubs, [COL["pubs_author"]], COL["pubs_year"],
                              COL["pubs_work"], COL["pubs_n"])
    say(f"joint rows: {len(joint):,} (counted by {jmode}); "
        f"own-publication rows: {len(pubs):,} (counted by {pmode})")

    index = build_index(joint[COL["joint_i"]], joint[COL["joint_j"]],
                        pubs[COL["pubs_author"]])
    n_auth = len(index)
    ji = index.get_indexer(joint[COL["joint_i"]].astype(object))
    jj = index.get_indexer(joint[COL["joint_j"]].astype(object))
    jdf = pd.DataFrame({"a": np.minimum(ji, jj), "b": np.maximum(ji, jj),
                        "year": joint.year.values})
    if jmode == "work_id":
        jdf["w"] = joint[COL["joint_work"]].values
        jdf = jdf.drop_duplicates(["a", "b", "w"])
        jdf["n"] = 1.0
    elif jmode == "n":
        jdf["n"] = pd.to_numeric(joint[COL["joint_n"]], errors="coerce").fillna(0).values
    else:
        jdf["n"] = 1.0
    jdf = jdf[jdf.a != jdf.b]
    if jmode == "rows":
        dup = jdf.duplicated(["a", "b", "year"]).mean()
        say(f"  joint rows sharing a dyad-year with another row: {dup * 100:.1f}%")
        if dup == 0:
            say("  WARNING: every dyad-year has exactly one row, so the joint table looks",
                "  aggregated per dyad-year, not one row per work. Counting rows would then",
                "  count active years. Set COL['joint_n'] to the column holding the number",
                "  of joint works (or 'contrib' as a fallback) and run again.")
    jdf = jdf.groupby(["a", "b", "year"], as_index=False)["n"].sum()
    jdf = jdf[jdf.n > 0]
    del joint

    pa = index.get_indexer(pubs[COL["pubs_author"]].astype(object))
    pdf = pd.DataFrame({"a": pa, "year": pubs.year.values})
    if pmode == "work_id":
        pdf["w"] = pubs[COL["pubs_work"]].values
        pdf = pdf.drop_duplicates(["a", "w"])
        pdf["n"] = 1.0
    elif pmode == "n":
        pdf["n"] = pd.to_numeric(pubs[COL["pubs_n"]], errors="coerce").fillna(0).values
    else:
        pdf["n"] = 1.0
    pdf = pdf.groupby(["a", "year"], as_index=False)["n"].sum()
    del pubs

    # first publication year: own record or any joint publication
    py1 = (pd.concat([pdf[["a", "year"]],
                      jdf[["a", "year"]],
                      jdf[["b", "year"]].rename(columns={"b": "a"})])
             .groupby("a").year.min()
             .reindex(np.arange(n_auth)).fillna(YEAR_MAX).astype(np.int64).to_numpy())
    auth_cum = CumCounts(pdf.a.values, pdf.year.values, pdf.n.values)
    say(f"researchers: {n_auth:,}; co-authorship pairs: "
        f"{jdf.groupby(['a', 'b']).ngroups:,}  [{time.time() - T0:.0f}s]")

    # ---- stage 1 ----
    header("Stage 1: candidate graph")
    pairs = stage1(jdf, auth_cum, py1, set(a.rules), a.ed_method, a.likelihood)
    vc = pairs.reason.replace("", "candidate").value_counts()
    for k, v in vc.items():
        say(f"  {k:<24s} {v:>12,}  ({100 * v / len(pairs):.1f}%)")
    say(f"  [{time.time() - T0:.0f}s]")

    # ---- stage 2 ----
    header("Stage 2: TPFG")
    cand = pairs[pairs.reason == ""]
    lmax = cand.groupby("advisee").l.max()
    l0 = np.ones(n_auth)
    l0[lmax.index.values] = np.clip(1 - lmax.values, EPS, 1.0)
    src = np.r_[cand.advisee.values, np.arange(n_auth)].astype(np.int64)
    dst = np.r_[cand.advisor.values, -np.ones(n_auth)].astype(np.int64)
    st = np.r_[cand.st.values, np.zeros(n_auth)].astype(np.int64)
    ed = np.r_[cand.ed.values, np.full(n_auth, -10**6)].astype(np.int64)
    l = np.r_[cand.l.values, l0].astype(np.float64)
    res = tpfg(src, dst, st, ed, l, py1, n_auth)
    say(f"  message passing done [{time.time() - T0:.0f}s]")
    rr_ = res["r"][res["real"]]
    mid = (rr_ > 0.01) & (rr_ < 0.99)
    k_ = np.round(1 / rr_[mid])
    ties = np.mean(np.abs(rr_[mid] * k_ - 1) < 1e-9) if mid.any() else 0.0
    say(f"  numerical check: max |sent| = {np.abs(res['sent']).max():.3g}, "
        f"max |M| = {np.abs(res['M'][np.isfinite(res['M'])]).max():.3g}",
        f"    r < 0.01: {np.mean(rr_ <= 0.01) * 100:.1f}%, r > 0.99: "
        f"{np.mean(rr_ >= 0.99) * 100:.1f}%, ties at exactly 1/k "
        f"(k = 2..99) among the rest: {ties * 100:.2f}%")

    dt = decide(res, "r")
    di = decide(res, "r_ind")
    say(f"  theta (TPFG)   = {dt['theta']:.4f}",
        f"  theta (IndMAX) = {di['theta']:.4f}")
    E = pd.DataFrame({
        "advisee": res["src"][dt["idx"]], "advisor": res["dst"][dt["idx"]],
        "st": res["st"][dt["idx"]], "ed": res["ed"][dt["idx"]],
        "r": dt["r"], "r0": dt["r0"], "rank": dt["rank"],
        "adv_theta": dt["adv_theta"], "adv_r0": dt["adv_r0"],
        "r_ind": res["r_ind"][dt["idx"]],
    })
    # IndMAX decisions are computed on the same edge order
    assert np.array_equal(di["idx"], dt["idx"])
    E["ind_rank"] = di["rank"]
    E["ind_adv_theta"] = di["adv_theta"]
    E["ind_adv_r0"] = di["adv_r0"]
    E["early_start"] = (E.st - py1[E.advisee.values]) <= EARLY_START_YEARS
    E["a"] = np.minimum(E.advisee, E.advisor)
    E["b"] = np.maximum(E.advisee, E.advisor)
    # ---- optional: theta trained on known pairs (the paper's 'trained' variant) ----
    truth = None
    E["adv_trained"] = False
    theta_tr = np.nan
    if a.truth:
        tr = read_table(a.truth, [COL["truth_advisee"], COL["truth_advisor"]])
        ta = index.get_indexer(tr[COL["truth_advisee"]].astype(object))
        tb = index.get_indexer(tr[COL["truth_advisor"]].astype(object))
        truth = pd.DataFrame({"advisee": ta, "advisor": tb})
        truth = truth[(truth.advisee >= 0) & (truth.advisor >= 0)].drop_duplicates()
        tset = set(zip(truth.advisee.values, truth.advisor.values))
        Et = E[E.advisee.isin(set(truth.advisee.values))]
        if len(Et):
            y = np.array([(u, v) in tset for u, v in zip(Et.advisee.values,
                                                          Et.advisor.values)])
            top = Et["rank"].values < TOP_K
            grid = np.unique(np.quantile(Et.r.values, np.linspace(0, 0.99, 200)))
            acc = [np.mean((top & (Et.r.values > g)) == y) for g in grid]
            theta_tr = float(grid[int(np.argmax(acc))])
            E["adv_trained"] = (E["rank"] < TOP_K) & (E.r > theta_tr)
            say(f"  theta trained on {len(Et):,} candidate edges of "
                f"{Et.advisee.nunique():,} advisees with a known advisor: "
                f"{theta_tr:.4f} (accuracy {max(acc) * 100:.1f}%)")
    say(f"  candidate edges flagged, TPFG P@({TOP_K},theta): {E.adv_theta.sum():,}; "
        f"P@({TOP_K},r_i0): {E.adv_r0.sum():,}; IndMAX P@({TOP_K},theta): "
        f"{E.ind_adv_theta.sum():,}")

    # ---- labelled dyads ----
    header("Labelled dyads")
    have = columns_of(a.labels)
    say(f"labels file columns: {have}")
    lab = read_table(a.labels, [c for c in (COL["lab_dyad"], COL["lab_cluster"],
                                            COL["lab_i"], COL["lab_j"]) if c in have])
    lab = lab.rename(columns={COL["lab_dyad"]: "dyad_id", COL["lab_cluster"]: "cluster",
                              COL["lab_i"]: "i", COL["lab_j"]: "j"})
    if not {"i", "j"} <= set(lab.columns):
        if a.dyads:
            dy = read_table(a.dyads, None).rename(columns={COL["lab_dyad"]: "dyad_id",
                                                           COL["lab_i"]: "i",
                                                           COL["lab_j"]: "j"})
            lab = lab.merge(dy[["dyad_id", "i", "j"]], on="dyad_id", how="left")
        else:
            sp = lab.dyad_id.astype(str).str.split(DYAD_SEP, n=1, expand=True)
            if sp.shape[1] < 2:
                raise SystemExit("labels have no i, j; pass --dyads or set DYAD_SEP")
            lab["i"], lab["j"] = sp[0], sp[1]
    if pd.api.types.is_numeric_dtype(lab["cluster"]) and CLUSTER_MAP:
        lab["cluster"] = lab["cluster"].map(CLUSTER_MAP).fillna(lab["cluster"].astype(str))
        say(f"numeric cluster labels mapped with CLUSTER_MAP = {CLUSTER_MAP}")
    if "dyad_id" not in lab.columns:
        lab["dyad_id"] = lab.i.astype(str) + DYAD_SEP + lab.j.astype(str)
    if "cluster" not in lab.columns:
        raise SystemExit(f"labels: no '{COL['lab_cluster']}' column (have {list(lab.columns)})")
    li = index.get_indexer(lab.i.astype(object))
    lj = index.get_indexer(lab.j.astype(object))
    lab["a"] = np.minimum(li, lj)
    lab["b"] = np.maximum(li, lj)
    lab["found"] = (li >= 0) & (lj >= 0)
    say(f"labelled dyads: {len(lab):,}; both researchers found: {lab.found.sum():,}")

    D = (lab.merge(pairs[["a", "b", "reason", "advisee", "advisor", "kulc_mean",
                          "ir_mean", "l"]], on=["a", "b"], how="left")
            .merge(E.drop(columns=["advisee", "advisor"]), on=["a", "b"], how="left"))
    D["reason"] = D.reason.fillna("pair_not_in_joint_data")
    D.loc[D.reason == "", "reason"] = "candidate"
    for c in ("adv_theta", "adv_r0", "ind_adv_theta", "ind_adv_r0", "early_start",
              "adv_trained"):
        D[c] = D[c].astype("boolean").fillna(False).astype(bool)
    D["adv_theta_early"] = D.adv_theta & D.early_start
    D["advisee_id"] = np.where(D.advisee.notna(),
                               index.values[D.advisee.fillna(0).astype(np.int64)], None)
    D["advisor_id"] = np.where(D.advisor.notna(),
                               index.values[D.advisor.fillna(0).astype(np.int64)], None)

    def block(df, name):
        n = len(df)
        if n == 0:
            return
        def pc(m):
            return f"{int(m.sum()):>9,} ({100 * m.mean():5.1f}%)"
        say(f"--- {name}: n = {n:,}",
            f"  candidate after Stage 1 (direction + rules): {pc(df.reason == 'candidate')}",
            f"  TPFG   P@({TOP_K},theta)  [main]          : {pc(df.adv_theta)}",
            f"  TPFG   P@({TOP_K},theta) & early start    : {pc(df.adv_theta_early)}",
            f"  TPFG   P@({TOP_K},r_i0)                   : {pc(df.adv_r0)}",
            f"  IndMAX P@({TOP_K},theta)                  : {pc(df.ind_adv_theta)}",
            f"  IndMAX P@({TOP_K},r_i0)                   : {pc(df.ind_adv_r0)}")
        if a.truth:
            say(f"  TPFG   P@({TOP_K},theta trained)          : {pc(df.adv_trained)}")
        rr = df.r.dropna()
        if len(rr):
            say(f"  r among candidates: median {rr.median():.3f}, "
                f"Q1 {rr.quantile(.25):.3f}, Q3 {rr.quantile(.75):.3f}; "
                f"advisor ranked 1st: {int((df['rank'] == 0).sum()):,}")

    block(D, "ALL labelled dyads")
    labs = [c for c in CLUSTERS if c in set(D.cluster)]
    labs += sorted(set(D.cluster.dropna()) - set(labs), key=str)
    for c in labs:
        block(D[D.cluster == c], f"cluster {c}")

    say("", "Exclusion reasons by cluster (row %):")
    ct = pd.crosstab(D.cluster, D.reason, normalize="index") * 100
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        say(ct.round(1).to_string())

    say("", "Share flagged (TPFG main) by cluster and formation decade:")
    D["decade"] = (D.st // 10 * 10)
    dec = (D[D.reason == "candidate"].groupby(["decade", "cluster"]).adv_theta.mean()
           .unstack() * 100)
    with pd.option_context("display.width", 200):
        say(dec.round(1).to_string())

    # ---- optional validation ----
    if a.truth:
        header("Validation against known pairs (--truth)")
        tr = truth.copy()
        say("(in-sample: the same pairs were used to train theta)",
            f"truth pairs with both researchers in the network: {len(tr):,}")
        tr["a"] = np.minimum(tr.advisee, tr.advisor)
        tr["b"] = np.maximum(tr.advisee, tr.advisor)
        tv = tr.merge(pairs[["a", "b", "reason", "advisee"]].rename(
            columns={"advisee": "pred_advisee"}), on=["a", "b"], how="left")
        tv = tv.merge(E[["a", "b", "rank", "adv_theta", "adv_r0", "ind_adv_theta",
                         "adv_trained"]],
                      on=["a", "b"], how="left")
        say(f"  co-authored at least once        : {tv.reason.notna().mean() * 100:5.1f}%",
            f"  direction right (Assumption 2)   : "
            f"{(tv.pred_advisee == tv.advisee).mean() * 100:5.1f}%",
            f"  kept as candidate                : {(tv.reason == '').mean() * 100:5.1f}%",
            f"  ranked 1st among candidates      : {(tv['rank'] == 0).mean() * 100:5.1f}%",
            f"  recall TPFG P@(k,theta)          : "
            f"{tv.adv_theta.astype('boolean').fillna(False).mean() * 100:5.1f}%",
            f"  recall TPFG P@(k,r_i0)           : "
            f"{tv.adv_r0.astype('boolean').fillna(False).mean() * 100:5.1f}%",
            f"  recall TPFG P@(k,theta trained)  : "
            f"{tv.adv_trained.astype('boolean').fillna(False).mean() * 100:5.1f}%",
            f"  recall IndMAX P@(k,theta)        : "
            f"{tv.ind_adv_theta.astype('boolean').fillna(False).mean() * 100:5.1f}%")
        known = set(tr.advisee.values)
        Ek = E[E.advisee.isin(known)]
        true_set = set(zip(tr.advisee.values, tr.advisor.values))
        for col in ("adv_theta", "adv_r0", "adv_trained", "ind_adv_theta"):
            fl = Ek[Ek[col]]
            if len(fl):
                prec = np.mean([(u, v) in true_set for u, v in
                                zip(fl.advisee.values, fl.advisor.values)])
                say(f"  precision {col:<14s} (advisees with a known advisor): "
                    f"{prec * 100:5.1f}%  (n = {len(fl):,})")

    # ---- save ----
    keep = ["dyad_id", "cluster", "advisee_id", "advisor_id", "reason", "st", "ed",
            "kulc_mean", "ir_mean", "l", "r", "r0", "rank", "adv_theta",
            "adv_theta_early", "adv_r0", "adv_trained", "r_ind", "ind_adv_theta", "ind_adv_r0",
            "early_start"]
    D[keep].to_csv(out / "dyads_tpfg.csv", index=False)
    if not a.no_candidates_file:
        Eo = E.copy()
        Eo["advisee"] = index.values[Eo.advisee.values]
        Eo["advisor"] = index.values[Eo.advisor.values]
        Eo.drop(columns=["a", "b"]).to_csv(out / "candidates_tpfg.csv", index=False)
    header("Notes")
    say("l_i0 = 1 - max_j l_ij, likelihoods normalized per advisee (Fig. 3);",
        "YEAR2 = argmax_y mean(kulc[st..y]) - mean(kulc[y+1..last]); ed > st enforced;",
        "n_i(<=t) bounded below by n_ij(<=t); 'early start' = st - py1(advisee) "
        f"<= {EARLY_START_YEARS} (not part of Wang et al.).",
        f"total time {time.time() - T0:.0f}s")
    (out / "tpfg_summary.txt").write_text("\n".join(REPORT), encoding="utf-8")
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()