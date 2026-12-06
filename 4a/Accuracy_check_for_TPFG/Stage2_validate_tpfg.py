#!/usr/bin/env python3
r"""
Stage2_validate_tpfg.py
=======================
Validates the TPFG advisor-advisee identification against the known pairs
linked by Stage1_link_truth.py, overall and within each lifecycle cluster,
for every TPFG run found in the project (e.g. kulc+ir and ir only).

Nothing is re-run: the script reads the existing candidates_tpfg.csv of each
run (one row per candidate edge: advisee, advisor, r, rank, decisions).

GROUND TRUTH (MENTORSHIP, Ke et al. 2022, Table 9 of the paper)
  MentorshipType 0 research assistant, 1 graduate student, 2 postdoctoral,
  3 research scientist, 4 collaborator.
  Definitions validated:  "phd" = type 1 (main);  "phd+postdoc" = types 1, 2.
  Collaborators (4) are never treated as advisor-advisee pairs. Ambiguous
  links are dropped.

MEASURES (for the decision P@(2, theta), theta = 3rd quartile, as in the paper)
  recall     share of the known pairs that TPFG flags (same direction)
  precision  among the pairs TPFG flags for researchers whose advisor is known,
             the share that are the known advisor. Pairs flagged for researchers
             with no known advisor cannot be judged and are not counted.
  AUROC      among the candidate edges of researchers with a known advisor:
             does r rank the known advisor above the other candidates?
  Threshold trade-off: the known advisees are split in two halves; recall and
  precision on the test half for a range of thresholds (top-2 rule kept),
  and the threshold that reaches 90% recall on the training half.

OUTPUT (truth_validation/ next to this script)
  validation_report.txt   <- paste this into the chat
REQUIREMENTS: numpy, pandas (scikit-learn optional, for AUROC)
"""

import os
import re

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT_OVERRIDE = r""
PROJECT_MARKERS = ("Clastring_latest_version", "Analysis_results")
TRUTH = os.path.join(SCRIPT_DIR, "truth_linked", "truth_pairs_linked.csv")
OUT_DIR = os.path.join(SCRIPT_DIR, "truth_validation")
CLUSTER_FILE = "dyad_cluster_assignments_min5_age15_Wcorr.csv"
DEFINITIONS = {"phd": {1}, "phd+postdoc": {1, 2}}
TOP_K = 2
THETA_Q = 0.75
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules", "cache"}
REP = []
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def log(*lines):
    for line in lines:
        print(line, flush=True)
        REP.append(str(line))


def header(t):
    log("", "=" * 78, t, "=" * 78)


def project_root():
    if PROJECT_ROOT_OVERRIDE:
        return PROJECT_ROOT_OVERRIDE
    d = SCRIPT_DIR
    while True:
        if any(os.path.isdir(os.path.join(d, m)) for m in PROJECT_MARKERS):
            return d
        p = os.path.dirname(d)
        if p == d:
            return os.path.dirname(SCRIPT_DIR)
        d = p


def find_files(root, name):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if name in filenames:
            out.append(os.path.join(dirpath, name))
    return out


def run_label(cand_path):
    summ = os.path.join(os.path.dirname(cand_path), "tpfg_summary.txt")
    if not os.path.exists(summ):
        return None
    txt = open(summ, encoding="utf-8", errors="ignore").read()
    m = re.search(r"rules = (\[.*?\]), ed = (\w+), likelihood = ([\w+]+)", txt)
    return f"likelihood={m.group(3)}, rules={m.group(1)}, ed={m.group(2)}" if m else "unknown settings"


def auroc(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    if y.all() or (~y).all():
        return np.nan
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y, s))
    except ImportError:
        r = pd.Series(s).rank().to_numpy()
        n1, n0 = y.sum(), (~y).sum()
        return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pair_key(a, b):
    a = np.asarray(a, np.int64)
    b = np.asarray(b, np.int64)
    return np.minimum(a, b) * (1 << 32) + np.maximum(a, b)


def dir_key(advisee, advisor):
    return np.asarray(advisee, np.int64) * (1 << 32) + np.asarray(advisor, np.int64)


# ----------------------------------------------------------------------
def evaluate(C, T, clusters, theta, name, log=log):
    """C: candidates (advisee, advisor, r, rank); T: truth (advisee, advisor)."""
    C = C.copy()
    C["flag"] = (C["rank"] < TOP_K) & (C.r > theta)
    C["dk"] = dir_key(C.advisee, C.advisor)
    C["pk"] = pair_key(C.advisee, C.advisor)
    tk = set(dir_key(T.advisee, T.advisor))
    C["true"] = C.dk.isin(tk)
    T = T.copy()
    T["dk"] = dir_key(T.advisee, T.advisor)
    T["pk"] = pair_key(T.advisee, T.advisor)
    cd = C.sort_values("r", ascending=False).drop_duplicates("dk").set_index("dk")
    T["candidate"] = T.dk.isin(cd.index)
    T["reversed"] = (~T.candidate) & T.dk.isin(set(dir_key(C.advisor, C.advisee)))
    T["flag"] = T.dk.map(cd.flag).fillna(False).astype(bool)
    T["rank1"] = T.dk.map(cd["rank"]).eq(0)
    known = set(T.advisee)
    Ck = C[C.advisee.isin(known)]
    if clusters is not None:
        cmap = clusters.set_index("pk").cluster
        T["cluster"] = T.pk.map(cmap).fillna("not tau5")
        Ck = Ck.assign(cluster=Ck.pk.map(cmap).fillna("not tau5"))

    def block(Tsub, Csub, label):
        n = len(Tsub)
        if n == 0:
            return None
        fl = Csub[Csub.flag]
        prec = fl.true.mean() if len(fl) else np.nan
        return dict(group=label, known_pairs=n,
                    candidate_pct=100 * Tsub.candidate.mean(),
                    reversed_pct=100 * Tsub.reversed.mean(),
                    rank1_pct=100 * Tsub.rank1.mean(),
                    recall_pct=100 * Tsub.flag.mean(),
                    flagged_for_known=len(fl), precision_pct=100 * prec,
                    auroc=auroc(Csub.true, Csub.r))

    rows = [block(T, Ck, "all")]
    if clusters is not None:
        for c in ("LS", "MR", "HD", "not tau5"):
            rows.append(block(T[T.cluster == c], Ck[Ck.cluster == c], c))
    tab = pd.DataFrame([r for r in rows if r]).set_index("group")
    log(f"--- {name}: theta = {theta:.4f} (quantile {THETA_Q} of r)")
    log(tab.round(1).to_string())
    return C, T


def tradeoff(C, T, log=log, seed=0):
    """Split the known advisees in two; thresholds chosen on one half, evaluated on the other."""
    adv = np.array(sorted(set(T.advisee)))
    rng = np.random.default_rng(seed)
    train = set(rng.choice(adv, len(adv) // 2, replace=False))
    tk = set(dir_key(T.advisee, T.advisor))
    C = C[C.advisee.isin(set(adv))].copy()
    C["true"] = dir_key(C.advisee, C.advisor)
    C["true"] = C.true.isin(tk)
    C["train"] = C.advisee.isin(train)
    Ttr = T[T.advisee.isin(train)]
    Tte = T[~T.advisee.isin(train)]
    top = C[C["rank"] < TOP_K]
    rows, thr90 = [], None
    for th in np.unique(np.r_[0.0, np.quantile(C.r, np.linspace(0.05, 0.95, 19))]):
        out = {}
        for part, Tp in (("train", Ttr), ("test", Tte)):
            sel = top[(top.train == (part == "train")) & (top.r > th)]
            out[f"{part}_recall"] = 100 * sel.true.sum() / max(len(Tp), 1)
            out[f"{part}_precision"] = 100 * sel.true.mean() if len(sel) else np.nan
        rows.append(dict(theta=th, **out))
        if out["train_recall"] >= 90:
            thr90 = th
    tab = pd.DataFrame(rows)
    log("threshold trade-off (known advisees split in halves; top-2 rule kept):",
        tab.round(3).to_string(index=False))
    if thr90 is not None:
        r = tab[tab.theta == thr90].iloc[0]
        log(f"highest theta with >= 90% recall on the training half: {thr90:.4f} -> "
            f"test recall {r.test_recall:.1f}%, test precision {r.test_precision:.1f}%")
    else:
        log("no threshold reaches 90% recall on the training half (top-2 rule limits recall)")


# ----------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    root = project_root()
    header("Validation of TPFG against MENTORSHIP (Ke et al. 2022)")
    tr = pd.read_csv(TRUTH)
    tr = tr[~tr.ambiguous.astype(bool)]
    log(f"linked, unambiguous pairs: {len(tr):,}; by type:",
        tr.MentorshipType.value_counts().sort_index().to_string())

    cl_path = next(iter(find_files(root, CLUSTER_FILE)), None)
    clusters = None
    if cl_path:
        clusters = pd.read_csv(cl_path, usecols=["a_idx", "b_idx", "cluster"])
        sizes = clusters.cluster.value_counts()
        names = {sizes.index[0]: "LS", sizes.index[1]: "MR", sizes.index[2]: "HD"}
        clusters["cluster"] = clusters.cluster.map(names)
        clusters["pk"] = pair_key(clusters.a_idx, clusters.b_idx)

    runs = [(p, run_label(p)) for p in find_files(root, "candidates_tpfg.csv")]
    runs = [(p, l) for p, l in runs if l]
    log("", "TPFG runs:", *[f"  {l}   [{p}]" for p, l in runs])

    for path, label in runs:
        C = pd.read_csv(path, usecols=["advisee", "advisor", "r", "rank"])
        theta = float(np.quantile(C.r, THETA_Q))
        for dname, types in DEFINITIONS.items():
            T = tr[tr.MentorshipType.isin(types)][["advisee", "advisor"]].drop_duplicates()
            header(f"{label} | truth = {dname} ({len(T):,} pairs)")
            evaluate(C, T, clusters, theta, dname)
            tradeoff(C, T)

    log("", "Columns: candidate = the known pair is a TPFG candidate in the right direction;",
        "reversed = it is a candidate only in the opposite direction; rank1 = the known",
        "advisor is the advisee's top candidate; recall = flagged by P@(2, theta);",
        "precision = share of the pairs flagged for researchers with a known advisor that",
        "are that advisor; auroc = ranking of the known advisor among all candidates.")
    with open(os.path.join(OUT_DIR, "validation_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(REP) + "\n")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()