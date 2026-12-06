#!/usr/bin/env python3
"""
Paper 4a -- Stage 4: collaborative output BEFORE the collaboration began.

Why: in the career analysis, the control that closes the junior partners' gap
is each partner's corrected collaborative output at t0, the dyad's first year.
That count includes the publications of year t0 itself, and for a newcomer
these are mostly the joint publications with the partner, i.e., part of the
exposure. A reviewer may call it a post-treatment control. This script
computes the same output up to t0 - 1 (strictly before the collaboration),
for the researcher and the partner of every row of the career table, and
writes career_W_pre.csv, which Dyad_lifecycle_sq4_structure_Wcorr.py reads
for its "pre" variant.

Checks: the output recomputed at t0 must equal W_t0 of the v3 table, and the
output at t0 - 1 can never exceed it.

Inputs (found automatically; no Neo4j):
  rq1_outcomes_v3_Wcorr/rq1_outcomes_v3_long.csv, <pipeline>/dyad_events/node_index.csv,
  node_events_final
Just press Run in PyCharm (a few minutes).

Output (new folder stage4_pre_onset/ next to this script):
  stage4_pre_onset_report.txt   <- paste this into the chat
  career_W_pre.csv              (read by the sq4 script)
"""

import os

import numpy as np
import pandas as pd

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR      = os.path.join(SCRIPT_DIR, "stage4_pre_onset")

V3_DIR            = r""   # rq1_outcomes_v3_Wcorr; empty = search the project
NODE_EVENTS_FINAL = r""   # node_events_final; empty = search the project
GROUPS = ["LS", "MR", "HD"]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".idea", "dyad_events",
             "node_events", "node_events_corrected", "node_summary_corrected"}

pd.set_option("display.width", 200)
REP = []


def log(line=""):
    print(line, flush=True)
    REP.append(str(line))


def find_dir(name, configured=""):
    if configured:
        if os.path.isdir(configured):
            return configured
        raise FileNotFoundError(f"{configured} (set at the top of this script) does not exist.")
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
        return hits[0]
    if not hits:
        raise FileNotFoundError(f"No folder named {name} under {PROJECT_ROOT}; set it at the top.")
    raise FileNotFoundError(f"Several folders named {name}; set the right one at the top:\n  "
                            + "\n  ".join(hits))


def w_at(rows, nc, node_col, year_col):
    """Cumulative output of node_col up to and including year_col (0 if none)."""
    left = pd.DataFrame({"node_idx": rows[node_col].astype("int64").to_numpy(),
                         "year": rows[year_col].astype("int64").to_numpy(),
                         "row": np.arange(len(rows))})
    m = pd.merge_asof(left.sort_values("year"), nc.sort_values("year"), on="year",
                      by="node_idx", direction="backward")
    return m.sort_values("row")["cum"].fillna(0.0).to_numpy()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        v3_dir = find_dir("rq1_outcomes_v3_Wcorr", V3_DIR)
        final_dir = find_dir("node_events_final", NODE_EVENTS_FINAL)
        events_dir = os.path.join(os.path.dirname(v3_dir), "dyad_events")
        log("STAGE 4 (paper 4a) -- collaborative output before the collaboration began (t0 - 1)")
        log(f"Career table:      {v3_dir}")
        log(f"node_events_final: {final_dir}")

        long = pd.read_csv(os.path.join(v3_dir, "rq1_outcomes_v3_long.csv"),
                           usecols=["a_idx", "b_idx", "role", "eid", "group", "first_year",
                                    "acad_age_t0", "W_t0", "partner_W_t0"])
        for c in ["a_idx", "b_idx"]:
            long[c] = long[c].astype("int64")
        ni = pd.read_csv(os.path.join(events_dir, "node_index.csv"), usecols=["node_idx", "element_id"])
        eid_of = dict(zip(ni["node_idx"].astype("int64"), ni["element_id"]))
        a_is_self = long["a_idx"].map(eid_of).to_numpy() == long["eid"].to_numpy()
        long["self_idx"] = np.where(a_is_self, long["a_idx"], long["b_idx"])
        long["partner_idx"] = np.where(a_is_self, long["b_idx"], long["a_idx"])
        long["t_pre"] = long["first_year"] - 1

        nodes = pd.unique(np.concatenate([long["self_idx"].to_numpy(), long["partner_idx"].to_numpy()]))
        print("Loading node_events_final ...")
        ne = pd.read_parquet(final_dir, columns=["node_idx", "year", "contrib"])
        ne["node_idx"] = ne["node_idx"].astype("int64")
        ne["year"] = ne["year"].astype("int64")
        ne = ne[ne["node_idx"].isin(nodes)]
        nc = (ne.groupby(["node_idx", "year"], as_index=False)["contrib"].sum()
                .sort_values(["node_idx", "year"]))
        nc["cum"] = nc.groupby("node_idx")["contrib"].cumsum()
        nc = nc[["node_idx", "year", "cum"]]
        del ne

        out = long[["a_idx", "b_idx", "role"]].copy()
        out["W_pre"] = w_at(long, nc, "self_idx", "t_pre")
        out["partner_W_pre"] = w_at(long, nc, "partner_idx", "t_pre")
        chk_own = w_at(long, nc, "self_idx", "first_year")
        chk_par = w_at(long, nc, "partner_idx", "first_year")

        log("\nCHECKS")
        for name, a, b in [("own W at t0", chk_own, long["W_t0"].to_numpy()),
                           ("partner W at t0", chk_par, long["partner_W_t0"].to_numpy())]:
            rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-9)
            log(f"  recomputed {name} identical to the v3 table (rel. diff < 1e-6): {np.mean(rel < 1e-6) * 100:.1f}%")
        log(f"  output at t0 - 1 never exceeds output at t0: "
            f"{np.mean(out['W_pre'].to_numpy() <= chk_own + 1e-9) * 100:.1f}% (own), "
            f"{np.mean(out['partner_W_pre'].to_numpy() <= chk_par + 1e-9) * 100:.1f}% (partner)")

        d = long.assign(W_pre=out["W_pre"], partner_W_pre=out["partner_W_pre"],
                        share_from_t0=np.where(long["W_t0"] > 0, 1 - out["W_pre"] / long["W_t0"].where(long["W_t0"] > 0, 1), np.nan))
        log("\nOWN COLLABORATIVE OUTPUT AT t0 AND AT t0 - 1, by role and group (medians; zero = no co-authored "
            "publication before the collaboration)")
        rows = []
        for role in ["junior", "senior"]:
            for g in GROUPS:
                x = d[(d["role"] == role) & (d["group"] == g)]
                rows.append({"role": role, "group": g, "n": len(x),
                             "W_t0_p50": x["W_t0"].median(), "W_pre_p50": x["W_pre"].median(),
                             "W_pre_zero_%": (x["W_pre"] <= 1e-9).mean() * 100,
                             "share_of_W_t0_from_year_t0_p50_%": x["share_from_t0"].median() * 100,
                             "newcomers_%": (x["acad_age_t0"] == 0).mean() * 100})
        tab = pd.DataFrame(rows).set_index(["role", "group"])
        log(tab.round(2).to_string())
        tab.to_csv(os.path.join(OUT_DIR, "stage4_W_pre_summary.csv"))

        out.to_csv(os.path.join(OUT_DIR, "career_W_pre.csv"), index=False)
        log(f"\ncareer_W_pre.csv written ({len(out):,} rows) to {OUT_DIR}")
    finally:
        with open(os.path.join(OUT_DIR, "stage4_pre_onset_report.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(REP) + "\n")


if __name__ == "__main__":
    main()