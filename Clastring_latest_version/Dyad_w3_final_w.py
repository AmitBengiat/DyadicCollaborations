#!/usr/bin/env python3
"""
Stage W3 -- final collaborative output W for the pipeline.

    W_final(<= t) = max( W_corrected(<= t), W_graph(<= t) )

W_graph (the in-graph fractional output used in the original pipeline) is a
LOWER BOUND on a researcher's true number of co-authored works: a researcher
cannot have fewer co-authored works than the graph already shows. Taking the
maximum
  - fixes researchers with no co-authored works in n.works (W_corrected = 0),
  - protects against researchers whose n.works is unusually incomplete,
  - guarantees r_ij = w_ij / sqrt(W_i W_j) <= 1, because W_graph >= w_ij.
Years after 2025 (future-dated records) are dropped.

W_final is written as yearly increments in the SAME format as
dyad_events/node_events (node_idx, year, contrib), so the pipeline uses it by
pointing to the new folder:

    node_events_final/part-*.parquet            (next to this script)
    w_correction/stage_w3_report.txt

Place this script in the same folder as the W1/W2 scripts. Processing is
done in chunks of node ids to keep memory low. Just press Run.
"""

import os
import time

import numpy as np
import pandas as pd

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = r"C:\Users\AMIT\PycharmProjects\DyadicCollaborations\Clastring_latest_version"
GRAPH_EVENTS = os.path.join(PIPELINE_DIR, "dyad_events", "node_events")
NODE_INDEX   = os.path.join(PIPELINE_DIR, "dyad_events", "node_index.csv")
CORR_EVENTS  = os.path.join(SCRIPT_DIR, "node_events_corrected")
CORR_SUMMARY = os.path.join(SCRIPT_DIR, "node_summary_corrected")
OUT_EVENTS   = os.path.join(SCRIPT_DIR, "node_events_final")
W_DIR        = os.path.join(SCRIPT_DIR, "w_correction")

MAX_YEAR = 2025
N_CHUNKS = 20

pd.set_option("display.width", 200)


def combine_chunk(g, c):
    """g, c: DataFrames (node_idx, year, contrib) for the same node range.
    Returns (final increments, per-node stats)."""
    g = g[g["year"] <= MAX_YEAR]
    c = c[c["year"] <= MAX_YEAR]
    ga = g.groupby(["node_idx", "year"])["contrib"].sum().rename("g")
    ca = c.groupby(["node_idx", "year"])["contrib"].sum().rename("c")
    m = pd.concat([ga, ca], axis=1).fillna(0.0).reset_index().sort_values(["node_idx", "year"])
    m["G"] = m.groupby("node_idx")["g"].cumsum()
    m["C"] = m.groupby("node_idx")["c"].cumsum()
    m["F"] = np.maximum(m["G"], m["C"])
    m["inc"] = m["F"] - m.groupby("node_idx")["F"].shift(1).fillna(0.0)
    m["binds"] = m["G"] > m["C"]
    out = m.loc[m["inc"] > 1e-9, ["node_idx", "year", "inc"]].rename(columns={"inc": "contrib"})
    last = m.groupby("node_idx").tail(1).set_index("node_idx")
    stats = pd.DataFrame({
        "W_graph": last["G"], "W_corr": last["C"], "W_final": last["F"],
        "binds_ever": m.groupby("node_idx")["binds"].any(),
        "binds_share_years": m.groupby("node_idx")["binds"].mean(),
    })
    return out, stats


def main():
    for p in (GRAPH_EVENTS, CORR_EVENTS, CORR_SUMMARY, NODE_INDEX):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found -- check PIPELINE_DIR / run W2 first.")
    os.makedirs(OUT_EVENTS, exist_ok=True)
    os.makedirs(W_DIR, exist_ok=True)

    import pyarrow as pa
    import pyarrow.parquet as pq

    max_idx = int(pd.read_csv(NODE_INDEX, usecols=["node_idx"])["node_idx"].max())
    edges = np.linspace(0, max_idx + 1, N_CHUNKS + 1).astype(int)
    all_stats = []
    t0 = time.time()
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        flt = [("node_idx", ">=", int(lo)), ("node_idx", "<", int(hi))]
        g = pd.read_parquet(GRAPH_EVENTS, columns=["node_idx", "year", "contrib"], filters=flt)
        c = pd.read_parquet(CORR_EVENTS, columns=["node_idx", "year", "contrib"], filters=flt)
        for df in (g, c):
            df["node_idx"] = df["node_idx"].astype("int64")
            df["year"] = df["year"].astype("int64")
            df["contrib"] = df["contrib"].astype("float64")
        out, stats = combine_chunk(g, c)
        table = pa.table({"node_idx": pa.array(out["node_idx"].to_numpy(), pa.int32()),
                          "year": pa.array(out["year"].to_numpy(), pa.int16()),
                          "contrib": pa.array(out["contrib"].to_numpy(), pa.float32())})
        pq.write_table(table, os.path.join(OUT_EVENTS, f"part-{k:03d}.parquet"))
        all_stats.append(stats)
        print(f"  chunk {k + 1}/{N_CHUNKS}: nodes {lo:,}-{hi:,}, rows written {len(out):,} "
              f"({(time.time() - t0) / 60:.1f} min)")

    st = pd.concat(all_stats)
    depth = pd.read_parquet(CORR_SUMMARY, columns=["node_idx", "depth"]).set_index("node_idx")["depth"]
    st = st.join(depth, how="left")
    st["depth"] = st["depth"].fillna(-1).astype(int)
    st["final_over_corr"] = st["W_final"] / st["W_corr"].where(st["W_corr"] > 0)
    rep = ["STAGE W3 -- W_final = max(W_corrected, W_graph)",
           f"Researchers: {len(st):,} (depth -1 = not in the W2 summary)"]
    t = st.groupby("depth").agg(
        n=("W_final", "size"),
        floor_binds_ever=("binds_ever", "mean"),
        mean_share_of_years_binding=("binds_share_years", "mean"),
        no_corrected_W=("W_corr", lambda x: (x <= 0).mean()),
        median_final_over_corr=("final_over_corr", "median"),
        median_W_final=("W_final", "median"))
    rep.append("\nBy BFS depth (shares are fractions of researchers):")
    rep.append(t.round(3).to_string())
    text = "\n".join(rep)
    print("\n" + text)
    with open(os.path.join(W_DIR, "stage_w3_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()