#!/usr/bin/env python3
"""
When were the OpenAlex topics of the researchers retrieved?

Reads researcher_stats/cache/openalex_fields.jsonl (written by stage 3 of
Researcher_descriptive_stats.py) and prints the distribution of oa_fetched_at by month:
all rows, by oa_status, and the last row of each openalex_id (the one that entered
researchers_table.parquet). Read-only: no file is changed.

Run:  python check_topics_fetch_date.py
"""

import os
import sys
import json
import datetime as dt

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
JSONL = os.path.join(HERE, "cache", "openalex_fields.jsonl")
TABLE = os.path.join(HERE, "researchers_table.parquet")
STATUSES = ["ok", "not_found", "no_topics", "error"]
pd.set_option("display.width", 200)


def by_month(s):
    m = s.dropna().dt.strftime("%Y-%m").value_counts().sort_index()
    return pd.DataFrame({"n": m, "%": (m / m.sum() * 100).round(3)})


def main():
    n_lines = n_bad = 0
    recs = []
    with open(JSONL, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            n_lines += 1
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            recs.append({"row": i, "openalex_id": r.get("openalex_id"), "oa_status": r.get("oa_status"),
                         "oa_fetched_at": r.get("oa_fetched_at")})
    D = pd.DataFrame(recs)
    raw = D["oa_fetched_at"].astype("string").str.strip()
    missing = raw.isna() | (raw == "")
    D["t"] = pd.to_datetime(raw.where(~missing), format="%Y-%m-%d %H:%M", errors="coerce")
    unparsable = int((~missing & D["t"].isna()).sum())

    print("=" * 80, "1. ROWS", "=" * 80, sep="\n")
    print(f"file: {JSONL}")
    print(f"rows (non-empty lines): {n_lines:,}")
    print(f"rows not read (broken JSON): {n_bad:,}")
    print(f"rows with oa_fetched_at missing or empty: {int(missing.sum()):,}")
    print(f"rows with oa_fetched_at present but not in the format YYYY-MM-DD HH:MM: {unparsable:,}")

    print("\n" + "=" * 80, "2. ALL ROWS BY MONTH OF oa_fetched_at", "=" * 80, sep="\n")
    print(by_month(D["t"]).to_string())

    print("\n" + "=" * 80, "3. EARLIEST AND LATEST oa_fetched_at", "=" * 80, sep="\n")
    print(f"earliest: {D['t'].min()}")
    print(f"latest:   {D['t'].max()}")

    print("\n" + "=" * 80, "4. BY oa_status", "=" * 80, sep="\n")
    others = sorted(set(D["oa_status"].dropna()) - set(STATUSES))
    for st in STATUSES + others + ([None] if D["oa_status"].isna().any() else []):
        sub = D[D["oa_status"].isna()] if st is None else D[D["oa_status"] == st]
        print(f"\noa_status = {st}: {len(sub):,} rows; oa_fetched_at missing/empty "
              f"{int(missing[sub.index].sum()):,}")
        if len(sub) and sub["t"].notna().any():
            print(by_month(sub["t"]).to_string())

    print("\n" + "=" * 80, "5. LAST ROW OF EACH openalex_id (keep='last', as in researchers_table)", "=" * 80, sep="\n")
    L = D.drop_duplicates("openalex_id", keep="last")
    print(f"distinct openalex_id: {len(L):,} (rows replaced by a later fetch: {len(D) - len(L):,})")
    print(f"last rows with oa_fetched_at missing or empty: {int(missing[L.index].sum()):,}")
    print(by_month(L["t"]).to_string())
    print(f"earliest: {L['t'].min()}  latest: {L['t'].max()}")
    print("by oa_status (last rows):")
    print(pd.crosstab(L["oa_status"].fillna("(missing)"), L["t"].dt.strftime("%Y-%m")).to_string())

    print("\n" + "=" * 80, "6. FILE MODIFICATION TIMES (local time)", "=" * 80, sep="\n")
    for p in [JSONL, TABLE]:
        if os.path.exists(p):
            print(f"{os.path.basename(p)}: {dt.datetime.fromtimestamp(os.path.getmtime(p)):%Y-%m-%d %H:%M:%S}")
        else:
            print(f"{os.path.basename(p)}: not found")

    months = sorted(L["t"].dropna().dt.to_period("M").unique())
    if months:
        names = [m.strftime("%B") for m in months]
        years = sorted({m.year for m in months})
        if len(months) == 1:
            txt = f"retrieved in {names[0]} {years[0]}"
        elif len(years) == 1:
            txt = f"retrieved in {names[0]}–{names[-1]} {years[0]}"
        else:
            txt = f"retrieved in {months[0].strftime('%B %Y')}–{months[-1].strftime('%B %Y')}"
        print("\n" + "=" * 80, f"FOR THE PAPER (last row of each researcher): {txt}", "=" * 80, sep="\n")


if __name__ == "__main__":
    main()
