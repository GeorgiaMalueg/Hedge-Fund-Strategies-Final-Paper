"""Download CRSP daily stock returns from WRDS for Table 3 (daily Fama-MacBeth regressions).

Table 3 predicts daily returns from Jan 1963 to Dec 2016 with same-weekday and
other-weekday averages over up to 20 years, so daily data are needed from 1943.

Pulls ordinary common shares (shrcd 10/11) listed on NYSE/Amex/Nasdaq (exchcd 1/2/3)
on each day, using the CRSP name history (crsp.dsenames) for the codes in effect
that day. Columns kept: permno, date, ret (float32) - about 12 bytes per row.

Saved one file per year to data/raw/wrds/crsp_dsf/dsf_YYYY.parquet so memory use
stays small and an interrupted run can be resumed (finished years are skipped).
Delisting returns are already in data/raw/wrds/crsp_delist.parquet (monthly pull).

Run in your own terminal (WRDS password + Duo, as before):
    .venv/bin/python src/download_wrds_daily.py                 # 1943-2016
    .venv/bin/python src/download_wrds_daily.py --end 2024      # optionally extend
    .venv/bin/python src/download_wrds_daily.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_wrds import connect, table_exists  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "wrds" / "crsp_dsf"

SQL = """
select d.permno, d.date, d.ret
from crsp.dsf as d
join crsp.dsenames as n
  on d.permno = n.permno and d.date between n.namedt and coalesce(n.nameendt, '2099-12-31')
where d.date >= :lo and d.date < :hi
  and n.shrcd in (10, 11) and n.exchcd in (1, 2, 3)
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1943)
    ap.add_argument("--end", type=int, default=2016)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    years = list(range(a.start, a.end + 1))
    if a.dry_run:
        print(SQL.strip()); print("years:", years[0], "-", years[-1]); return

    OUT.mkdir(parents=True, exist_ok=True)
    todo = [y for y in years if not (OUT / f"dsf_{y}.parquet").exists()]
    print(f"{len(years) - len(todo)} of {len(years)} years already downloaded; {len(todo)} to go.")
    if not todo:
        return
    eng = connect()
    if not table_exists(eng, "crsp", "dsf") or not table_exists(eng, "crsp", "dsenames"):
        sys.exit("crsp.dsf / crsp.dsenames not found (legacy CRSP daily). Tell Claude: the CIZ daily "
                 "table (crsp.dsf_v2) would be needed instead.")
    total, t_all = 0, time.time()
    for y in todo:
        t0 = time.time()
        with eng.connect() as c:
            df = pd.read_sql(text(SQL), c, params={"lo": f"{y}-01-01", "hi": f"{y + 1}-01-01"})
        df["permno"] = df["permno"].astype("int32")
        df["date"] = pd.to_datetime(df["date"])
        df["ret"] = pd.to_numeric(df["ret"], errors="coerce").astype("float32")
        df = df.drop_duplicates(["permno", "date"]).sort_values(["date", "permno"], ignore_index=True)
        df.to_parquet(OUT / f"dsf_{y}.parquet", index=False)
        total += len(df)
        print(f"  {y}: {len(df):>10,} rows, {df['permno'].nunique():>5,} stocks, "
              f"{df['date'].nunique()} days ({time.time() - t0:.0f}s)")
    size = sum(f.stat().st_size for f in OUT.glob("dsf_*.parquet")) / 1e6
    (OUT / "manifest.json").write_text(json.dumps(
        {"years": [years[0], years[-1]], "pulled_at": pd.Timestamp.now().isoformat(timespec="seconds")}, indent=2))
    print(f"Done: {total:,} new rows in {(time.time() - t_all) / 60:.1f} min; folder size {size:,.0f} MB")


if __name__ == "__main__":
    main()
