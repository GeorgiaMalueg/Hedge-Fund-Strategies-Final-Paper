"""Pull every cash dividend from Massive (/stocks/v1/dividends) into data/massive/dividends.parquet."""
import time

import pandas as pd

from massive_client import ROOT, get

OUT = ROOT / "data" / "massive"
OUT.mkdir(parents=True, exist_ok=True)

rows, url = [], "/stocks/v1/dividends"
params = {"limit": 5000, "sort": "ex_dividend_date.asc"}
t, page = time.time(), 0
while url:
    status, js = get(url, params)
    if status != 200:
        raise RuntimeError(f"{status}: {js}")
    rows.extend(js.get("results") or [])
    url, params = js.get("next_url"), None
    page += 1
    if page % 20 == 0:
        print(f"page {page}: {len(rows):,} rows, last ex-date {rows[-1].get('ex_dividend_date')}", flush=True)

df = pd.DataFrame(rows)
for c in ["ex_dividend_date", "record_date", "pay_date", "declaration_date"]:
    df[c] = pd.to_datetime(df[c], errors="coerce")
df.to_parquet(OUT / "dividends.parquet", index=False)
print(f"done: {len(df):,} dividends, {df.ticker.nunique():,} tickers, {time.time() - t:.0f}s")
print(df.ex_dividend_date.dt.year.value_counts().sort_index().to_string())
