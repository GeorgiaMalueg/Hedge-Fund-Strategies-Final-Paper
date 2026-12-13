"""Pilot: month-end closing bid-ask spreads from Massive NBBO quotes for a size-stratified sample.

For each sample month-end, draw 10 stocks per NYSE size quintile, request all NBBO quotes
15:55-16:00 ET, and compare with CRSP's closing bid/ask (dsf) on the same day.
Output: data/massive/quote_sample.parquet
"""
import time

import numpy as np
import pandas as pd

from massive_client import ROOT, get
from ticker_match import load_names

CRSP = ROOT / "data" / "crsp"
OUT = ROOT / "data" / "massive"
YEARS = [2004, 2008, 2012, 2016, 2020, 2024]
PER_QUINTILE = 10
rng = np.random.default_rng(572)

msf = pd.read_parquet(CRSP / "msf.parquet")
msf["date"] = pd.to_datetime(msf.date)
msf["me"] = msf.prc.abs() * msf.shrout
names = load_names()

sample = []
for y in YEARS:
    mm = msf[(msf.date.dt.year == y) & (msf.date.dt.month == 12)].dropna(subset=["me"])
    d = mm.date.max()
    bps = mm.loc[mm.exchcd == 1, "me"].quantile([.2, .4, .6, .8]).values
    mm = mm.assign(q=np.searchsorted(bps, mm.me) + 1)
    for q, g in mm.groupby("q"):
        sample.append(g.sample(min(PER_QUINTILE, len(g)), random_state=rng.integers(1e9)))
sample = pd.concat(sample)[["permno", "date", "q", "me", "prc", "exchcd"]]

# Massive ticker as of the date (CRSP ticker + class)
nm = sample.merge(names, on="permno")
nm = nm[(nm.date >= nm.namedt) & (nm.date <= nm.nameenddt)].drop_duplicates(["permno", "date"])
# CRSP gives a class letter even to single-class firms; Massive only suffixes when several classes trade
live = names.merge(nm[["ticker", "date"]].drop_duplicates(), on="ticker")
live = live[(live.date >= live.namedt) & (live.date <= live.nameenddt)]
n_cls = live.groupby(["ticker", "date"]).permno.nunique().rename("n_cls").reset_index()
nm = nm.merge(n_cls, on=["ticker", "date"], how="left")
nm["mticker"] = nm.ticker + np.where((nm.shrcls != "") & (nm.n_cls > 1), "." + nm.shrcls, "")
sample = sample.merge(nm[["permno", "date", "mticker"]], on=["permno", "date"], how="left")

rows = []
t0 = time.time()
for r in sample.itertuples():
    rec = dict(permno=r.permno, date=r.date, q=r.q, mticker=r.mticker, n_quotes=0)
    if isinstance(r.mticker, str):
        # Prevailing NBBO at the close = last valid quote before 16:00 ET, whenever it was posted.
        # Pull the last 30 minutes (newest first); if empty, fall back to the whole session.
        def ts(hhmm):
            return pd.Timestamp(f"{r.date.date()} {hhmm}", tz="America/New_York") \
                .tz_convert("UTC").isoformat().replace("+00:00", "Z")
        t = time.time()
        for frm in ("15:30", "09:30"):
            status, js = get(f"/v3/quotes/{r.mticker}", {
                "timestamp.gte": ts(frm), "timestamp.lt": ts("16:00"),
                "order": "desc", "sort": "timestamp", "limit": 50000})
            qt = pd.DataFrame(js.get("results") or [] if isinstance(js, dict) else [])
            if len(qt):
                qt = qt[(qt.bid_price > 0) & (qt.ask_price > qt.bid_price)]
            if len(qt):
                break
        rec.update(status=status, secs=time.time() - t)
        if len(qt):
            mid = (qt.bid_price + qt.ask_price) / 2
            rs = (qt.ask_price - qt.bid_price) / mid
            last = qt.iloc[0]  # newest first
            mins = (pd.Timestamp(ts("16:00")).value - last.sip_timestamp) / 6e10
            rec.update(n_quotes=len(qt), window=frm, truncated=bool(js.get("next_url")),
                       m_bid=last.bid_price, m_ask=last.ask_price, mins_before_close=mins,
                       m_spread_last=rs.iloc[0], m_spread_median=rs.median())
    rows.append(rec)
print(f"{len(rows)} requests in {time.time() - t0:.0f}s")

res = pd.DataFrame(rows)
# CRSP closing bid/ask on the same day
dsf = pd.concat(pd.read_parquet(CRSP / "dsf" / f"dsf_{y}.parquet") for y in YEARS)
dsf["date"] = pd.to_datetime(dsf.date)
res = res.merge(dsf[["permno", "date", "bid", "ask", "prc"]], on=["permno", "date"], how="left")
ok = (res.bid > 0) & (res.ask > res.bid)
res["c_spread"] = np.where(ok, (res.ask - res.bid) / ((res.ask + res.bid) / 2), np.nan)
res.to_parquet(OUT / "quote_sample.parquet", index=False)

print(f"\nGot quotes for {(res.n_quotes > 0).mean():.0%} of {len(res)} stock-dates "
      f"(no ticker: {res.mticker.isna().sum()}, truncated pages: {int(res.get('truncated', pd.Series()).fillna(False).sum())})")
print("\nMedian relative quoted spread (%), by year and NYSE size quintile (1 = small):")
both = res.dropna(subset=["m_spread_last", "c_spread"])
tab = both.groupby([both.date.dt.year, "q"])[["m_spread_last", "c_spread"]].median().mul(100).round(2)
print(tab.unstack("q").to_string())
print(f"\nMassive last-quote vs CRSP closing spread: corr {both.m_spread_last.corr(both.c_spread):.2f}, "
      f"bid equal within 1c: {((both.m_bid - both.bid).abs() <= 0.01).mean():.0%}")
print(f"Mean request time {res.secs.mean():.1f}s")

# Quote density and agreement by exchange (to spot thin early NYSE data)
ex = msf[["permno", "date", "exchcd"]].assign(ym=msf.date.dt.to_period("M"))
both = both.assign(ym=both.date.dt.to_period("M")).merge(ex[["permno", "ym", "exchcd"]], on=["permno", "ym"], how="left")
both["ex"] = both.exchcd.map({1: "NYSE", 2: "AMEX", 3: "Nasdaq"})
both["ratio"] = both.m_spread_last / both.c_spread
print("\nMedian Massive/CRSP spread ratio, by year x exchange:")
print(both.groupby([both.date.dt.year, "ex"]).ratio.median().unstack().round(2).to_string())
print("\nMedian minutes between last quote and the close, by year x exchange:")
print(both.groupby([both.date.dt.year, "ex"]).mins_before_close.median().unstack().round(2).to_string())
