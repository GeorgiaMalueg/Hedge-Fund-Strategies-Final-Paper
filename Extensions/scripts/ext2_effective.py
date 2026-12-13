"""Extension 2: effective vs quoted spreads from Massive trades and NBBO quotes.

For the 300 stock-dates of the quote pilot (quote_sample.py), pull all trades and quotes from
15:30 to 16:00 ET, match each trade to the prevailing NBBO (last quote strictly before the trade),
and compute dollar-volume-weighted
  effective half-spread = |price - mid| / mid
  quoted half-spread    = (ask - bid) / 2 / mid   (at the same trade times)
Output: data/massive/effective_sample.parquet
"""
import time

import numpy as np
import pandas as pd

from massive_client import ROOT, get

OUT = ROOT / "data" / "massive"
MAX_PAGES = 20


def pull(kind, ticker, start, end):
    url, params, rows = f"/v3/{kind}/{ticker}", {
        "timestamp.gte": start, "timestamp.lt": end, "order": "asc", "sort": "timestamp", "limit": 50000}, []
    for _ in range(MAX_PAGES):
        status, js = get(url, params)
        if status != 200 or not isinstance(js, dict):
            break
        rows.extend(js.get("results") or [])
        url, params = js.get("next_url"), None
        if not url:
            break
    return pd.DataFrame(rows)


def ts(date, hhmm):
    return pd.Timestamp(f"{date.date()} {hhmm}", tz="America/New_York").tz_convert("UTC").isoformat().replace("+00:00", "Z")


qs = pd.read_parquet(OUT / "quote_sample.parquet")[["permno", "date", "q", "mticker", "c_spread"]]
out, t0 = [], time.time()
for r in qs.itertuples():
    rec = dict(permno=r.permno, date=r.date, q=r.q, mticker=r.mticker, n_trades=0)
    a, b = ts(r.date, "15:30"), ts(r.date, "16:00")
    tr, qu = pull("trades", r.mticker, a, b), pull("quotes", r.mticker, a, b)
    if len(tr) and len(qu):
        qu = qu[(qu.bid_price > 0) & (qu.ask_price > qu.bid_price)][["sip_timestamp", "bid_price", "ask_price"]]
        tr = tr[(tr.price > 0) & (tr["size"] > 0)][["sip_timestamp", "price", "size"]]
        m = pd.merge_asof(tr.sort_values("sip_timestamp"), qu.sort_values("sip_timestamp"),
                          on="sip_timestamp", allow_exact_matches=False).dropna()
        if len(m):
            mid = (m.bid_price + m.ask_price) / 2
            m["eff"] = (m.price - mid).abs() / mid
            m["quo"] = (m.ask_price - m.bid_price) / 2 / mid
            m = m[m.eff < 0.1]  # drop prints far from the quote (errors, late reports)
            dv = m.price * m["size"]
            rec.update(n_trades=len(m), dollar_vol=dv.sum(),
                       eff_hs=np.average(m.eff, weights=dv), quo_hs=np.average(m.quo, weights=dv),
                       inside=(m.eff < m.quo - 1e-9).mean())
    out.append(rec)
res = pd.DataFrame(out)
res["ratio"] = res.eff_hs / res.quo_hs
res.to_parquet(OUT / "effective_sample.parquet", index=False)
print(f"{len(res)} stock-dates in {time.time() - t0:.0f}s; with trades: {(res.n_trades > 0).mean():.0%}")
print("\nMedian effective / quoted half-spread by year x NYSE size quintile:")
print(res.groupby([res.date.dt.year, "q"]).ratio.median().unstack().round(2).to_string())
print("\nBy size quintile, all years:")
print(res.groupby("q")[["ratio", "inside"]].median().round(2).to_string())
