"""Probe Massive endpoints and check the claims made in the progress update.

Saves raw responses to data/massive_probe/ and prints a summary.
"""
import json
from datetime import datetime, timezone

from massive_client import ROOT, get

OUT = ROOT / "data" / "massive_probe"
OUT.mkdir(parents=True, exist_ok=True)


def probe(name, path, params=None):
    status, js = get(path, params)
    (OUT / f"{name}.json").write_text(json.dumps(js, indent=1, default=str))
    n = len(js.get("results") or []) if isinstance(js, dict) and isinstance(js.get("results"), list) else None
    msg = js.get("error") or js.get("message") if isinstance(js, dict) else str(js)[:200]
    print(f"[{status}] {name:28s} n={n} {'' if status == 200 else msg}")
    return status, js


def ns_to_str(ns):
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


print("=== Endpoint availability ===")
# Prices: AAPL around 2020-08-07 ex-div ($0.82) and 2020-08-31 4:1 split
_, adj = probe("aggs_adjusted", "/v2/aggs/ticker/AAPL/range/1/day/2020-08-03/2020-09-04", {"adjusted": "true", "limit": 5000})
_, raw = probe("aggs_unadjusted", "/v2/aggs/ticker/AAPL/range/1/day/2020-08-03/2020-09-04", {"adjusted": "false", "limit": 5000})
_, early = probe("aggs_2003", "/v2/aggs/ticker/AAPL/range/1/day/2003-09-01/2003-09-30", {"limit": 5000})
probe("ticker_overview_2003", "/v3/reference/tickers/AAPL", {"date": "2003-09-15"})
probe("tickers_delisted", "/v3/reference/tickers", {"market": "stocks", "active": "false", "limit": 5})
_, dnew = probe("dividends_v1_KO", "/stocks/v1/dividends", {"ticker": "KO", "sort": "ex_dividend_date.asc", "limit": 50})
_, dold = probe("dividends_v3_KO", "/v3/reference/dividends", {"ticker": "KO", "order": "asc", "sort": "ex_dividend_date", "limit": 50})
probe("dividends_v1_AAPL", "/stocks/v1/dividends", {"ticker": "AAPL", "limit": 100})
probe("splits_v1_AAPL", "/stocks/v1/splits", {"ticker": "AAPL"})
_, q0 = probe("quotes_2003-09-09", "/v3/quotes/AAPL", {"timestamp": "2003-09-09", "limit": 5})
_, q1 = probe("quotes_2003-09-10", "/v3/quotes/AAPL", {"timestamp": "2003-09-10", "limit": 5, "order": "asc"})
probe("quotes_2020-08-31_close", "/v3/quotes/AAPL", {"timestamp.gte": "2020-08-31T19:55:00Z", "timestamp.lt": "2020-08-31T20:00:00Z", "limit": 5})
probe("trades_2003-09-10", "/v3/trades/AAPL", {"timestamp": "2003-09-10", "limit": 5, "order": "asc"})
probe("income_statements", "/stocks/financials/v1/income-statements", {"tickers": "AAPL", "limit": 5})
probe("earnings_benzinga", "/benzinga/v1/earnings", {"ticker": "AAPL", "limit": 5})

print("\n=== Claim 1: 'adjusted' = split-only ===")
if adj.get("results") and raw.get("results"):
    a = {datetime.fromtimestamp(b["t"] / 1000, tz=timezone.utc).date(): b["c"] for b in adj["results"]}
    u = {datetime.fromtimestamp(b["t"] / 1000, tz=timezone.utc).date(): b["c"] for b in raw["results"]}
    print(f"{'date':12s} {'adj close':>10s} {'raw close':>10s} {'raw/adj':>8s}")
    for d in sorted(a):
        if d in u:
            print(f"{str(d):12s} {a[d]:10.4f} {u[d]:10.4f} {u[d] / a[d]:8.4f}")
    print("If raw/adj is exactly 4.0 before 2020-08-31 and 1.0 after, with no step at the")
    print("2020-08-07 ex-date, adjusted prices are split-only (dividends not adjusted).")

print("\n=== Claim 2: dividend dates/frequency from 2003 ===")
for label, js in [("v1", dnew), ("v3 (deprecated)", dold)]:
    res = js.get("results") or []
    if res:
        r0 = res[0]
        print(f"{label}: earliest KO ex-date {r0.get('ex_dividend_date')}; fields: {sorted(r0)}")

print("\n=== Claim 3: tick quotes from 2003-09-10 ===")
for label, js in [("2003-09-09", q0), ("2003-09-10", q1)]:
    res = js.get("results") or []
    if res:
        r = res[0]
        print(f"{label}: first quote {ns_to_str(r['sip_timestamp'])} bid {r.get('bid_price')} ask {r.get('ask_price')}")
    else:
        print(f"{label}: no quotes")
if early.get("results"):
    d0 = datetime.fromtimestamp(early["results"][0]["t"] / 1000, tz=timezone.utc).date()
    print(f"Earliest daily bar returned for Sep 2003: {d0}")
