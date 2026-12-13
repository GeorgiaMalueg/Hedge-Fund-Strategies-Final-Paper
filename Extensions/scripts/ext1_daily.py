"""Extension 1 (daily): timing of returns around dividends, 2003-2024.

Daily abnormal return = CRSP total return (RET, includes the dividend, so the mechanical
ex-day price drop is offset) minus a matched benchmark: the equal-weighted return that day of
dividend payers in the same dividend-yield tercile x size half (formed monthly). This removes
group-level drifts (e.g. low-yield payers beating the market in 2003-2024) without a look-back bias.
Event groups use the same monthly DY terciles.

Events: regular quarterly cash dividends (DISTCD 12 3 x) of common stocks with ex-dates
2003-02 .. 2024-09. Paths in trading days relative to the ex-date (-20..+60) and pay date (-20..+40).

Windows (trading days):
  pre_ex      [-5, -1] before ex           dividend-capture / dividend-seeking buying
  ex_day      [0]
  ex_to_pay   [+1, pay-1]
  post_pay    [pay, pay+5]                 reinvestment of the cash
  later       [pay+6, ex+60]               reversal?
  placebo     [-25, -21] and [pay+16, pay+20]: same-length windows away from the dividend flows (Section 1.7)
t-statistics: average across events within each calendar month, then time-series t across months.

Outputs: data/results/ext1/car_ex.parquet, car_pay.parquet, windows.parquet, events_daily.parquet
"""
import time

import numpy as np
import pandas as pd

from massive_client import ROOT

CRSP = ROOT / "data" / "crsp"
OUT = ROOT / "data" / "results" / "ext1"
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


d = pd.concat([pd.read_parquet(f, columns=["permno", "date", "ret", "prc", "shrout"])
               for f in sorted((CRSP / "dsf").glob("dsf_*.parquet"))], ignore_index=True)
d["date"] = pd.to_datetime(d.date)
d = d.sort_values(["permno", "date"]).drop_duplicates(["permno", "date"]).reset_index(drop=True)
d["me"] = (d.prc.abs() * d.shrout).astype("float64")
same = d.permno.values[1:] == d.permno.values[:-1]
me_lag = np.r_[np.nan, np.where(same, d.me.values[:-1], np.nan)]
d["me_lag"] = me_lag
w = d.dropna(subset=["ret", "me_lag"])
mkt = (w.ret * w.me_lag).groupby(w.date).sum() / w.me_lag.groupby(w.date).sum()
d["ar_mkt"] = (d.ret - d.date.map(mkt)).astype("float32")

# Matched benchmark: each month, payers are split into DY terciles x size halves (NYSE median ME);
# benchmark = equal-weighted mean return that day of payers in the same cell (non-payers: own cell).
P = pd.read_parquet(OUT / "panel.parquet", columns=["permno", "month", "payer", "dy", "me_lag", "exch_lag"])
P = P[P.month >= pd.Period("2002-12", "M")].copy()
P["size"] = np.where(P.me_lag > P.groupby("month").me_lag.transform(
    lambda s: s[P.loc[s.index, "exch_lag"] == 1].median()), "B", "S")
pay = P.payer == 1
P["dyt"] = "Non"
P.loc[pay, "dyt"] = P[pay].groupby("month").dy.transform(
    lambda s: pd.qcut(s.rank(method="first"), 3, labels=["Low", "Mid", "High"])).astype(str)
P["cell"] = P.dyt + "-" + P["size"]
d["month"] = d.date.dt.to_period("M")
d = d.merge(P[["permno", "month", "cell", "dyt"]], on=["permno", "month"], how="left")
bench = d.dropna(subset=["cell", "ret"]).groupby(["date", "cell"]).ret.mean().rename("bench")
d = d.join(bench, on=["date", "cell"])
d["ar"] = (d.ret - d.bench).astype("float32")
d = d.sort_values(["permno", "date"]).reset_index(drop=True)
log(f"daily panel {len(d):,} rows; matched benchmark covers {d.bench.notna().mean():.0%} of stock-days")

# event dates -> row positions
md = pd.read_parquet(CRSP / "msedist.parquet", columns=["permno", "distcd", "divamt", "exdt", "paydt", "dclrdt"])
for c in ["exdt", "paydt", "dclrdt"]:
    md[c] = pd.to_datetime(md[c])
ev = md[(md.distcd // 10 == 123) & (md.divamt > 0) & md.exdt.between("2003-02-01", "2024-09-30")]
ev = ev[ev.permno.isin(set(d.permno.unique()))].drop_duplicates(["permno", "exdt"]).reset_index(drop=True)

day = (d.date.values.astype("datetime64[D]").astype(np.int64))
key = d.permno.values.astype(np.int64) * 100000 + day


def pos(dates):
    k = ev.permno.values.astype(np.int64) * 100000 + dates.values.astype("datetime64[D]").astype(np.int64)
    i = np.searchsorted(key, k)  # first trading day on/after the date
    ok = (i < len(key)) & (np.r_[d.permno.values, -1][np.minimum(i, len(key))] == ev.permno.values) & dates.notna().values
    return np.where(ok, i, -1)


ev["i_ex"], ev["i_pay"] = pos(ev.exdt), pos(ev.paydt)
ev = ev[ev.i_ex >= 0].reset_index(drop=True)
# dividend yield at the event: amount / price the day before ex
prev_prc = np.abs(d.prc.values[np.maximum(ev.i_ex.values - 1, 0)])
ev["dy_event"] = ev.divamt / np.where(prev_prc > 0, prev_prc, np.nan)
ev["pay_lag"] = np.where(ev.i_pay >= 0, ev.i_pay - ev.i_ex, np.nan)
ev["month"] = ev.exdt.dt.to_period("M")
ev["dy_tercile"] = d.dyt.values[ev.i_ex.values]
ev.loc[~ev.dy_tercile.isin(["Low", "Mid", "High"]), "dy_tercile"] = np.nan  # e.g. first dividend: not yet a payer
log(f"events: {len(ev):,}; median pay lag {ev.pay_lag.median():.0f} trading days")

AR, PERM = d.ar.values, d.permno.values


def path(anchor, lo, hi):
    ks = np.arange(lo, hi + 1)
    idx = anchor[:, None] + ks[None, :]
    ok = (anchor[:, None] >= 0) & (idx >= 0) & (idx < len(AR))
    idx_c = np.clip(idx, 0, len(AR) - 1)
    ok &= PERM[idx_c] == ev.permno.values[:, None]
    M = np.where(ok, AR[idx_c], np.nan)
    return ks, M


def summarize(ks, M, groups):
    rows = []
    for gname, mask in groups.items():
        sub = pd.DataFrame(M[mask], columns=ks)
        sub["month"] = ev.month.values[mask]
        bym = sub.groupby("month").mean()  # calendar-month averages
        car = bym.fillna(0).cumsum(axis=1)  # CAR path per month
        for k in ks:
            s, c = bym[k].dropna(), car[k]
            rows.append(dict(group=gname, k=k, ar=s.mean(), ar_t=s.mean() / s.std() * np.sqrt(len(s)),
                             car=c.mean(), car_t=c.mean() / c.std() * np.sqrt(len(c))))
    return pd.DataFrame(rows)


groups = {"All": np.ones(len(ev), bool)}
for t in ["Low", "Mid", "High"]:
    groups[f"DY {t}"] = (ev.dy_tercile == t).values

ks, Mex = path(ev.i_ex.values, -20, 60)
summarize(ks, Mex, groups).to_parquet(OUT / "car_ex.parquet", index=False)
kp, Mpay = path(ev.i_pay.values, -20, 40)
summarize(kp, Mpay, groups).to_parquet(OUT / "car_pay.parquet", index=False)
log("event paths done")

# per-event window sums
col = {k: j for j, k in enumerate(ks)}
win = pd.DataFrame({
    "pre_ex": np.nansum(Mex[:, [col[k] for k in range(-5, 0)]], axis=1),
    "ex_day": Mex[:, col[0]],
})
pl = ev.pay_lag.values
ex_to_pay, post_pay, later = (np.full(len(ev), np.nan) for _ in range(3))
placebo_post = np.full(len(ev), np.nan)
for j in range(len(ev)):
    L = pl[j]
    if np.isnan(L) or L < 1 or L + 6 > 60:
        continue
    L = int(L)
    ex_to_pay[j] = np.nansum(Mex[j, col[1]:col[L]]) if L > 1 else 0.0
    post_pay[j] = np.nansum(Mex[j, col[L]:col[L + 5] + 1])
    later[j] = np.nansum(Mex[j, col[L + 6]:col[60] + 1])
    if L + 20 <= 60:
        placebo_post[j] = np.nansum(Mex[j, col[L + 16]:col[L + 20] + 1])
win["ex_to_pay"], win["post_pay"], win["later"] = ex_to_pay, post_pay, later
# placebo windows of the same length away from the flows: [-25, -21] before ex and [pay+16, pay+20]
pre_ks, pre_M = path(ev.i_ex.values, -25, -21)
win["placebo_pre"] = np.nansum(pre_M, axis=1)
win["placebo_post"] = placebo_post
win["month"], win["dy_tercile"] = ev.month.values, ev.dy_tercile.values
pd.concat([ev[["permno", "exdt", "paydt", "dclrdt", "divamt", "dy_event", "pay_lag"]], win], axis=1) \
    .to_parquet(OUT / "events_daily.parquet", index=False)

rows = []
for gname, g in [("All", win)] + [(f"DY {t}", win[win.dy_tercile == t]) for t in ["Low", "Mid", "High"]]:
    bym = g.groupby("month")[["pre_ex", "ex_day", "ex_to_pay", "post_pay", "later"]].mean()
    for c in bym:
        s = bym[c].dropna()
        rows.append(dict(group=gname, window=c, mean_pct=s.mean() * 100, t=s.mean() / s.std() * np.sqrt(len(s))))
pd.DataFrame(rows).to_parquet(OUT / "windows.parquet", index=False)
print(pd.DataFrame(rows).pivot(index="window", columns="group", values=["mean_pct", "t"]).round(3).to_string())
log("done")
