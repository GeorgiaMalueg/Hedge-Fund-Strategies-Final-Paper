"""Extension 1, Section 1.7: do dividend flow-window returns reverse in the stock's OTHER months?

For each regular quarterly dividend (2003-2023) with a matched benchmark (ext1_daily.py):
  flow     = abnormal return [-5, -1] before ex + [pay, pay+5]      (dividend-seeking + reinvestment buying)
  placebo  = abnormal return [-25, -21] before ex + [pay+16, pay+20] (same length, away from the flows)
  div_mret = the stock's demeaned total return in the ex-dividend month
Outcomes (demeaned monthly returns, %):
  y_other12  average over the stock's non-dividend months from the month after the last window day
             (pay date + 31 calendar days) through t+12 (t = ex month); needs >= 4 months
  y_next     the first such non-dividend month
Fama-MacBeth across event months: y = a + b_flow*flow + b_plc*placebo + b_m*div_mret + c*log ME.
Seasonal reversal through dividend flows predicts b_flow < 0 and b_flow < b_plc.
Window returns are winsorized at 1/99% within each event month.
Output: data/results/ext1/flow_reversal.parquet
"""
import numpy as np
import pandas as pd

from massive_client import ROOT

R1 = ROOT / "data" / "results" / "ext1"
e = pd.read_parquet(R1 / "events_daily.parquet")
e = e[e.dy_tercile.notna()].copy()  # stock in the matched-benchmark universe at the event
e["month"] = e.exdt.dt.to_period("M")
e = e[e.month <= pd.Period("2023-12", "M")]
e["flow"] = e.pre_ex + e.post_pay
e["placebo"] = e.placebo_pre + e.placebo_post
e = e.dropna(subset=["flow", "placebo"])

sm = pd.read_parquet(ROOT / "data" / "factors" / "stock_month.parquet", columns=["permno", "month", "ret", "me_lag"])
months = pd.period_range(sm.month.min(), sm.month.max(), freq="M")
R = sm.pivot(index="month", columns="permno", values="ret").reindex(months)
Dm = R.sub(R.mean(axis=1), axis=0)
md = pd.read_parquet(ROOT / "data" / "crsp" / "msedist.parquet", columns=["permno", "distcd", "exdt"])
md = md[(md.distcd // 1000 == 1) & (((md.distcd // 100) % 10) == 2)].dropna(subset=["exdt"])
md["month"] = pd.to_datetime(md.exdt).dt.to_period("M")
DM = (md.drop_duplicates(["permno", "month"]).assign(v=1).pivot(index="month", columns="permno", values="v")
      .reindex(index=months, columns=R.columns).fillna(0))

mi = {m: i for i, m in enumerate(months)}
ci = {p: i for i, p in enumerate(R.columns)}
e = e[e.permno.isin(ci)]
r0 = e.month.map(mi).values
c0 = e.permno.map(ci).values
Dv, DMv = Dm.values, DM.values
e["div_mret"] = Dv[r0, c0]
# outcomes start AFTER the last window day (pay+20 trading days ~ pay date + 31 calendar days),
# otherwise the post-pay and late placebo windows overlap the outcome months mechanically
start = (e.paydt + pd.Timedelta(days=31)).dt.to_period("M")
e = e[start.notna()].copy()
r0, c0 = e.month.map(mi).values, e.permno.map(ci).values
e["div_mret"] = Dv[r0, c0]
s0 = (e.paydt + pd.Timedelta(days=31)).dt.to_period("M").map(mi).values + 1
acc, cnt = np.zeros(len(e)), np.zeros(len(e))
first = np.full(len(e), np.nan)
for k in range(0, 13):
    r = s0 + k
    ok = (r < len(months)) & (r <= r0 + 12)
    v = np.full(len(e), np.nan)
    d = np.ones(len(e))
    v[ok], d[ok] = Dv[r[ok], c0[ok]], DMv[r[ok], c0[ok]]
    use = ok & (d == 0) & ~np.isnan(v)
    acc[use] += v[use]
    cnt[use] += 1
    newf = use & np.isnan(first)
    first[newf] = v[newf]
e["y_other12"] = np.where(cnt >= 4, acc / np.maximum(cnt, 1), np.nan)
e["y_next"] = first
me = sm.set_index(["permno", "month"]).me_lag
e["logme"] = np.log(me.reindex(pd.MultiIndex.from_arrays([e.permno, e.month])).values)

for c in ["flow", "placebo", "div_mret", "pre_ex", "post_pay", "placebo_pre", "placebo_post"]:
    lo = e.groupby("month")[c].transform(lambda s: s.quantile(0.01))
    hi = e.groupby("month")[c].transform(lambda s: s.quantile(0.99))
    e[c] = e[c].clip(lo, hi)


def fm(df, y, xs, min_n=50):
    rows = []
    for m, g in df.groupby("month"):
        g = g.dropna(subset=[y] + xs)
        if len(g) < min_n:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, g[y].values * 100, rcond=None)
        rows.append(dict(zip(["const"] + xs, b), month=m, n=len(g)))
    B = pd.DataFrame(rows).set_index("month")
    out = {x: {"coef": B[x].mean(), "t": B[x].mean() / B[x].std() * np.sqrt(len(B))} for x in xs}
    if "flow" in xs and "placebo" in xs:
        d = B.flow - B.placebo
        out["flow - placebo"] = {"coef": d.mean(), "t": d.mean() / d.std() * np.sqrt(len(d))}
    out["months"], out["avg N"] = {"coef": len(B)}, {"coef": B.n.mean()}
    return pd.DataFrame(out).T


res = {}
for y, ylab in [("y_other12", "non-dividend months to t+12"), ("y_next", "first non-dividend month")]:
    for grp, g in [("All", e), ("DY High", e[e.dy_tercile == "High"])]:
        res[(ylab, grp, "flow + placebo")] = fm(g, y, ["flow", "placebo", "div_mret", "logme"])
        res[(ylab, grp, "windows separately")] = fm(g, y, ["pre_ex", "post_pay", "placebo_pre", "placebo_post", "div_mret", "logme"])
out = pd.concat(res, names=["outcome", "group", "spec", "var"])
out.to_parquet(R1 / "flow_reversal.parquet")
print(f"events: {len(e):,}; with y_other12: {e.y_other12.notna().sum():,}")
print(out.round(3).to_string())
