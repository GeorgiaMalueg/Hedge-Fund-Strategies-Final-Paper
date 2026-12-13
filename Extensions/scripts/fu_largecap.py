"""Follow-up #2: is large-cap ANN a real, tradable strategy after 2003?

Large-cap ANN = $1 long big-high, $1 short big-low (stocks above the NYSE median, sorted on the same-month signal
at NYSE 30th/70th percentiles, value-weighted, monthly rebalancing). It was the only version with significant net
returns after spreads in Ext. 2 (2003-2024). Checks:
 1. Stability: gross and net (Ext. 2 main spreads) by sub-period.
 2. Industry seasonality: an industry seasonality factor (IND) from French's 48 value-weighted industries:
    signal = average same-calendar-month demeaned industry return over the prior 20 years (>= 5 years);
    long the top 10 industries, short the bottom 10, equal-weighted. Alpha of large-cap ANN on FF5 + UMD (+ IND).
 3. Price impact: square-root law. Cost of trading $Q in a stock = Q x (half-spread + Y x sigma_d x sqrt(Q / ADV)),
    sigma_d = daily return volatility and ADV = average daily dollar volume, both in month t-1. Y = 0.5 (base) or 1
    (conservative). Fund size = $ in the long side (= short side). The whole rebalance is assumed to trade at the
    month-end in one day (conservative: spreading trades over days lowers impact).
Outputs: data/results/followups/largecap_*.parquet
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "followups"
OUT.mkdir(parents=True, exist_ok=True)
CRSP = ROOT / "data" / "crsp"

# ---------------------------------------------------------------- 1. sub-periods
mon = pd.read_parquet(ROOT / "data" / "results" / "ext2" / "monthly.parquet")
mon["month"] = pd.to_datetime(mon.month).dt.to_period("M")
big = mon[mon.strategy == "ANN|big"].set_index("month")
base = mon[mon.strategy == "ANN|base"].set_index("month")
f = pd.read_parquet(ROOT / "data" / "factors" / "factors_min5.parquet")
f.index = f.index.to_period("M")
rows = []
for lab, a, b in [("2003-2008", "2003-01", "2008-12"), ("2009-2016", "2009-01", "2016-12"),
                  ("2017-2024", "2017-01", "2024-12"), ("2003-2024", "2003-01", "2024-12")]:
    for name, d in [("large-cap ANN", big), ("ANN (2x3)", base)]:
        s = d.loc[a:b]
        g, n = s.gross * 100, (s.gross - s.cost_main) * 100
        rows.append({"period": lab, "strategy": name, "gross %": g.mean(), "t(gross)": g.mean() / g.std() * np.sqrt(len(g)),
                     "net %": n.mean(), "t(net)": n.mean() / n.std() * np.sqrt(len(n)), "months": len(g)})
g25 = (f.loc["2025", "ANN_BH"] - f.loc["2025", "ANN_BL"]) * 100
rows.append({"period": "2025 (gross only)", "strategy": "large-cap ANN", "gross %": g25.mean(),
             "t(gross)": g25.mean() / g25.std() * np.sqrt(len(g25)), "months": len(g25)})
pd.DataFrame(rows).to_parquet(OUT / "largecap_periods.parquet", index=False)

# ---------------------------------------------------------------- 2. industry seasonality factor
ind = pd.read_parquet(ROOT / "data" / "french" / "ind48_vw_monthly.parquet")
ind.index = ind.index.to_period("M")
ind = ind.where(ind > -0.99)
Dm = ind.sub(ind.mean(axis=1), axis=0)
num = sum(Dm.shift(12 * k).fillna(0) for k in range(1, 21))
den = sum(Dm.shift(12 * k).notna().astype(float) for k in range(1, 21))
sig = (num / den.where(den >= 5))
rank = sig.rank(axis=1)
nvalid = sig.notna().sum(axis=1)
long_ = rank.ge(nvalid.values[:, None] - 9) & sig.notna()
short_ = rank.le(10) & sig.notna()
IND = (ind.where(long_).mean(axis=1) - ind.where(short_).mean(axis=1)).where(nvalid >= 30)
IND.rename("IND").to_frame().to_parquet(OUT / "industry_seasonality_factor.parquet")
ff = pd.read_parquet(ROOT / "data" / "french" / "ff_monthly.parquet")
ff.index = ff.index.to_period("M")
ff["IND"] = IND


def alpha(y, cols):
    X = ff.loc[ff.index.intersection(y.index), cols].dropna()
    r = sm.OLS(y.loc[X.index] * 100, sm.add_constant(X * 100)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    out = {"alpha %": r.params["const"], "t(alpha)": r.tvalues["const"], "R2": r.rsquared, "months": len(X)}
    if "IND" in cols:
        out["beta IND"], out["t(IND)"] = r.params["IND"], r.tvalues["IND"]
    return out


FF6 = ["MKTRF", "SMB", "HML", "RMW", "CMA", "UMD"]
rows = []
for lab, a, b in [("1963-2002", "1963-01", "2002-12"), ("2003-2024", "2003-01", "2024-12")]:
    for name, y in [("large-cap ANN gross", big.gross), ("large-cap ANN net", big.gross - big.cost_main),
                    ("IND factor", ff.IND)]:
        yy = y.loc[a:b].dropna()
        rows.append({"period": lab, "series": name, "controls": "FF5+UMD", **alpha(yy, FF6)})
        if name != "IND factor":
            rows.append({"period": lab, "series": name, "controls": "FF5+UMD+IND", **alpha(yy, FF6 + ["IND"])})
pd.DataFrame(rows).to_parquet(OUT / "largecap_alphas.parquet", index=False)
print(pd.DataFrame(rows).round(3).to_string())
print("corr(large-cap ANN, IND) 2003-2024:", round(big.gross.loc["2003":].corr(ff.IND.loc["2003":"2024"]), 2))

# ---------------------------------------------------------------- 3. price impact
sm_ = pd.read_parquet(ROOT / "data" / "factors" / "stock_month.parquet",
                      columns=["permno", "month", "ret", "me_lag", "exch_lag", "same", "n_same"])
sm_ = sm_[(sm_.n_same >= 5) & sm_.me_lag.notna() & sm_.ret.notna() & (sm_.month >= pd.Period("2002-12", "M"))
          & (sm_.month <= pd.Period("2024-12", "M"))]
liq = []
for y in range(2002, 2025):
    d = pd.read_parquet(CRSP / "dsf" / f"dsf_{max(y, 2003)}.parquet", columns=["permno", "date", "ret", "prc", "vol"]) if y >= 2003 else None
    if d is None:
        continue
    d["month"] = pd.to_datetime(d.date).dt.to_period("M")
    d["dv"] = d.prc.abs() * d.vol
    g = d.groupby(["permno", "month"]).agg(sigma_d=("ret", "std"), adv=("dv", "mean"))
    liq.append(g)
liq = pd.concat(liq).reset_index()
liq["month"] = liq.month + 1  # month t-1 liquidity for trades at the start of month t
sp = pd.read_parquet(ROOT / "data" / "results" / "ext2" / "stock_spreads.parquet", columns=["permno", "month", "hs_main"])

nyse = sm_[sm_.exch_lag == 1]
bp = nyse.groupby("month").agg(size_bp=("me_lag", "median"), lo=("same", lambda s: s.quantile(0.3)),
                               hi=("same", lambda s: s.quantile(0.7)))
d = sm_.dropna(subset=["same"]).join(bp, on="month")
d = d[d.me_lag > d.size_bp]
d["side"] = np.select([d.same >= d.hi, d.same <= d.lo], [1, -1], 0)
d = d[d.side != 0]
d["W"] = d.side * d.me_lag / d.groupby(["month", "side"]).me_lag.transform("sum")
d["contrib"] = d.W * d.ret
R_side = d.groupby(["month", "side"]).contrib.sum() / d.groupby(["month", "side"]).W.sum()
d = d.join(R_side.rename("R_side"), on=["month", "side"])
d["W_drift"] = d.W * (1 + d.ret) / (1 + d.R_side)
T = d[["permno", "month", "W"]].merge(d[["permno", "month", "W_drift"]].assign(month=d.month + 1),
                                       on=["permno", "month"], how="outer").fillna({"W": 0, "W_drift": 0})
T = T[T.month.isin(d.month.unique()) & (T.month > d.month.min())]
T["trade"] = (T.W - T.W_drift).abs()
T = T.merge(liq, on=["permno", "month"], how="left").merge(sp, on=["permno", "month"], how="left")
T["adv"] = T.adv.where(T.adv > 0)  # zero-volume months: treat as missing
for c in ["sigma_d", "adv", "hs_main"]:
    T[c] = T[c].fillna(T.groupby("month")[c].transform("median"))
gross = d.groupby("month").contrib.sum()
rows = []
for Y in [0.5, 1.0]:
    for aum in [1e7, 1e8, 3e8, 1e9, 3e9, 1e10]:
        Q = T.trade * aum
        cost = T.trade * (T.hs_main + Y * T.sigma_d * np.sqrt(Q / T.adv))
        c = cost.groupby(T.month).sum()
        net = (gross - c).dropna() * 100
        for lab, a, b in [("2003-2024", "2003-01", "2024-12"), ("2017-2024", "2017-01", "2024-12")]:
            s = net.loc[a:b]
            rows.append({"Y": Y, "fund size $": aum, "period": lab, "cost %": c.loc[a:b].mean() * 100,
                         "net %": s.mean(), "t(net)": s.mean() / s.std() * np.sqrt(len(s))})
imp = pd.DataFrame(rows)
imp.to_parquet(OUT / "largecap_impact.parquet", index=False)
print(imp.round(3).to_string())
print("median participation (trade / ADV) at $1bn:", round(float((T.trade * 1e9 / T.adv).median()), 4))
