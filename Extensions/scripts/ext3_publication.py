"""Extension 3: publication effect (McLean & Pontiff, 2016).

Monthly factor returns (%) regressed on period dummies:
    r_t = a + b1 * PostSample_t + b2 * PostPublication_t + e_t
a = in-sample mean; b1, b2 = change after the original sample ends / after publication.
Decay = b2 / a. Newey-West standard errors (12 lags).

Two dating schemes:
  HS2008  Heston & Sadka (2008), who documented seasonality: sample to 2002-12, published 2008-02.
  KLN     Keloharju, Linnainmaa & Nyberg (2021), who documented seasonal reversal: sample to 2016-12,
          online July 2020. Robustness: KLN-submitted uses the journal submission date (April 2019).
Factors: our ANN, NANN, AMN (2x3), their large-cap legs (BH - BL) and small-cap legs (SH - SL),
plus French UMD and HML as benchmarks for a general decline in anomalies.
Sample: 1963-01 to 2025-12 (2025 from CRSP v2). Also with FF5 + UMD controls (alphas).

Outputs: data/results/ext3/
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "ext3"
OUT.mkdir(parents=True, exist_ok=True)

f = pd.read_parquet(ROOT / "data" / "factors" / "factors_min5.parquet")
f.index = f.index.to_period("M")
ff = pd.read_parquet(ROOT / "data" / "french" / "ff_monthly.parquet")
ff.index = ff.index.to_period("M")

R = pd.DataFrame(index=f.loc["1963-01":"2025-12"].index)
for k, sign in [("ANN", 1), ("NANN", -1), ("AMN", 1)]:
    R[k] = f[k]
    R[f"{k} large"] = sign * (f[f"{k}_BH"] - f[f"{k}_BL"])
    R[f"{k} small"] = sign * (f[f"{k}_SH"] - f[f"{k}_SL"])
R["UMD"], R["HML"] = ff.UMD, ff.HML
R = R * 100
R.to_parquet(OUT / "returns.parquet")

SCHEMES = {"HS2008": ("2002-12", "2008-02"), "KLN": ("2016-12", "2020-07"),
           "KLN-submitted": ("2016-12", "2019-04")}  # alternative: received by the JFE 11 April 2019
CTRL = ["MKTRF", "SMB", "HML", "RMW", "CMA", "UMD"]


def mp(y, end_sample, pub, controls=False):
    y = y.dropna()
    X = pd.DataFrame(index=y.index)
    X["post_sample"] = ((y.index > pd.Period(end_sample, "M")) & (y.index < pd.Period(pub, "M"))).astype(float)
    X["post_pub"] = (y.index >= pd.Period(pub, "M")).astype(float)
    if controls:
        X = X.join(ff[CTRL] * 100).dropna()
        y = y.loc[X.index]
    r = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    a, b1, b2 = r.params["const"], r.params["post_sample"], r.params["post_pub"]
    return {"in-sample": a, "t(in)": r.tvalues["const"], "post-sample chg": b1, "t(b1)": r.tvalues["post_sample"],
            "post-pub chg": b2, "t(b2)": r.tvalues["post_pub"], "decay post-pub %": 100 * b2 / a if a else np.nan,
            "post-pub level": a + b2, "N post-pub": int(X.post_pub.sum()), "N post-sample": int(X.post_sample.sum())}


rows = []
for scheme, (end, pub) in SCHEMES.items():
    for col in R.columns:
        for ctrl in [False, True]:
            if ctrl and col in ("UMD", "HML"):
                continue  # can't control for itself
            rows.append({"scheme": scheme, "factor": col, "controls": "FF5+UMD" if ctrl else "none", **mp(R[col], end, pub, ctrl)})
res = pd.DataFrame(rows)
res.to_parquet(OUT / "mp_regressions.parquet", index=False)

# period means (net of costs too, where available: ext2 main costs run to 2024-12)
cost = pd.read_parquet(ROOT / "data" / "results" / "ext2" / "monthly.parquet")
cost = cost[cost.strategy.isin(["ANN|base", "NANN|base", "AMN|base", "ANN|big", "NANN|big", "AMN|big"])]
cost["month"] = pd.to_datetime(cost.month).dt.to_period("M")
cost["net"] = (cost.gross - cost.cost_main) * 100
net = cost.pivot(index="month", columns="strategy", values="net")
net.columns = [c.replace("|base", "").replace("|big", " large") for c in net.columns]
net.to_parquet(OUT / "net_returns.parquet")

periods = {"1963-2002": ("1963-01", "2002-12"), "2003-2008/01": ("2003-01", "2008-01"),
           "2008/02-2016": ("2008-02", "2016-12"), "2017-2020/06": ("2017-01", "2020-06"),
           "2020/07-2025": ("2020-07", "2025-12")}
pm = []
for lab, (a, b) in periods.items():
    for col in R.columns:
        s = R[col].loc[a:b].dropna()
        n = net[col].loc[a:b].dropna() if col in net.columns else pd.Series(dtype=float)
        pm.append({"period": lab, "factor": col, "mean %": s.mean(), "t": s.mean() / s.std() * np.sqrt(len(s)),
                   "months": len(s), "net mean %": n.mean() if len(n) else np.nan,
                   "t(net)": n.mean() / n.std() * np.sqrt(len(n)) if len(n) > 1 else np.nan})
pd.DataFrame(pm).to_parquet(OUT / "period_means.parquet", index=False)

show = res[(res.controls == "none") & res.factor.isin(["ANN", "NANN", "AMN", "UMD", "HML"])]
print(show.round(2).to_string())
