"""Follow-up: does mispricing's own prediction hold? Sentiment and the short leg (Stambaugh, Yu & Yuan 2012).

Mispricing predicts that anomaly profits are larger after high investor sentiment, mainly through the short leg:
overpricing is harder to correct than underpricing because shorting is costly. A risk premium has no reason to depend
on lagged sentiment, let alone only on the short side.

Sentiment: Baker-Wurgler index, orthogonalized to macro conditions (SENT_ORTH; raw SENT as robustness), end of
month t-1, from Wurgler's website (data/external/SENTIMENT.xlsx), 1965-2025.
Legs (2x3, value-weighted, from data/factors/factors_min5.parquet):
  ANN, AMN  long = average of the two high portfolios, short = average of the two low portfolios
  NANN      long = the two low (other-month) portfolios, short = the two high
  large-cap ANN  long = big-high, short = big-low
  Long - short reproduces each factor exactly.
Tests (% per month; Newey-West t, 6 lags):
  S1  High- vs low-sentiment months (S_{t-1} above vs below its sample median, as in SYY): mean excess returns of the
      long leg, short leg and long-short, raw and as Fama-French 3-factor alphas.
  S2  Predictive regressions: R_t = a + b S_{t-1} (+ MKTRF, SMB, HML at t) + e.
Mispricing predicts: long-short higher after high sentiment; the short leg lower after high sentiment (b < 0);
the long leg little affected.
Outputs: data/results/followups/sent_*.parquet
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "followups"

bw = pd.read_excel(ROOT / "data" / "external" / "SENTIMENT.xlsx", sheet_name="DATA")
bw.index = pd.PeriodIndex([pd.Period(f"{int(v) // 100}-{int(v) % 100:02d}", "M") for v in bw.yearmo])
f = pd.read_parquet(ROOT / "data" / "factors" / "factors_min5.parquet")
f.index = f.index.to_period("M")
ff = pd.read_parquet(ROOT / "data" / "french" / "ff_monthly.parquet")
ff.index = ff.index.to_period("M")

legs = {}
for k, (lo, sh) in {"ANN": ("H", "L"), "NANN": ("L", "H"), "AMN": ("H", "L")}.items():
    legs[(k, "long")] = (f[f"{k}_B{lo}"] + f[f"{k}_S{lo}"]) / 2
    legs[(k, "short")] = (f[f"{k}_B{sh}"] + f[f"{k}_S{sh}"]) / 2
legs[("large-cap ANN", "long")], legs[("large-cap ANN", "short")] = f.ANN_BH, f.ANN_BL
FAC = ["ANN", "NANN", "AMN", "large-cap ANN"]

D = pd.DataFrame(index=f.index)
for k in FAC:
    D[f"{k}|long"] = (legs[(k, "long")] - ff.RF) * 100
    D[f"{k}|short"] = (legs[(k, "short")] - ff.RF) * 100
    D[f"{k}|long-short"] = (legs[(k, "long")] - legs[(k, "short")]) * 100
for c in ["MKTRF", "SMB", "HML"]:
    D[c] = ff[c] * 100
D["sent"] = bw.SENT_ORTH.shift(1).reindex(D.index)
D["sent_raw"] = bw.SENT.shift(1).reindex(D.index)
PER = {"1965-2016": ("1965-08", "2016-12"), "1965-2025": ("1965-08", "2025-12")}


def nw(y, X):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})


rows1, rows2 = [], []
for pname, (a, b) in PER.items():
    for sv in ["sent", "sent_raw"]:
        S = D.loc[a:b].dropna(subset=[sv])
        hi = (S[sv] > S[sv].median()).astype(float)
        for k in FAC:
            for leg in ["long", "short", "long-short"]:
                y = S[f"{k}|{leg}"]
                if sv == "sent":
                    # S1: high vs low, raw and FF3-adjusted (alpha in each state = intercept + state dummy)
                    r = nw(y, pd.DataFrame({"high": hi}))
                    X = pd.DataFrame({"high": hi, "low": 1 - hi, "MKTRF": S.MKTRF, "SMB": S.SMB, "HML": S.HML})
                    ra = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
                    dif = ra.params["high"] - ra.params["low"]
                    cv = ra.cov_params()
                    se = np.sqrt(cv.loc["high", "high"] + cv.loc["low", "low"] - 2 * cv.loc["high", "low"])
                    rows1.append({"period": pname, "factor": k, "leg": leg,
                                  "high sentiment %": r.params["const"] + r.params["high"],
                                  "low sentiment %": r.params["const"], "high - low": r.params["high"],
                                  "t": r.tvalues["high"], "FF3 alpha high": ra.params["high"],
                                  "FF3 alpha low": ra.params["low"], "alpha high - low": dif, "t alpha": dif / se,
                                  "months": len(y)})
                # S2: predictive slope on lagged sentiment
                r = nw(y, S[[sv]])
                rc = nw(y, S[[sv, "MKTRF", "SMB", "HML"]])
                rows2.append({"period": pname, "index": "SENT_ORTH" if sv == "sent" else "SENT", "factor": k,
                              "leg": leg, "b": r.params[sv], "t b": r.tvalues[sv],
                              "b (FF3 controls)": rc.params[sv], "t b (FF3)": rc.tvalues[sv]})
S1 = pd.DataFrame(rows1)
S2 = pd.DataFrame(rows2)
S1.to_parquet(OUT / "sent_S1_highlow.parquet", index=False)
S2.to_parquet(OUT / "sent_S2_slopes.parquet", index=False)
pd.set_option("display.width", 250)
print(S1.round(2).to_string())
print(S2.round(3).to_string())
