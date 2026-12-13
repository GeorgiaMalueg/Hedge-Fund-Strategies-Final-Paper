"""Follow-ups, round 2.

A. Large-cap seasonality by calendar month (does the post-2017 strength come from index-event months?) and the
   2025 loss (concentrated or broad?).
   A1  Large-cap ANN gross return by calendar month and period (1963-2002, 2003-2016, 2017-2024); joint test that
       all 12 calendar-month means are equal; dummies for June (Russell reconstitution) and quarter-end months
       (Mar/Jun/Sep/Dec: S&P and other index rebalances, window dressing).
   A2  Fama-MacBeth same-month slope among stocks above the NYSE median, by calendar month and period
       (controls log ME, log BE/ME, r1, r12_2; slopes x100).
   A3  2025: large-cap ANN by month; contribution of each stock and SIC division; how concentrated the loss is;
       where 2025 sits in the distribution of calendar-year returns 1963-2024.
B. Ext. 6 puzzle: sorts say seasonality is twice as strong in high-spread stocks; FM interactions say it is not.
   Per spread quintile: dispersion of the signal (same - other) between its Q5 and Q1, the Q5-Q1 return
   (equal- and value-weighted), and FM slopes of returns on the raw signal (no controls / Table 1 controls).
   Q5-Q1 return = slope x signal dispersion, so the two can disagree when dispersion differs across quintiles.
C. Fig. 5: are the negative other-month coefficients an earnings-announcement premium reversing?
   C1  Fig. 5 split by whether the predicted month is an expected announcement month; quarterly lags (+3, +6, +9)
       vs other lags, tested on the monthly coefficient series.
   C2  Other-month signal split into the stock's past announcement months (other_ea) and the rest (oth_na);
       FM in expected-announcement and other predicted months.
Outputs: data/results/followups/more_*.parquet
"""
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "followups"
t0 = time.time()
PERIODS = {"1963-2002": (1963, 2002), "2003-2016": (2003, 2016), "2017-2024": (2017, 2024)}


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def tstat(s):
    s = s.dropna()
    return s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 1 else np.nan


def fm(df, xs, y="ret", min_n=30, keep=False):
    rows = []
    for m, g in df.groupby("month"):
        g = g.dropna(subset=[y] + xs)
        if len(g) < min_n:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, g[y].values, rcond=None)
        rows.append(dict(zip(xs, b[1:] * 100), month=m, n=len(g)))
    B = pd.DataFrame(rows).set_index("month")
    if keep:
        return B
    return pd.DataFrame({x: {"coef": B[x].mean(), "t": tstat(B[x])} for x in xs}).T.assign(months=len(B))


# =============================================================== A. calendar months and 2025
mon = pd.read_parquet(ROOT / "data" / "results" / "ext2" / "monthly.parquet")
mon["month"] = pd.to_datetime(mon.month).dt.to_period("M")
big = mon[mon.strategy == "ANN|big"].set_index("month").gross
f = pd.read_parquet(ROOT / "data" / "factors" / "factors_min5.parquet")
f.index = f.index.to_period("M")
big25 = (f.ANN_BH - f.ANN_BL).loc["2025"]
L = pd.concat([big, big25]).sort_index() * 100
L = L[~L.index.duplicated()]

rows, tests = [], []
for pname, (a, b) in PERIODS.items():
    s = L.loc[str(a):str(b)]
    for c in range(1, 13):
        x = s[s.index.month == c]
        rows.append({"period": pname, "cal": c, "mean %": x.mean(), "t": tstat(x), "n": len(x)})
    cal = pd.get_dummies(s.index.month, prefix="c").astype(float).set_index(s.index)
    r = sm.OLS(s, cal).fit()
    eq = r.f_test(" = ".join(cal.columns))  # all 12 means equal
    X = pd.DataFrame({"june": (s.index.month == 6).astype(float),
                      "qend_ex_june": np.isin(s.index.month, [3, 9, 12]).astype(float)}, index=s.index)
    r2 = sm.OLS(s, sm.add_constant(X)).fit(cov_type="HC1")
    tests.append({"period": pname, "mean %": s.mean(), "F equal months": float(eq.fvalue), "p equal": float(eq.pvalue),
                  "non-event months %": r2.params["const"], "June extra %": r2.params["june"], "t June": r2.tvalues["june"],
                  "Mar/Sep/Dec extra %": r2.params["qend_ex_june"], "t Mar/Sep/Dec": r2.tvalues["qend_ex_june"],
                  "mean ex Mar/Jun/Sep/Dec %": s[~np.isin(s.index.month, [3, 6, 9, 12])].mean(),
                  "t ex Mar/Jun/Sep/Dec": tstat(s[~np.isin(s.index.month, [3, 6, 9, 12])])})
pd.DataFrame(rows).to_parquet(OUT / "more_A1_calendar.parquet", index=False)
pd.DataFrame(tests).to_parquet(OUT / "more_A1_tests.parquet", index=False)
log("A1:\n" + pd.DataFrame(tests).round(2).to_string())
log("\n" + pd.DataFrame(rows).pivot(index="cal", columns="period", values="mean %").round(2).to_string())

# A2: FM same-month slope among big stocks, by calendar month
P = pd.read_parquet(ROOT / "data" / "results" / "ext1" / "panel.parquet",
                    columns=["permno", "month", "ret", "logme", "log_bm", "r1", "r12_2", "same", "other", "me_lag",
                             "exch_lag", "micro", "year"])
P = P[P.year.between(1963, 2024)]
med = P[P.exch_lag == 1].groupby("month").me_lag.median().rename("nyse_med")
P = P.join(med, on="month")
Bg = fm(P[P.me_lag > P.nyse_med], ["logme", "log_bm", "r1", "r12_2", "same", "other"], keep=True)
Bg["cal"], Bg["year"] = Bg.index.month, Bg.index.year
rows = []
for pname, (a, b) in PERIODS.items():
    s = Bg[Bg.year.between(a, b)]
    for c in list(range(1, 13)) + ["all", "ex Mar/Jun/Sep/Dec"]:
        x = s.same if c == "all" else (s.same[~s.cal.isin([3, 6, 9, 12])] if c == "ex Mar/Jun/Sep/Dec" else s.same[s.cal == c])
        rows.append({"period": pname, "cal": str(c), "same slope": x.mean(), "t": tstat(x), "n": len(x)})
A2 = pd.DataFrame(rows)
A2.to_parquet(OUT / "more_A2_fm_calendar.parquet", index=False)
log("A2:\n" + A2.pivot(index="cal", columns="period", values="same slope").round(2).to_string())

# A3: 2025 decomposition
h = pd.read_parquet(ROOT / "data" / "factors" / "holdings_min5.parquet")
h = h[(h.factor == "ANN") & h.port.isin(["BH", "BL"]) & (h.month >= pd.Period("2025-01", "M"))].copy()
h["contrib"] = np.where(h.port == "BH", 1, -1) * h.w * h.ret * 100  # % of the long-short return
v2 = pd.read_parquet(ROOT / "data" / "crsp" / "msf_v2_2024_2025.parquet", columns=["permno", "date", "siccd", "ticker"])
v2 = v2.sort_values("date").drop_duplicates("permno", keep="last")
h = h.merge(v2[["permno", "siccd", "ticker"]], on="permno", how="left")
sic = pd.to_numeric(h.siccd, errors="coerce")
h["sector"] = pd.cut(sic, [-1, 999, 1499, 1799, 3999, 4899, 4999, 5199, 5999, 6799, 8999, 9999],
                     labels=["Agriculture", "Mining/energy", "Construction", "Manufacturing", "Transport/telecom",
                             "Utilities", "Wholesale", "Retail", "Finance", "Services", "Other"]).astype(str)
# manufacturing is huge: split out tech hardware/chips (SIC 357, 366, 367) and pharma (283)
s3 = (sic // 10)
h.loc[s3.isin([357, 366, 367]), "sector"] = "Tech hardware/chips"
h.loc[s3 == 283, "sector"] = "Pharma"
h.loc[s3.isin([737]), "sector"] = "Software"
by_month = h.groupby("month").contrib.sum()
by_sector = h.groupby(["sector", "port"]).contrib.sum().unstack(fill_value=0)
by_sector["total"] = by_sector.sum(axis=1)
by_stock = h.groupby(["permno", "ticker", "port"]).contrib.sum().reset_index().sort_values("contrib")
cal_year = L.loc[:"2024"].groupby(L.loc[:"2024"].index.year).sum()
total25 = by_month.sum()
summ = {"2025 sum of monthly returns %": total25,
        "loss from 5 worst stocks %": by_stock.contrib.head(5).sum(),
        "loss from 10 worst stocks %": by_stock.contrib.head(10).sum(),
        "2025 excl. 10 worst stocks %": total25 - by_stock.contrib.head(10).sum(),
        "months negative (of 12)": int((by_month < 0).sum()),
        "share of years 1963-2024 at or below 2025": float((cal_year <= total25).mean()),
        "worst year 1963-2024 %": cal_year.min(), "worst year": int(cal_year.idxmin()),
        "sd of annual sums 1963-2024 %": cal_year.std()}
by_month.rename("contrib %").to_frame().to_parquet(OUT / "more_A3_2025_months.parquet")
by_sector.sort_values("total").to_parquet(OUT / "more_A3_2025_sectors.parquet")
by_stock.to_parquet(OUT / "more_A3_2025_stocks.parquet", index=False)
pd.Series(summ).rename("value").to_frame().to_parquet(OUT / "more_A3_2025_summary.parquet")
log("A3:\n" + pd.Series(summ).round(3).to_string() + "\n" + by_sector.sort_values("total").round(2).to_string()
    + "\n" + by_stock.head(10).round(2).to_string() + "\n" + by_month.round(2).to_string())

# =============================================================== B. Ext. 6 puzzle
E6 = pd.read_parquet(ROOT / "data" / "results" / "ext6" / "panel.parquet",
                     columns=["permno", "month", "year", "ret", "logme", "log_bm", "r1", "r12_2", "same", "other", "spread"])
E6 = E6.dropna(subset=["ret", "same", "other", "spread"]).copy()
E6["sig"] = E6.same - E6.other
E6["me"] = np.exp(E6.logme)
rows = []
for pname, (a, b) in {"1980-2016": (1980, 2016), "2003-2024": (2003, 2024)}.items():
    S = E6[E6.year.between(a, b)].copy()
    S["grp"] = S.groupby("month").spread.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    S["q"] = S.groupby(["month", "grp"]).sig.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    S["sig_z"] = S.groupby(["month", "grp"]).sig.transform(lambda s: (s - s.mean()) / s.std())
    ew = S.groupby(["month", "grp", "q"]).ret.mean().unstack("q")
    S["wr"] = S.ret * S.me
    vw = (S.groupby(["month", "grp", "q"]).wr.sum() / S.groupby(["month", "grp", "q"]).me.sum()).unstack("q")
    disp = S.groupby(["month", "grp", "q"]).sig.mean().unstack("q")
    sdret = S.groupby(["month", "grp"]).ret.std()
    res = {}
    for g in range(1, 6):
        Sg = S[S.grp == g]
        e, w_, d = (ew[5] - ew[1]).xs(g, level="grp") * 100, (vw[5] - vw[1]).xs(g, level="grp") * 100, (disp[5] - disp[1]).xs(g, level="grp") * 100
        b0 = fm(Sg, ["sig"], keep=True).sig
        b1 = fm(Sg, ["logme", "log_bm", "r1", "r12_2", "sig"], keep=True).sig
        bz = fm(Sg, ["sig_z"], keep=True).sig_z
        res[g] = e, w_, d, b0, b1, bz
        rows.append({"period": pname, "spread quintile": str(g), "median half-spread %": Sg.spread.median() * 100,
                     "signal Q5-Q1 (pp)": d.mean(), "sd of monthly returns %": sdret.xs(g, level="grp").mean() * 100,
                     "EW Q5-Q1 %": e.mean(), "t EW": tstat(e), "VW Q5-Q1 %": w_.mean(), "t VW": tstat(w_),
                     "slope raw signal": b0.mean(), "t slope": tstat(b0),
                     "slope with controls": b1.mean(), "t slope ctrl": tstat(b1),
                     "slope per 1 sd of signal": bz.mean(), "t slope sd": tstat(bz)})
    e, w_, d, b0, b1, bz = [res[5][i] - res[1][i] for i in range(6)]
    rows.append({"period": pname, "spread quintile": "5 - 1", "signal Q5-Q1 (pp)": d.mean(), "EW Q5-Q1 %": e.mean(),
                 "t EW": tstat(e), "VW Q5-Q1 %": w_.mean(), "t VW": tstat(w_), "slope raw signal": b0.mean(),
                 "t slope": tstat(b0), "slope with controls": b1.mean(), "t slope ctrl": tstat(b1),
                 "slope per 1 sd of signal": bz.mean(), "t slope sd": tstat(bz)})
Bres = pd.DataFrame(rows)
Bres.to_parquet(OUT / "more_B_spread_puzzle.parquet", index=False)
log("B:\n" + Bres.round(2).to_string())

# =============================================================== C. Fig. 5 and announcement months
P4 = pd.read_parquet(ROOT / "data" / "results" / "ext4" / "panel.parquet")
P4 = P4[(P4.n_same >= 5)]
CTRL = ["logme", "log_bm", "r1", "r12_2", "r60_13"]
F5 = CTRL + ["same"] + [f"m{k}" for k in range(1, 12)]
rows, coefs = [], {}
for lab, S in [("expected announcement month", P4[P4.exp_ea == 1]), ("other month", P4[P4.exp_ea == 0]), ("all", P4)]:
    for samp, sl in [(S, "all stocks"), (S[~S.micro], "no micro")]:
        B = fm(samp, F5, keep=True)
        q = B[["m3", "m6", "m9"]].mean(axis=1)
        o = B[[f"m{k}" for k in (1, 2, 4, 5, 7, 8, 10, 11)]].mean(axis=1)
        coefs[(lab, sl)] = pd.DataFrame({c: [B[c].mean(), tstat(B[c])] for c in ["same"] + [f"m{k}" for k in range(1, 12)]},
                                        index=["coef", "t"]).T
        rows.append({"predicted month": lab, "sample": sl, "avg +3/+6/+9": q.mean(), "t q": tstat(q),
                     "avg other lags": o.mean(), "t o": tstat(o), "difference": (q - o).mean(), "t diff": tstat(q - o),
                     "months": len(B)})
C1 = pd.DataFrame(rows)
C1.to_parquet(OUT / "more_C1_quarterly.parquet", index=False)
pd.concat(coefs, names=["predicted month", "sample", "var"]).to_parquet(OUT / "more_C1_fig5_split.parquet")
log("C1:\n" + C1.round(2).to_string())

# C2: other-month signal from past announcement months only (built as in ext4)
sm_ = pd.read_parquet(ROOT / "data" / "factors" / "stock_month.parquet", columns=["permno", "month", "ret"])
sm_ = sm_[sm_.month >= pd.Period("1950-01", "M")]
months = pd.period_range(sm_.month.min(), sm_.month.max(), freq="M")
R = sm_.pivot(index="month", columns="permno", values="ret").reindex(months)
D = R.sub(R.mean(axis=1), axis=0).astype("float32")
rdq = pd.read_parquet(ROOT / "data" / "compustat" / "rdq.parquet", columns=["permno", "rdq"])
rdq["month"] = rdq.rdq.dt.to_period("M")
EA = (rdq.drop_duplicates(["permno", "month"]).assign(v=1.0)
      .pivot(index="month", columns="permno", values="v").reindex(index=months, columns=D.columns).fillna(0))
Dea = D.where(EA == 1)
lags = [k for k in range(13, 241) if k % 12]
V, D0 = Dea.notna().astype("float32"), Dea.fillna(0)
s = sum(D0.shift(k) for k in lags)
n = sum(V.shift(k) for k in lags)
other_ea = (s / n.where(n >= 4)).rename_axis(index="month", columns="permno").stack(future_stack=True).rename("other_ea").reset_index()
del s, n, V, D0, Dea, D, R
P4 = P4.merge(other_ea, on=["month", "permno"], how="left")
P4["exp_x_oea"], P4["exp_x_ona"] = P4.exp_ea * P4.other_ea, P4.exp_ea * P4.oth_na
rows = {}
base = ["logme", "log_bm", "r1", "r12_2", "same"]
for lab, S in [("all predicted months", P4), ("expected announcement months", P4[P4.exp_ea == 1]),
               ("other predicted months", P4[P4.exp_ea == 0])]:
    for samp, sl in [(S, "all stocks"), (S[~S.micro], "no micro")]:
        B = fm(samp, base + ["other_ea", "oth_na"], keep=True)
        d = B.other_ea - B.oth_na
        rows[(lab, sl)] = {"same": B.same.mean(), "t same": tstat(B.same), "other (past announcement months)": B.other_ea.mean(),
                           "t ea": tstat(B.other_ea), "other (past non-announcement months)": B.oth_na.mean(),
                           "t na": tstat(B.oth_na), "ea - na": d.mean(), "t diff": tstat(d), "months": len(B)}
C2 = pd.DataFrame(rows).T
C2.index.names = ["predicted month", "sample"]
C2.to_parquet(OUT / "more_C2_other_split.parquet")
log("C2:\n" + C2.round(2).to_string())
log("done")
