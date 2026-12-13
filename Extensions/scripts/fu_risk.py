"""Follow-ups, round 3: could the seasonalities be compensation for risk?

R. Bad times. A risk premium should be earned in good times and lost in bad times (when marginal utility is high).
   Factors: ANN, NANN, AMN (2x3, value-weighted) and large-cap ANN, 1963-2025.
   R1  Mean returns in NBER recessions vs expansions (FRED USREC), and in down vs up market months, and in the
       worst 10% of market months. Differences tested by OLS on a state dummy, Newey-West (6 lags).
   R2  Up- and down-market betas: r = a + b_up MKT 1(MKT>0) + b_down MKT 1(MKT<=0).
   R3  High-volatility months: top quintile of the monthly average VIX (FRED VIXCLS, 1990-2025) vs the rest.
   R4  Calendar-year returns vs the market, including 2008, 2022 and 2025.
I. Industry vs stock-specific seasonality. A seasonal risk premium would most plausibly be common to an industry.
   I1  Decompose each stock's demeaned return D = I + A: I = its Fama-French 48 industry's value-weighted return
       minus the cross-sectional mean (the industry component), A = D - I (stock-specific). Build same- and
       other-month averages of I and A over exactly the stock's own valid months, so same = same_ind + same_adj.
       Fama-MacBeth (Table 1 controls, >= 5 years of same-month history, slopes x100) with all four signals.
       Industry from CRSP SIC codes (monthly, msf), mapped with French's Siccodes48.
   I2  The paper's Table 1 run on the 48 industry portfolios themselves (industry returns demeaned across industries;
       signals over up to 20 years, >= 5 same-month observations).
   I3  Fama-French factors (MKTRF, SMB, HML, RMW, CMA, UMD): pooled time-series regression of each factor's return on
       its own same-calendar-month and other-month averages (as in Keloharju, Linnainmaa & Nyberg 2016), factor fixed
       effects, standard errors clustered by month.
   If the industry component shows seasonality *without* reversal, that part behaves like a seasonal risk premium.
External data: data/external/USREC.csv, VIXCLS.csv (FRED), Siccodes48.txt (Ken French).
Outputs: data/results/followups/risk_*.parquet
"""
import re
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "followups"
EXT = ROOT / "data" / "external"
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def tstat(s):
    s = s.dropna()
    return s.mean() / s.std() * np.sqrt(len(s))


# =============================================================== R. bad times
f = pd.read_parquet(ROOT / "data" / "factors" / "factors_min5.parquet")
f.index = f.index.to_period("M")
F = pd.DataFrame({"ANN": f.ANN, "NANN": f.NANN, "AMN": f.AMN, "large-cap ANN": f.ANN_BH - f.ANN_BL}) * 100
ff = pd.read_parquet(ROOT / "data" / "french" / "ff_monthly.parquet")
ff.index = ff.index.to_period("M")
F["MKT"] = ff.MKTRF * 100
F = F.loc["1963-07":"2025-12"].dropna()
rec = pd.read_csv(EXT / "USREC.csv", parse_dates=["observation_date"])
rec = rec.set_index(rec.observation_date.dt.to_period("M")).USREC
vix = pd.read_csv(EXT / "VIXCLS.csv", parse_dates=["observation_date"], na_values=".")
vix = vix.groupby(vix.observation_date.dt.to_period("M")).VIXCLS.mean()
F["recession"] = rec.reindex(F.index).astype(float)
F["down"] = (F.MKT <= 0).astype(float)
F["crash"] = (F.MKT <= F.MKT.quantile(0.10)).astype(float)
F["vix"] = vix.reindex(F.index)
FAC = ["ANN", "NANN", "AMN", "large-cap ANN"]


def hac(y, X):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})


rows = []
for state, lab_on, lab_off, sample in [("recession", "recession", "expansion", F),
                                       ("down", "market down", "market up", F),
                                       ("crash", "worst 10% market months", "other months", F)]:
    for k in FAC + ["MKT"]:
        r = hac(sample[k], sample[[state]])
        rows.append({"state": lab_on, "factor": k, "mean in state %": r.params["const"] + r.params[state],
                     "mean otherwise %": r.params["const"], "difference": r.params[state], "t diff": r.tvalues[state],
                     "months in state": int(sample[state].sum())})
V = F.dropna(subset=["vix"]).copy()
V["high_vix"] = (V.vix >= V.vix.quantile(0.8)).astype(float)
for k in FAC + ["MKT"]:
    r = hac(V[k], V[["high_vix"]])
    rows.append({"state": "high VIX (top 20%, 1990-2025)", "factor": k, "mean in state %": r.params["const"] + r.params["high_vix"],
                 "mean otherwise %": r.params["const"], "difference": r.params["high_vix"], "t diff": r.tvalues["high_vix"],
                 "months in state": int(V.high_vix.sum())})
R1 = pd.DataFrame(rows)
R1.to_parquet(OUT / "risk_R1_states.parquet", index=False)
log("R1:\n" + R1.round(2).to_string())

rows = []
for k in FAC:
    X = pd.DataFrame({"beta up": F.MKT * (F.MKT > 0), "beta down": F.MKT * (F.MKT <= 0)})
    r = hac(F[k], X)
    d = r.params["beta down"] - r.params["beta up"]
    cov = r.cov_params()
    se = np.sqrt(cov.loc["beta down", "beta down"] + cov.loc["beta up", "beta up"] - 2 * cov.loc["beta down", "beta up"])
    rc = hac(F[k], F[["MKT"]])
    rows.append({"factor": k, "CAPM alpha %": rc.params["const"], "t alpha": rc.tvalues["const"], "CAPM beta": rc.params["MKT"],
                 "t beta": rc.tvalues["MKT"], "beta up": r.params["beta up"], "t up": r.tvalues["beta up"],
                 "beta down": r.params["beta down"], "t down": r.tvalues["beta down"], "down - up": d, "t down-up": d / se})
R2 = pd.DataFrame(rows)
R2.to_parquet(OUT / "risk_R2_betas.parquet", index=False)
log("R2:\n" + R2.round(2).to_string())

Y = F[FAC + ["MKT"]].groupby(F.index.year).sum()
Y["recession months"] = F.recession.groupby(F.index.year).sum()
Y.to_parquet(OUT / "risk_R4_years.parquet")
corr = Y[FAC].corrwith(Y.MKT)
worst_mkt = Y.MKT.nsmallest(8).index
log("R4 corr with market (annual):\n" + corr.round(2).to_string())
log("\nworst market years:\n" + Y.loc[worst_mkt].round(1).to_string())
log("\n2022, 2025:\n" + Y.loc[[2022, 2025]].round(1).to_string())
pd.DataFrame({"corr with market (annual)": corr,
              "mean in 8 worst market years %": Y.loc[worst_mkt, FAC].mean(),
              "mean in other years %": Y.drop(worst_mkt)[FAC].mean()}).to_parquet(OUT / "risk_R4_summary.parquet")

# =============================================================== I. industry vs stock-specific
# --- SIC -> FF48 mapping
spans = []
ind = None
for line in open(EXT / "Siccodes48.txt"):
    m = re.match(r"\s*(\d+)\s+(\w+)\s", line)
    if m and not re.match(r"\s*\d{4}-\d{4}", line):
        ind = m.group(2)
        continue
    m = re.match(r"\s*(\d{4})-(\d{4})", line)
    if m and ind:
        spans.append((int(m.group(1)), int(m.group(2)), ind))
lut = np.array([""] * 10000, dtype=object)
for a, b, nm in spans:
    lut[a:b + 1] = nm
lut[lut == ""] = "Other"

msf = pd.read_parquet(ROOT / "data" / "crsp" / "msf.parquet", columns=["permno", "date", "siccd"])
msf["month"] = pd.to_datetime(msf.date).dt.to_period("M")
sic = pd.to_numeric(msf.siccd, errors="coerce")
msf["ind"] = np.where(sic.between(0, 9999), lut[sic.fillna(0).clip(0, 9999).astype(int)], None)
msf.loc[sic.isna() | (sic <= 0), "ind"] = None
indret = pd.read_parquet(ROOT / "data" / "french" / "ind48_vw_monthly.parquet")
indret.index = indret.index.to_period("M")
indret = indret.where(indret > -0.99)
assert set(x for _, _, x in spans) <= set(indret.columns) | {"Other"}
log(f"SIC mapped: {msf.ind.notna().mean():.2f} of stock-months have an FF48 industry")

sm_ = pd.read_parquet(ROOT / "data" / "factors" / "stock_month.parquet", columns=["permno", "month", "ret"])
sm_ = sm_.merge(msf[["permno", "month", "ind"]], on=["permno", "month"], how="left")
irl = indret.stack().rename("ind_ret").rename_axis(["month", "ind"]).reset_index()
sm_ = sm_.merge(irl, on=["month", "ind"], how="left")
months = pd.period_range(sm_.month.min(), sm_.month.max(), freq="M")
R = sm_.pivot(index="month", columns="permno", values="ret").reindex(months).astype("float32")
IR = sm_.pivot(index="month", columns="permno", values="ind_ret").reindex(months).astype("float32")
csm = R.mean(axis=1)
D = R.sub(csm, axis=0)
I = IR.sub(csm, axis=0).where(D.notna())
D = D.where(I.notna())  # use only months where the industry component is known
A = D - I
del R, IR
log("components built")


def avg(M, lags):
    V, M0 = M.notna().astype("float32"), M.fillna(0)
    s = sum(M0.shift(k) for k in lags)
    n = sum(V.shift(k) for k in lags)
    return s / n.where(n > 0), n


same_l = [12 * j for j in range(1, 21)]
oth_l = [k for k in range(13, 241) if k % 12]
sig = {}
sig["same_ind"], nsame = avg(I, same_l)
sig["same_adj"], _ = avg(A, same_l)
sig["other_ind"], _ = avg(I, oth_l)
sig["other_adj"], _ = avg(A, oth_l)
sig["n_same_i"] = nsame
del I, A, D
S = pd.concat({k: v.rename_axis(index="month", columns="permno").stack(future_stack=True) for k, v in sig.items()}, axis=1)
del sig
S = S.dropna(subset=["same_ind"]).reset_index()
P = pd.read_parquet(ROOT / "data" / "results" / "ext1" / "panel.parquet",
                    columns=["permno", "month", "ret", "logme", "log_bm", "r1", "r12_2", "same", "other", "micro", "year"])
P = P.merge(S, on=["permno", "month"], how="inner")
P = P[P.n_same_i >= 5]
log(f"panel: {len(P):,} stock-months; corr(same, same_ind+same_adj) = "
    f"{np.corrcoef(P.same.fillna(0), (P.same_ind + P.same_adj).fillna(0))[0, 1]:.3f}")


def fm(df, xs, y="ret", min_n=30):
    rows = []
    for m, g in df.groupby("month"):
        g = g.dropna(subset=[y] + xs)
        if len(g) < min_n:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, g[y].values, rcond=None)
        sd = g[xs].std().values
        rows.append({**dict(zip(xs, b[1:] * 100)), **{f"sd_{x}": s for x, s in zip(xs, sd)}, "month": m, "n": len(g)})
    B = pd.DataFrame(rows).set_index("month")
    out = {x: {"coef": B[x].mean(), "t": tstat(B[x]),
               "effect of 1 sd (bp/month)": (B[x] * B[f"sd_{x}"]).mean() * 100} for x in xs}
    res = pd.DataFrame(out).T
    res["months"], res["avg N"] = len(B), B.n.mean()
    return res


CTRL = ["logme", "log_bm", "r1", "r12_2"]
res = {}
for pname, (a, b) in {"1963-2016": (1963, 2016), "1963-2024": (1963, 2024), "2003-2024": (2003, 2024)}.items():
    Sx = P[P.year.between(a, b)]
    for samp, sl in [(Sx, "all stocks"), (Sx[~Sx.micro], "all-but-microcaps")]:
        res[(pname, sl, "total signals")] = fm(samp, CTRL + ["same", "other"])
        res[(pname, sl, "industry + stock-specific")] = fm(samp, CTRL + ["same_ind", "same_adj", "other_ind", "other_adj"])
I1 = pd.concat(res, names=["period", "sample", "spec", "var"])
I1.to_parquet(OUT / "risk_I1_decomposition.parquet")
show = I1.reset_index()
show = show[show["var"].isin(["same", "other", "same_ind", "same_adj", "other_ind", "other_adj"])]
log("I1:\n" + show.round(2).to_string())

# --- I2: Table 1 on industries
Di = indret.sub(indret.mean(axis=1), axis=0)
si, ni = avg(Di, same_l)
oi, _ = avg(Di, oth_l)
lr = np.log1p(indret)
IP = pd.concat({"ret": indret, "same": si, "other": oi, "n_same": ni, "r1": indret.shift(1),
                "r12_2": np.expm1(lr.shift(2).rolling(11).sum())}, axis=1).stack(future_stack=True).reset_index()
IP.columns = ["month", "ind", *IP.columns[2:]]
IP = IP[IP.n_same >= 5]
IP["year"] = IP.month.dt.year
res = {}
for pname, (a, b) in {"1946-2024": (1946, 2024), "1963-2016": (1963, 2016), "1963-2024": (1963, 2024),
                      "2003-2024": (2003, 2024)}.items():
    Sx = IP[IP.year.between(a, b)]
    res[(pname, "same + other")] = fm(Sx, ["same", "other"])
    res[(pname, "with r1, r12_2")] = fm(Sx, ["r1", "r12_2", "same", "other"])
I2 = pd.concat(res, names=["period", "spec", "var"])
I2.to_parquet(OUT / "risk_I2_industries.parquet")
log("I2:\n" + I2.round(2).to_string())

# --- I3: Fama-French factor seasonality
fac = ff[["MKTRF", "SMB", "HML", "RMW", "CMA", "UMD"]].loc[:"2025-12"] * 100
rows = []
for k in fac:
    s = fac[k].dropna()
    s = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))
    nsf = sum(s.shift(L).notna().astype(float) for L in same_l)
    oth_f = sum(s.shift(L).fillna(0) for L in oth_l) / sum(s.shift(L).notna().astype(float) for L in oth_l).replace(0, np.nan)
    same_f = sum(s.shift(L).fillna(0) for L in same_l) / nsf.replace(0, np.nan)
    rows.append(pd.DataFrame({"factor": k, "ret": s, "same": same_f, "other": oth_f, "n_same": nsf}))
FP = pd.concat(rows).reset_index(names="month")
FP = FP[(FP.n_same >= 5)].dropna()
rows = []
for pname, (a, b) in {"1963-2016": (1963, 2016), "1963-2025": (1963, 2025)}.items():
    Sx = FP[FP.month.dt.year.between(a, b)]
    X = pd.concat([Sx[["same", "other"]], pd.get_dummies(Sx.factor, dtype=float)], axis=1)
    r = sm.OLS(Sx.ret, X).fit(cov_type="cluster", cov_kwds={"groups": Sx.month.astype(str).factorize()[0]})
    rows.append({"period": pname, "same": r.params["same"], "t same": r.tvalues["same"], "other": r.params["other"],
                 "t other": r.tvalues["other"], "factor-months": len(Sx)})
I3 = pd.DataFrame(rows)
I3.to_parquet(OUT / "risk_I3_ff_factors.parquet", index=False)
log("I3:\n" + I3.round(3).to_string())
log("done")
