"""Follow-up: do seasonal business patterns drive return seasonality?

Candidate mechanism for the two-sided error: investors misread a firm's predictable seasonal sales pattern each year
(cf. Chang, Hartzmark, Solomon & Soltes 2017, "Being surprised by the unsurprising"). If so, return seasonality should
be stronger in firms with more seasonal sales, and a stock's strong return month should line up with its high-sales
season or with the month its high-sales quarter is announced.

Sales seasonality (Compustat quarterly SALEQ, scripts/compustat_sales.py), known ex ante:
  For each firm and fiscal year with four positive quarters, each quarter's share of annual sales. A fiscal year is
  known once its last quarter is announced (RDQ; datadate + 90 days if RDQ is missing). For month t, use the fiscal
  years known by the end of month t-1: average shares over up to the last 20 such years (>= 3), from a fiscal year
  known within the last 24 months.
    strength    standard deviation of the four average shares (0 = flat sales; z-scored each month in regressions)
    in_season   month t falls in the three calendar months of the firm's highest-share fiscal quarter
    ann_high    month t is the calendar month in which that quarter was announced in the latest known year
Panel: Extension 4's panel (1975-2024; Table 1 controls, >= 5 years of same-month history, exp_ea = expected
announcement month). Fama-MacBeth, slopes x100.
  T1  same, other, strength and their interactions (and a conditional sort: same - other quintiles within terciles of
      strength, equal-weighted Q5-Q1)
  T2  Alignment: is the stock's past same-month return (the signal) higher in its high-sales season or its
      high-quarter announcement month?
  T3  Level effects (in_season, ann_high, exp_ea) and whether they absorb the same-month slope
  T4  Interactions of the signals with in_season and ann_high
Outputs: data/results/followups/sales_*.parquet
"""
import time

import numpy as np
import pandas as pd

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "followups"
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def tstat(s):
    s = s.dropna()
    return s.mean() / s.std() * np.sqrt(len(s))


# ---------------------------------------------------------------- firm-year sales shares
q = pd.read_parquet(ROOT / "data" / "compustat" / "saleq.parquet")
q = q[q.fqtr.between(1, 4) & q.permno.notna()].copy()
q["permno"] = q.permno.astype("int64")
q["fqtr"] = q.fqtr.astype(int)
q["known"] = q.rdq.fillna(q.datadate + pd.Timedelta(days=90))
g = q.groupby(["permno", "fyearq"])
ok = (g.fqtr.transform("nunique") == 4) & (g.saleq.transform("min") > 0) & (g.fqtr.transform("size") == 4)
q = q[ok]
q["share"] = q.saleq / q.groupby(["permno", "fyearq"]).saleq.transform("sum")
q["dm"] = q.datadate.dt.month
q["rm"] = q.rdq.dt.month
FY = q.pivot_table(index=["permno", "fyearq"], columns="fqtr", values=["share", "dm", "rm"], aggfunc="first")
FY.columns = [f"{a}{b}" for a, b in FY.columns]
FY["known"] = q.groupby(["permno", "fyearq"]).known.max()
FY = FY.reset_index().sort_values(["permno", "fyearq"])
roll = (FY.groupby("permno")[[f"share{k}" for k in range(1, 5)]]
        .rolling(20, min_periods=3).mean().reset_index(level=0, drop=True))
FY[[f"avg{k}" for k in range(1, 5)]] = roll.values
FY = FY.dropna(subset=["avg1", "avg2", "avg3", "avg4"])
A = FY[[f"avg{k}" for k in range(1, 5)]].values
FY["strength"] = A.std(axis=1)
hi = A.argmax(axis=1) + 1
FY["high_q"] = hi
FY["high_dm"] = FY[[f"dm{k}" for k in range(1, 5)]].values[np.arange(len(FY)), hi - 1]
FY["high_rm"] = FY[[f"rm{k}" for k in range(1, 5)]].values[np.arange(len(FY)), hi - 1]
FY["known_m"] = FY.known.dt.to_period("M")
log(f"firm-years with sales seasonality: {len(FY):,}; median strength {FY.strength.median():.3f}")

# ---------------------------------------------------------------- panel
P = pd.read_parquet(ROOT / "data" / "results" / "ext4" / "panel.parquet",
                    columns=["permno", "month", "ret", "logme", "log_bm", "r1", "r12_2", "micro", "same", "other",
                             "n_same", "exp_ea", "year"])
P = P[(P.n_same >= 5)].copy()
P["permno"] = P.permno.astype("int64")
P["mi"] = P.month.apply(lambda p: p.ordinal) - 1  # info available at the end of t-1
FY["mi"] = FY.known_m.apply(lambda p: p.ordinal)
P = P.sort_values("mi")
FY = FY.sort_values("mi")
P = pd.merge_asof(P, FY[["permno", "mi", "strength", "high_q", "high_dm", "high_rm"]].rename(columns={"mi": "fy_mi"}),
                  left_on="mi", right_on="fy_mi", by="permno", direction="backward")
P = P[P.fy_mi.notna() & (P.mi - P.fy_mi <= 24)].copy()
cal = P.month.dt.month.values
d = (cal - P.high_dm.values) % 12
P["in_season"] = np.isin(d, [0, 10, 11]).astype(float)  # months dm-2, dm-1, dm
P["ann_high"] = (cal == P.high_rm.values).astype(float)
P.loc[P.high_rm.isna(), "ann_high"] = np.nan
P["strength_z"] = P.groupby("month").strength.transform(lambda s: (s - s.mean()) / s.std())
P["same_x_str"], P["other_x_str"] = P.same * P.strength_z, P.other * P.strength_z
for v in ["in_season", "ann_high"]:
    P[f"same_x_{v}"], P[f"other_x_{v}"] = P.same * P[v], P.other * P[v]
P.to_parquet(OUT / "sales_panel.parquet", index=False)
log(f"panel: {len(P):,} stock-months, {P.month.nunique()} months; in_season share {P.in_season.mean():.2f}, "
    f"ann_high share {P.ann_high.mean():.2f}")


def fm(df, xs, y="ret", min_n=30, scale=100):
    rows = []
    for m, g_ in df.groupby("month"):
        g_ = g_.dropna(subset=[y] + xs)
        if len(g_) < min_n:
            continue
        X = np.column_stack([np.ones(len(g_))] + [g_[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, g_[y].values, rcond=None)
        rows.append({**dict(zip(xs, b[1:] * scale)), "month": m, "n": len(g_)})
    R = pd.DataFrame(rows).set_index("month")
    out = pd.DataFrame({x: {"coef": R[x].mean(), "t": tstat(R[x])} for x in xs}).T
    out["months"], out["avg N"] = len(R), R.n.mean()
    return out


CTRL = ["logme", "log_bm", "r1", "r12_2"]
PER = {"1975-2024": (1975, 2024), "1975-2016": (1975, 2016)}
res1, res2, res3, res4 = {}, {}, {}, {}
for pname, (a, b) in PER.items():
    S0 = P[P.year.between(a, b)]
    S0 = S0.dropna(subset=CTRL + ["same", "other", "strength_z", "in_season", "ann_high", "exp_ea"])
    for S, sl in [(S0, "all stocks"), (S0[~S0.micro], "all-but-microcaps")]:
        res1[(pname, sl, "Table 1")] = fm(S, CTRL + ["same", "other"])
        res1[(pname, sl, "x sales seasonality")] = fm(S, CTRL + ["same", "other", "strength_z", "same_x_str", "other_x_str"])
        res2[(pname, sl)] = fm(S, ["in_season", "ann_high", "exp_ea"], y="same")
        res3[(pname, sl, "levels only")] = fm(S, CTRL + ["in_season", "ann_high", "exp_ea"])
        res3[(pname, sl, "levels + signals")] = fm(S, CTRL + ["in_season", "ann_high", "exp_ea", "same", "other"])
        res4[(pname, sl)] = fm(S, CTRL + ["same", "other", "in_season", "ann_high", "exp_ea",
                                          "same_x_in_season", "other_x_in_season", "same_x_ann_high", "other_x_ann_high"])
T1 = pd.concat(res1, names=["period", "sample", "spec", "var"])
T2 = pd.concat(res2, names=["period", "sample", "var"])
T3 = pd.concat(res3, names=["period", "sample", "spec", "var"])
T4 = pd.concat(res4, names=["period", "sample", "var"])
for nm, T in [("T1", T1), ("T2", T2), ("T3", T3), ("T4", T4)]:
    T.to_parquet(OUT / f"sales_{nm}.parquet")
pd.set_option("display.width", 250)
keep = ["same", "other", "strength_z", "same_x_str", "other_x_str", "in_season", "ann_high", "exp_ea",
        "same_x_in_season", "other_x_in_season", "same_x_ann_high", "other_x_ann_high"]
for nm, T in [("T1", T1), ("T2", T2), ("T3", T3), ("T4", T4)]:
    sh = T.reset_index()
    log(f"{nm}:\n" + sh[sh["var"].isin(keep)].round(2).to_string())

# conditional sort
rows = []
for pname, (a, b) in PER.items():
    S = P[P.year.between(a, b)].dropna(subset=["strength", "same", "other", "ret"]).copy()
    S["sig"] = S.same - S.other
    S["grp"] = S.groupby("month").strength.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False) + 1)
    S["qq"] = S.groupby(["month", "grp"]).sig.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    pr = S.groupby(["month", "grp", "qq"]).ret.mean().unstack("qq")
    sp = (pr[5] - pr[1]).unstack("grp") * 100
    for gname in [1, 2, 3]:
        rows.append({"period": pname, "sales seasonality tercile": str(gname), "Q5-Q1 %": sp[gname].mean(),
                     "t": tstat(sp[gname]), "median strength": S[S.grp == gname].strength.median()})
    dd = sp[3] - sp[1]
    rows.append({"period": pname, "sales seasonality tercile": "3 - 1", "Q5-Q1 %": dd.mean(), "t": tstat(dd)})
SO = pd.DataFrame(rows)
SO.to_parquet(OUT / "sales_sorts.parquet", index=False)
log("sorts:\n" + SO.round(3).to_string())
log("done")
