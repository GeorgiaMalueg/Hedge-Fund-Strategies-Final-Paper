"""Extension 7: mood and sentiment (paper's Table 5, Panel A).

Mood months (Hirshleifer, Jiang & Meng 2020): January and March (high mood), September and October (low mood).
Mood beta: at the end of each year Y, a CAPM regression of the stock's monthly return on the CRSP
equal-weighted market (our universe), using at most ten years (Y-9..Y) of months that are either fixed
mood months or that year's two highest / two lowest equal-weighted market months; >= 10 observations.
Control in year Y = average of the betas estimated at the end of years Y-2 .. Y-5 (as in the paper, fn. 12).
Check (paper fn. 11): in mood months, regress returns on beta (high-mood) / -beta (low-mood):
HJM report 1.47 (t = 4.83); the paper 1.63 (t = 5.17).

Fama-MacBeth (slopes x100), controls as Table 5: log ME, log BE/ME, r1, r12_2, r60_13; >= 5 years same-month history.
  T5: Regressions 1-8 (all / mood months / other months / with mood beta) x (all stocks, all-but-microcaps)
  Extended samples: 1963-2024, 2003-2024
  Splits: payers vs non-payers and expected announcement months vs not, within mood / non-mood months
Outputs: data/results/ext7/
"""
import time

import numpy as np
import pandas as pd

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "ext7"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


sm = pd.read_parquet(ROOT / "data" / "factors" / "stock_month.parquet", columns=["permno", "month", "ret"])
months = pd.period_range(sm.month.min(), sm.month.max(), freq="M")
R = sm.pivot(index="month", columns="permno", values="ret").reindex(months)
mkt = R.mean(axis=1)  # equal-weighted market (our universe)

# ---------------------------------------------------------------- mood betas
yr = np.array([m.year for m in months])
mo = np.array([m.month for m in months])
mood_row = np.isin(mo, [1, 3, 9, 10])
for y in np.unique(yr):
    idx = np.where(yr == y)[0]
    if len(idx) == 12:
        order = np.argsort(mkt.values[idx])
        mood_row[idx[order[:2]]] = True   # two lowest market months
        mood_row[idx[order[-2:]]] = True  # two highest
Rv, mv = R.values, mkt.values
betas = {}
for Y in range(int(yr.min()) + 9, int(yr.max()) + 1):
    rows = np.where(mood_row & (yr >= Y - 9) & (yr <= Y))[0]
    y_ = Rv[rows]
    x_ = np.broadcast_to(mv[rows][:, None], y_.shape)
    ok = ~np.isnan(y_)
    n = ok.sum(0)
    xm = np.where(ok, x_, 0).sum(0) / np.maximum(n, 1)
    ym = np.where(ok, y_, 0).sum(0) / np.maximum(n, 1)
    cov = np.where(ok, (x_ - xm) * (y_ - ym), 0).sum(0)
    var = np.where(ok, (x_ - xm) ** 2, 0).sum(0)
    b = np.where((n >= 10) & (var > 0), cov / np.where(var > 0, var, 1), np.nan)
    betas[Y] = pd.Series(b, index=R.columns)
B = pd.DataFrame(betas).T  # index: year of estimation
ctrl = {Y: B.reindex([Y - 2, Y - 3, Y - 4, Y - 5]).mean() for Y in range(int(yr.min()), int(yr.max()) + 1)}
MB = pd.DataFrame(ctrl).T.stack().rename("mood_beta").reset_index()
MB.columns = ["year", "permno", "mood_beta"]
log(f"mood betas: {B.notna().sum().sum():,} stock-years")

# ---------------------------------------------------------------- panel
P = pd.read_parquet(ROOT / "data" / "results" / "ext1" / "panel.parquet",
                    columns=["permno", "month", "year", "ret", "logme", "log_bm", "r1", "r12_2", "same", "other",
                             "micro", "payer"])
LR = np.log1p(R.fillna(0)).where(R.notna())
r60 = np.expm1(LR.shift(13).rolling(48, min_periods=36).sum()).stack(future_stack=True).rename("r60_13").reset_index()
r60.columns = ["month", "permno", "r60_13"]
P = P.merge(r60, on=["month", "permno"], how="left").merge(MB, on=["year", "permno"], how="left")
ea = pd.read_parquet(ROOT / "data" / "results" / "ext4" / "panel.parquet", columns=["permno", "month", "exp_ea"])
P = P.merge(ea, on=["permno", "month"], how="left")
P["cal"] = P.month.dt.month
P["mood"] = P.cal.isin([1, 3, 9, 10])
P["mood_sign"] = np.select([P.cal.isin([1, 3]), P.cal.isin([9, 10])], [1.0, -1.0], 0.0)
P["signed_beta"] = P.mood_beta * P.mood_sign
P.to_parquet(OUT / "panel.parquet", index=False)
log(f"panel {len(P):,}")


def fm(df, xs, y="ret", min_n=30):
    rows = []
    for m, g in df.groupby("month"):
        g = g.dropna(subset=[y] + xs)
        if len(g) < min_n:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, g[y].values, rcond=None)
        rows.append(dict(zip(["const"] + xs, b * 100), month=m, n=len(g)))
    Bm = pd.DataFrame(rows).set_index("month")
    res = pd.DataFrame({x: (Bm[x].mean(), Bm[x].mean() / Bm[x].std() * np.sqrt(len(Bm))) for x in xs}, index=["coef", "t"]).T
    res.attrs["months"], res.attrs["avg_n"] = len(Bm), Bm.n.mean()
    return res


def stack(results):
    frames = []
    for lab, r in results.items():
        s = pd.concat([r.coef.rename("coef"), r.t.rename("t")], axis=1).stack()
        s.loc[("months", "coef")], s.loc[("avg N", "coef")] = r.attrs["months"], round(r.attrs["avg_n"])
        frames.append(s.rename(lab))
    return pd.concat(frames, axis=1)


X5 = ["logme", "log_bm", "r1", "r12_2", "r60_13", "same", "other"]

# HJM check: mood months only, 1963-2016, signed beta (beta in Jan/Mar, -beta in Sep/Oct)
chk = P[P.year.between(1963, 2016) & P.mood]
hjm = stack({"signed mood beta only": fm(chk, ["signed_beta"])})
hjm.to_parquet(OUT / "hjm_check.parquet")
log(f"HJM check: {hjm.loc[('signed_beta', 'coef')].iloc[0]:.2f} (t {hjm.loc[('signed_beta', 't')].iloc[0]:.2f}); paper 1.63 (5.17)")

for pname, (a, b) in {"1963-2016": (1963, 2016), "1963-2024": (1963, 2024), "2003-2024": (2003, 2024)}.items():
    S = P[P.year.between(a, b)]
    res = {}
    for samp, lab in [(S, "All stocks"), (S[~S.micro], "All-but-microcaps")]:
        res[f"{lab}: all months"] = fm(samp, X5)
        res[f"{lab}: Jan, Mar, Sep, Oct"] = fm(samp[samp.mood], X5)
        res[f"{lab}: other months"] = fm(samp[~samp.mood], X5)
        res[f"{lab}: with mood beta"] = fm(samp, X5 + ["mood_beta"])
    stack(res).to_parquet(OUT / f"t5_{pname.replace('-', '_')}.parquet")
    log(f"Table 5 done {pname}")

# splits: payers / announcement months within mood and non-mood months
res = {}
S = P[P.year.between(1963, 2024)]
for grp, g in [("Payers", S[S.payer == 1]), ("Non-payers", S[S.payer == 0])]:
    for mlab, mm in [("mood months", True), ("other months", False)]:
        res[f"{grp}, {mlab}"] = fm(g[g.mood == mm], X5)
S = P[P.year.between(1975, 2024) & P.exp_ea.notna()]
for grp, g in [("Exp-announcement", S[S.exp_ea == 1]), ("No announcement", S[S.exp_ea == 0])]:
    for mlab, mm in [("mood months", True), ("other months", False)]:
        res[f"{grp}, {mlab}"] = fm(g[g.mood == mm], X5)
stack(res).to_parquet(OUT / "splits.parquet")
log("done")
