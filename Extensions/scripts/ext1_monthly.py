"""Extension 1 (monthly): do dividends drive return seasonalities?

Dividend data: CRSP msedist, regular cash dividends (DISTCD 1st digit 1 = ordinary,
2nd digit 2 = cash USD, 3rd digit 2-5 = monthly/quarterly/semi-annual/annual;
excludes 1 = unspecified/irregular and 7+ = extra/special). Most common code 1232 = quarterly.

Variables for month t (all known at end of t-1 except div_month):
  div_month     regular cash dividend goes ex in month t (realized)
  exp_div       ex-dividend in t-3, t-6, t-9 or t-12 (Hartzmark & Solomon 2013)
  payer         any regular ex-dividend in t-12..t-1
  dy            trailing 12m dividend yield = sum over t-12..t-1 of (RET - RETX)
  same/other    seasonality signals from total returns (as in the paper)
  same_x/oth_x  same, from price returns (RETX): removes the dividend itself
  same_nd/oth_nd  same, from total returns with the stock's own past ex-dividend months dropped

Fama-MacBeth: monthly cross-sectional OLS of RET on log(ME), r1, r12_2, signals;
all slopes x100 (as in the paper). Stocks need >= 5 years of same-month history (as in Table 1).
Controls follow Table 1: log(ME), log(BE/ME) from Compustat (scripts/compustat_bm.py), r1, r12_2.

Outputs: data/results/ext1/*.parquet
"""
import time

import numpy as np
import pandas as pd

from massive_client import ROOT

CRSP = ROOT / "data" / "crsp"
FAC = ROOT / "data" / "factors"
OUT = ROOT / "data" / "results" / "ext1"
OUT.mkdir(parents=True, exist_ok=True)
MAXY = 20
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- panel
p = pd.read_parquet(FAC / "stock_month.parquet")
msf = pd.read_parquet(CRSP / "msf.parquet", columns=["permno", "date", "retx"])
msf["month"] = pd.to_datetime(msf.date).dt.to_period("M")
p = p.merge(msf.drop_duplicates(["permno", "month"])[["permno", "month", "retx"]],
            on=["permno", "month"], how="left")
p["divret"] = (p.ret - p.retx).where(p.retx.notna())  # dividend yield component of RET

months = pd.period_range(p.month.min(), p.month.max(), freq="M")


def wide(col):
    return p.pivot(index="month", columns="permno", values=col).reindex(months)


R, RX, DIVR, ME = wide("ret"), wide("retx"), wide("divret"), wide("me")
permnos = R.columns

# ---------------------------------------------------------------- dividends
md = pd.read_parquet(CRSP / "msedist.parquet", columns=["permno", "distcd", "divamt", "exdt", "paydt"])
md = md.dropna(subset=["exdt", "distcd"])
d1, d2, d3 = md.distcd // 1000, (md.distcd // 100) % 10, (md.distcd // 10) % 10
reg = md[(d1 == 1) & (d2 == 2) & d3.between(2, 5) & (md.divamt > 0)].copy()
reg["month"] = pd.to_datetime(reg.exdt).dt.to_period("M")
reg["freq"] = (reg.distcd // 10) % 10  # 2 monthly, 3 quarterly, 4 semi-annual, 5 annual
DM = (reg.drop_duplicates(["permno", "month"]).assign(v=1.0)
      .pivot(index="month", columns="permno", values="v")
      .reindex(index=months, columns=permnos).fillna(0))
log(f"regular cash dividends: {len(reg):,}")

EXP = sum(DM.shift(k) for k in (3, 6, 9, 12)).clip(upper=1)
PAYER = DM.shift(1).rolling(12, min_periods=1).max()
DY = DIVR.shift(1).rolling(12, min_periods=1).sum()


# ---------------------------------------------------------------- signals
def signals(X, mask=None):
    D = X.sub(X.mean(axis=1), axis=0).astype("float32")
    if mask is not None:
        D = D.where(mask == 0)
    V, D0 = D.notna().astype("float32"), D.fillna(0)
    ss = sum(D0.shift(12 * k) for k in range(1, MAXY + 1))
    sn = sum(V.shift(12 * k) for k in range(1, MAXY + 1))
    win = 12 * MAXY - 12
    a_s, a_n = D0.shift(13).rolling(win, min_periods=1).sum(), V.shift(13).rolling(win, min_periods=1).sum()
    m_s = sum(D0.shift(12 * k) for k in range(2, MAXY + 1))
    m_n = sum(V.shift(12 * k) for k in range(2, MAXY + 1))
    return ss / sn.where(sn > 0), (a_s - m_s) / (a_n - m_n).where((a_n - m_n) > 0), sn


same, other, nsame = signals(R)
same_x, oth_x, _ = signals(RX)
same_nd, oth_nd, nsame_nd = signals(R, mask=DM)
log("signals built")

# controls
LR = np.log1p(R.fillna(0)).where(R.notna())
r1 = R.shift(1)
r12_2 = np.expm1(LR.shift(2).rolling(11, min_periods=11).sum())
logme = np.log(ME.shift(1))

cols = dict(ret=R, logme=logme, r1=r1, r12_2=r12_2, same=same, other=other, n_same=nsame,
            same_x=same_x, oth_x=oth_x, same_nd=same_nd, oth_nd=oth_nd, n_same_nd=nsame_nd,
            div_month=DM, exp_div=EXP, payer=PAYER, dy=DY, me_lag=ME.shift(1))
P = pd.concat({k: v.stack(future_stack=True) for k, v in cols.items()}, axis=1)
P.index.names = ["month", "permno"]
P = P.reset_index()
P = P[P.ret.notna() & P.logme.notna() & (P.n_same >= 5)]
P = P.merge(p[["permno", "month", "exch_lag"]], on=["permno", "month"], how="left")
nyse20 = P[P.exch_lag == 1].groupby("month").me_lag.quantile(0.2).rename("micro_bp")
P = P.join(nyse20, on="month")
P["micro"] = P.me_lag < P.micro_bp
P["dy"] = P.dy.clip(lower=0).fillna(0)
P["dy"] = P.dy.clip(upper=P.groupby("month").dy.transform(lambda s: s.quantile(0.99)))
P["year"] = P.month.dt.year
bm = pd.read_parquet(ROOT / "data" / "compustat" / "bm.parquet")
P = P.merge(bm.drop_duplicates(["permno", "month"]), on=["permno", "month"], how="left")
P.to_parquet(OUT / "panel.parquet", index=False)
log(f"regression panel: {len(P):,} stock-months, {P.month.min()} to {P.month.max()}")


# ---------------------------------------------------------------- Fama-MacBeth
def fm(df, y, xs, scale=("same", "other", "same_x", "oth_x", "same_nd", "oth_nd"), min_n=30):
    rows = []
    for m, g in df.groupby("month"):
        g = g.dropna(subset=[y] + xs)
        if len(g) < min_n:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, g[y].values, rcond=None)
        rows.append(dict(zip(["const"] + xs, b), month=m, n=len(g)))
    B = pd.DataFrame(rows).set_index("month")
    out = {}
    for x in xs:
        s = B[x] * 100  # all slopes x100, as in the paper
        out[x] = (s.mean(), s.mean() / s.std() * np.sqrt(len(s)))
    res = pd.DataFrame(out, index=["coef", "t"]).T
    res.attrs["months"], res.attrs["avg_n"] = len(B), B.n.mean()
    return res


def stack(results):
    """{label: fm result} -> table with coef and t rows per variable."""
    frames = []
    for lab, r in results.items():
        s = pd.concat([r.coef.rename("coef"), r.t.rename("t")], axis=1).stack()
        s.loc[("months", "coef")], s.loc[("avg N", "coef")] = r.attrs["months"], round(r.attrs["avg_n"])
        frames.append(s.rename(lab))
    return pd.concat(frames, axis=1)


CTRL = ["logme", "log_bm", "r1", "r12_2"]  # as in Table 1 (requires Compustat BE)
BASE = CTRL + ["same", "other"]
periods = {"1963-2016": (1963, 2016), "1963-2024": (1963, 2024), "2004-2024": (2004, 2024)}

for pname, (a, b) in periods.items():
    S = P[P.year.between(a, b)]
    nm = S[~S.micro]
    tag = pname.replace("-", "_")

    # T1: baseline (Table 1, Regressions 2 and 5)
    t1 = stack({"All stocks": fm(S, "ret", BASE), "All-but-microcaps": fm(nm, "ret", BASE)})
    t1.to_parquet(OUT / f"t1_baseline_{tag}.parquet")

    # T2: payers vs non-payers; within payers, expected dividend month vs not
    res = {}
    for samp, lab in [(S, "all"), (nm, "no micro")]:
        pay, non = samp[samp.payer == 1], samp[samp.payer == 0]
        res[f"Payers ({lab})"] = fm(pay, "ret", BASE)
        res[f"Non-payers ({lab})"] = fm(non, "ret", BASE)
        res[f"Payers, exp-div month ({lab})"] = fm(pay[pay.exp_div == 1], "ret", BASE)
        res[f"Payers, other months ({lab})"] = fm(pay[pay.exp_div == 0], "ret", BASE)
    stack(res).to_parquet(OUT / f"t2_payers_{tag}.parquet")

    # T3: signal construction - total returns vs price returns vs dividend months dropped
    res = {}
    for samp, lab in [(S, "all"), (S[S.payer == 1], "payers")]:
        res[f"Total-return signals ({lab})"] = fm(samp, "ret", BASE)
        res[f"Price-return signals ({lab})"] = fm(samp, "ret", CTRL + ["same_x", "oth_x"])
        res[f"Div months dropped ({lab})"] = fm(samp[samp.n_same_nd >= 5], "ret", CTRL + ["same_nd", "oth_nd"])
    # also: LHS price return (removes the dividend from the predicted month too)
    S2 = S.merge(p[["permno", "month", "retx"]], on=["permno", "month"], how="left")
    res["Price-return LHS & signals (all)"] = fm(S2, "retx", CTRL + ["same_x", "oth_x"])
    stack(res).to_parquet(OUT / f"t3_signals_{tag}.parquet")

    # T4: dividend-yield interactions (dy in percent)
    S3 = S.assign(dy=S.dy * 100)
    S3["same_x_dy"], S3["other_x_dy"] = S3.same * S3.dy, S3.other * S3.dy
    S3["same_x_exp"], S3["other_x_exp"] = S3.same * S3.exp_div, S3.other * S3.exp_div
    t4 = stack({
        "DY interactions": fm(S3, "ret", BASE + ["dy", "same_x_dy", "other_x_dy"]),
        "Exp-div interactions": fm(S3, "ret", BASE + ["exp_div", "same_x_exp", "other_x_exp"]),
    })
    t4.to_parquet(OUT / f"t4_interactions_{tag}.parquet")
    log(f"FM done for {pname}")

# ---------------------------------------------------------------- monthly event time
# Demeaned monthly returns around regular quarterly ex-dividend months
D = R.sub(R.mean(axis=1), axis=0)
q = reg[reg.freq == 3].drop_duplicates(["permno", "month"])
q = q[q.permno.isin(permnos)]
ev = []
col = {pn: i for i, pn in enumerate(permnos)}
mi = {m: i for i, m in enumerate(months)}
Dv = D.values
for k in range(-6, 7):
    r_idx = q.month.map(mi).values + k
    c_idx = q.permno.map(col).values
    ok = (r_idx >= 0) & (r_idx < len(months))
    vals = np.full(len(q), np.nan)
    vals[ok] = Dv[r_idx[ok], c_idx[ok]]
    ev.append(pd.DataFrame({"k": k, "month": q.month.values, "permno": q.permno.values, "ar": vals}))
ev = pd.concat(ev).dropna()
ev["year"] = ev.month.dt.year
ev.to_parquet(OUT / "event_monthly.parquet", index=False)
log(f"monthly event study: {q.shape[0]:,} quarterly dividend events")
log("done")
