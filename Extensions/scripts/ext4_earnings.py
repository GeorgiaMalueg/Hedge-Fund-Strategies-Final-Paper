"""Extension 4: do earnings-announcement months drive seasonalities?

Announcement dates: Compustat quarterly RDQ linked to PERMNOs (compustat_rdq.py). Coverage is good
from the early 1970s, so the sample starts in 1975.

Variables for month t:
  ea_month   the firm announces earnings in month t (realized)
  exp_ea     the firm announced in t-3, t-6, t-9 or t-12 (ex ante, as with expected dividend months)
  same_na / oth_na   seasonality signals built with the stock's past announcement months dropped

Fama-MacBeth (controls as Table 1: log ME, log BE/ME, r1, r12_2; slopes x100; >= 5 years same-month history):
  T1  predicted month is an expected announcement month vs not
  T2  signals with announcement months dropped (overall and in non-announcement predicted months)
  T3  interactions of the signals with exp_ea
  Fig 5 replication: the other-month signal split into 11 calendar-month components (+1 .. +11) plus Same,
        controls incl. r60_13 (as in the paper); also with past announcement months dropped.
  Monthly event time: demeaned returns around announcement months.

Outputs: data/results/ext4/
"""
import time

import numpy as np
import pandas as pd

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "ext4"
OUT.mkdir(parents=True, exist_ok=True)
MAXY = 20
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


sm = pd.read_parquet(ROOT / "data" / "factors" / "stock_month.parquet", columns=["permno", "month", "ret", "me"])
months = pd.period_range(sm.month.min(), sm.month.max(), freq="M")
R = sm.pivot(index="month", columns="permno", values="ret").reindex(months)
permnos = R.columns
D = R.sub(R.mean(axis=1), axis=0).astype("float32")

rdq = pd.read_parquet(ROOT / "data" / "compustat" / "rdq.parquet", columns=["permno", "rdq"])
rdq["month"] = rdq.rdq.dt.to_period("M")
EA = (rdq.drop_duplicates(["permno", "month"]).assign(v=1.0)
      .pivot(index="month", columns="permno", values="v").reindex(index=months, columns=permnos).fillna(0))
# a stock's announcement history is "known" only once Compustat covers it
covered = rdq.groupby("permno").month.min().reindex(permnos)
first = pd.DataFrame(np.broadcast_to(np.array(months)[:, None], EA.shape), index=months, columns=permnos)
EXP = sum(EA.shift(k) for k in (3, 6, 9, 12)).clip(upper=1)
log("announcement months built")


def avg(Dm, lags):
    V, D0 = Dm.notna().astype("float32"), Dm.fillna(0)
    s = sum(D0.shift(L) for L in lags)
    n = sum(V.shift(L) for L in lags)
    return s / n.where(n > 0), n


same_lags = [12 * j for j in range(1, MAXY + 1)]
oth_lags = [L for L in range(13, 12 * MAXY + 1) if L % 12]
same, nsame = avg(D, same_lags)
other, _ = avg(D, oth_lags)
Dna = D.where(EA == 0)
same_na, nsame_na = avg(Dna, same_lags)
oth_na, _ = avg(Dna, oth_lags)
# Fig 5 components: calendar month c+k (k = 1..11) has lags 12-k + 12j, j = 1..20 (skipping the most recent year)
comp, comp_na = {}, {}
for k in range(1, 12):
    lags = [12 - k + 12 * j for j in range(1, MAXY + 1)]
    comp[k], _ = avg(D, lags)
    comp_na[k], _ = avg(Dna, lags)
LR = np.log1p(R.fillna(0)).where(R.notna())
r60_13 = np.expm1(LR.shift(13).rolling(48, min_periods=36).sum())
log("signals built")

cols = dict(same=same, other=other, n_same=nsame, same_na=same_na, oth_na=oth_na, n_same_na=nsame_na,
            ea_month=EA, exp_ea=EXP, r60_13=r60_13,
            **{f"m{k}": comp[k] for k in comp}, **{f"m{k}_na": comp_na[k] for k in comp_na})
P = pd.concat({k: v.stack(future_stack=True) for k, v in cols.items()}, axis=1)
P.index.names = ["month", "permno"]
P = P.reset_index()
base = pd.read_parquet(ROOT / "data" / "results" / "ext1" / "panel.parquet",
                       columns=["permno", "month", "ret", "logme", "log_bm", "r1", "r12_2", "micro", "payer", "exp_div"])
P = base.merge(P, on=["permno", "month"], how="inner")
P = P.merge(covered.rename("cov_from").reset_index(), on="permno", how="left")
P = P[P.cov_from.notna() & (P.month >= P.cov_from + 12)]  # need a year of announcement history for exp_ea
P["year"] = P.month.dt.year
P = P[P.year.between(1975, 2024)]
P.to_parquet(OUT / "panel.parquet", index=False)
log(f"panel: {len(P):,} stock-months; exp_ea share {P.exp_ea.mean():.2f}; ea_month share {P.ea_month.mean():.2f}")


def fm(df, y, xs, min_n=30):
    rows = []
    for m, g in df.groupby("month"):
        g = g.dropna(subset=[y] + xs)
        if len(g) < min_n:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, g[y].values, rcond=None)
        rows.append(dict(zip(["const"] + xs, b * 100), month=m, n=len(g)))
    B = pd.DataFrame(rows).set_index("month")
    res = pd.DataFrame({x: (B[x].mean(), B[x].mean() / B[x].std() * np.sqrt(len(B))) for x in xs}, index=["coef", "t"]).T
    res.attrs["months"], res.attrs["avg_n"] = len(B), B.n.mean()
    return res


def stack(results):
    frames = []
    for lab, r in results.items():
        s = pd.concat([r.coef.rename("coef"), r.t.rename("t")], axis=1).stack()
        s.loc[("months", "coef")], s.loc[("avg N", "coef")] = r.attrs["months"], round(r.attrs["avg_n"])
        frames.append(s.rename(lab))
    return pd.concat(frames, axis=1)


CTRL = ["logme", "log_bm", "r1", "r12_2"]
BASE = CTRL + ["same", "other"]
P["same_x_exp"], P["other_x_exp"] = P.same * P.exp_ea, P.other * P.exp_ea
for pname, (a, b) in {"1975-2016": (1975, 2016), "1975-2024": (1975, 2024)}.items():
    S = P[P.year.between(a, b)]
    nm = S[~S.micro]
    tag = pname.replace("-", "_")
    res = {}
    for samp, lab in [(S, "all"), (nm, "no micro")]:
        res[f"All months ({lab})"] = fm(samp, "ret", BASE)
        res[f"Exp-announcement month ({lab})"] = fm(samp[samp.exp_ea == 1], "ret", BASE)
        res[f"Other months ({lab})"] = fm(samp[samp.exp_ea == 0], "ret", BASE)
    stack(res).to_parquet(OUT / f"t1_split_{tag}.parquet")

    S2 = S[S.n_same_na >= 5]
    res = {"Total signals (all)": fm(S, "ret", BASE),
           "Announcement months dropped (all)": fm(S2, "ret", CTRL + ["same_na", "oth_na"]),
           "Dropped, non-announcement predicted months": fm(S2[S2.exp_ea == 0], "ret", CTRL + ["same_na", "oth_na"])}
    stack(res).to_parquet(OUT / f"t2_dropped_{tag}.parquet")

    res = {"Exp-announcement interactions (all)": fm(S, "ret", BASE + ["exp_ea", "same_x_exp", "other_x_exp"]),
           "Exp-announcement interactions (no micro)": fm(nm, "ret", BASE + ["exp_ea", "same_x_exp", "other_x_exp"])}
    stack(res).to_parquet(OUT / f"t3_interactions_{tag}.parquet")

    F5 = CTRL + ["r60_13", "same"] + [f"m{k}" for k in range(1, 12)]
    F5na = CTRL + ["r60_13", "same_na"] + [f"m{k}_na" for k in range(1, 12)]
    res = {"All stocks": fm(S, "ret", F5), "All-but-microcaps": fm(nm, "ret", F5),
           "All stocks, announcement months dropped": fm(S2, "ret", F5na),
           "All-but-microcaps, announcement months dropped": fm(S2[~S2.micro], "ret", F5na)}
    stack(res).to_parquet(OUT / f"fig5_{tag}.parquet")
    log(f"FM done {pname}")

# Fig 5 over the paper's own sample (1963-2016) for the replication check (no announcement data needed)
P63 = base[(base.month.dt.year.between(1963, 2016))].merge(
    pd.concat({k: v.stack(future_stack=True) for k, v in
               dict(same=same, r60_13=r60_13, n_same=nsame, **{f"m{k}": comp[k] for k in comp}).items()}, axis=1)
    .rename_axis(["month", "permno"]).reset_index(), on=["permno", "month"])
P63 = P63[P63.n_same >= 5]
F5 = CTRL + ["r60_13", "same"] + [f"m{k}" for k in range(1, 12)]
stack({"All stocks": fm(P63, "ret", F5), "All-but-microcaps": fm(P63[~P63.micro], "ret", F5)}).to_parquet(OUT / "fig5_1963_2016.parquet")
log("Fig 5 replication done")

# monthly event time around announcement months
mi = {m: i for i, m in enumerate(months)}
col = {p: i for i, p in enumerate(permnos)}
ev = rdq.drop_duplicates(["permno", "month"])
ev = ev[ev.permno.isin(col) & (ev.month.dt.year.between(1975, 2024))]
Dv = D.values
out = []
for k in range(-6, 7):
    r_idx = ev.month.map(mi).values + k
    c_idx = ev.permno.map(col).values
    ok = (r_idx >= 0) & (r_idx < len(months))
    vals = np.full(len(ev), np.nan)
    vals[ok] = Dv[r_idx[ok], c_idx[ok]]
    out.append(pd.DataFrame({"k": k, "month": ev.month.values, "ar": vals}))
pd.concat(out).dropna().to_parquet(OUT / "event_monthly.parquet", index=False)
log("done")
