"""Follow-up: is seasonality compensation for seasonal market risk (calendar-month betas)?

The one risk story our tests leave open is the paper's "contrived" case: a stock's risk exposure differs by calendar
month, so it earns a higher premium in its high-beta months. Test it directly.

Seasonal betas (daily CRSP returns 1980-2024; the test period is therefore 1985-2024):
  For each stock-month, sufficient statistics of a Dimson regression of the daily excess return on the market
  excess return and its one-day lag (beta = sum of the two slopes, to limit thin-trading bias). Months need >= 10
  days. Pooling the statistics over the same months as the paper's signals gives
    beta_same   the stock's beta in the same calendar month, lags 12, 24, ..., 240 (>= 5 such months)
    beta_other  the stock's beta in the other months, lags 13-240 excluding annual lags
  Realized beta: the same regression on month t alone (>= 15 days).
Step 1  Are seasonal betas real? Fama-MacBeth of realized beta on beta_same and beta_other; correlation of
        beta_same - beta_other with the return signal same - other.
Step 2  Horse race: Table 1 regressions (log ME, log BE/ME, r1, r12_2, same, other; slopes x100) adding
        beta_same and beta_other, and a version that lets the market premium differ by calendar month:
        prem_same = beta_same x the historical mean market premium in calendar month c (expanding, from 1926),
        prem_other = beta_other x the mean premium of the other 11 calendar months. Same sample in every spec.
Step 3  Size check: the return the seasonal-beta story can explain at most
        = cross-sectional SD of (beta_same - beta_other) x the market premium.
Betas are winsorized at the 1st/99th percentiles each month.
Outputs: data/results/followups/sbeta_*.parquet
"""
import time

import numpy as np
import pandas as pd

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "followups"
CRSP = ROOT / "data" / "crsp"
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def tstat(s):
    s = s.dropna()
    return s.mean() / s.std() * np.sqrt(len(s))


STATS = ["n", "x0", "x1", "y", "x0x0", "x1x1", "x0x1", "x0y", "x1y"]

# ---------------------------------------------------------------- 1. monthly sufficient statistics
f_stats = OUT / "sbeta_month_stats.parquet"
if not f_stats.exists():
    ff = pd.read_parquet(ROOT / "data" / "french" / "ff3_daily.parquet")[["MKTRF", "RF"]]
    ff["MKT_L1"] = ff.MKTRF.shift(1)
    parts = []
    for y in range(1980, 2025):
        p = CRSP / ("dsf_ret" if y < 2003 else "dsf") / (f"dsf_ret_{y}.parquet" if y < 2003 else f"dsf_{y}.parquet")
        d = pd.read_parquet(p, columns=["permno", "date", "ret"]).dropna()
        d["date"] = pd.to_datetime(d.date)
        d = d.merge(ff, left_on="date", right_index=True, how="inner").dropna(subset=["MKT_L1"])
        yv, x0, x1 = (d.ret - d.RF).values, d.MKTRF.values, d.MKT_L1.values
        T = pd.DataFrame({"permno": d.permno.values, "month": d.date.dt.to_period("M").values, "n": 1.0,
                          "x0": x0, "x1": x1, "y": yv, "x0x0": x0 * x0, "x1x1": x1 * x1, "x0x1": x0 * x1,
                          "x0y": x0 * yv, "x1y": x1 * yv})
        parts.append(T.groupby(["permno", "month"]).sum())
    st = pd.concat(parts).reset_index()
    st.to_parquet(f_stats, index=False)
st = pd.read_parquet(f_stats)
log(f"month stats: {len(st):,} stock-months")


def solve(S):
    """Dimson beta (b0 + b1) from stacked sufficient statistics (dict of 1-d arrays)."""
    XtX = np.stack([np.stack([S["n"], S["x0"], S["x1"]], -1),
                    np.stack([S["x0"], S["x0x0"], S["x0x1"]], -1),
                    np.stack([S["x1"], S["x0x1"], S["x1x1"]], -1)], -2)
    Xty = np.stack([S["y"], S["x0y"], S["x1y"]], -1)
    ok = np.linalg.det(XtX) > 1e-18
    b = np.full((len(S["n"]), 3), np.nan)
    b[ok] = np.linalg.solve(XtX[ok], Xty[ok][..., None])[..., 0]
    return b[:, 1] + b[:, 2]


# realized monthly beta
real = st[st.n >= 15].copy()
real["beta_real"] = solve({k: real[k].values for k in STATS})

# ---------------------------------------------------------------- 2. pooled same-month / other-month betas
st = st[st.n >= 10]
months = pd.period_range("1980-01", "2024-12", freq="M")
T_ = len(months)


def shift(M, k):
    out = np.zeros_like(M)
    if k < T_:
        out[k:] = M[:T_ - k]
    return out


def window_cum(M, lo, hi):
    """Sum of M at lags lo..hi (inclusive) for each row, via cumulative sums."""
    C = np.vstack([np.zeros((1, M.shape[1])), np.cumsum(M, axis=0)])  # C[r] = sum of rows < r
    t = np.arange(T_)
    a = np.clip(t - hi, 0, T_)
    b = np.clip(t - lo + 1, 0, T_)
    return C[b] - C[a]


def pooled(chunk):
    """Same-month and other-month pooled betas for one chunk of permnos."""
    permnos = np.sort(chunk.permno.unique())
    W = {k: chunk.pivot(index="month", columns="permno", values=k).reindex(index=months, columns=permnos)
         .fillna(0).values for k in STATS}
    W["v"] = (W["n"] > 0).astype(float)
    same_S, oth_S = {}, {}
    for k in STATS + ["v"]:
        s_ = sum(shift(W[k], 12 * j) for j in range(1, 21))
        same_S[k] = s_
        oth_S[k] = window_cum(W[k], 13, 240) - (s_ - shift(W[k], 12))  # lags 13-240 minus annual lags 24-240
    out = pd.DataFrame(index=pd.MultiIndex.from_product([months, permnos], names=["month", "permno"]))
    for lab, S, minv in [("beta_same", same_S, 5), ("beta_other", oth_S, 36)]:
        ok = S["v"].ravel() >= minv
        b = np.full(ok.size, np.nan)
        b[ok] = solve({k: S[k].ravel()[ok] for k in STATS})
        out[lab] = b
        out[f"nm_{lab}"] = S["v"].ravel()
    return out.dropna(subset=["beta_same", "beta_other"])


allp = np.sort(st.permno.unique())
B = pd.concat([pooled(st[st.permno.isin(c)]) for c in np.array_split(allp, 8)])
B = B.dropna(subset=["beta_same", "beta_other"]).reset_index()
log(f"pooled betas: {len(B):,} stock-months")

# ---------------------------------------------------------------- 3. panel
P = pd.read_parquet(ROOT / "data" / "results" / "ext1" / "panel.parquet",
                    columns=["permno", "month", "ret", "logme", "log_bm", "r1", "r12_2", "same", "other", "n_same",
                             "micro", "year"])
P = P[(P.n_same >= 5) & P.year.between(1985, 2024)]
P = P.merge(B, on=["permno", "month"], how="inner").merge(real[["permno", "month", "beta_real"]], on=["permno", "month"], how="left")
for c in ["beta_same", "beta_other", "beta_real"]:
    lo = P.groupby("month")[c].transform(lambda s: s.quantile(0.01))
    hi = P.groupby("month")[c].transform(lambda s: s.quantile(0.99))
    P[c] = P[c].clip(lo, hi)
# calendar-month market premium, expanding mean of prior years (from 1926)
ffm = pd.read_parquet(ROOT / "data" / "french" / "ff_monthly.parquet")
ffm.index = ffm.index.to_period("M")
mk = ffm.MKTRF
cal_prem = {}
for m in pd.period_range("1985-01", "2024-12", freq="M"):
    past = mk.loc[:m - 1]
    by_cal = past.groupby(past.index.month).mean()
    cal_prem[m] = (by_cal.loc[m.month], by_cal.drop(m.month).mean())
cp = pd.DataFrame(cal_prem, index=["prem_c", "prem_oth"]).T
P = P.join(cp, on="month")
P["prem_same"] = P.beta_same * P.prem_c
P["prem_other"] = P.beta_other * P.prem_oth
P["beta_diff"], P["sig_diff"] = P.beta_same - P.beta_other, P.same - P.other
P.to_parquet(OUT / "sbeta_panel.parquet", index=False)
log(f"panel: {len(P):,} stock-months, {P.month.nunique()} months, avg {len(P) / P.month.nunique():,.0f} stocks")


def fm(df, xs, y="ret", min_n=30, scale=100):
    rows = []
    for m, g in df.groupby("month"):
        g = g.dropna(subset=[y] + xs)
        if len(g) < min_n:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, g[y].values, rcond=None)
        rows.append({**dict(zip(xs, b[1:] * scale)), **{f"sd_{x}": g[x].std() for x in xs}, "month": m, "n": len(g)})
    R = pd.DataFrame(rows).set_index("month")
    lab = "effect of 1 sd (bp/month)" if scale == 100 else "effect of 1 sd (units of y)"
    out = pd.DataFrame({x: {"coef": R[x].mean(), "t": tstat(R[x]),
                            lab: (R[x] * R[f"sd_{x}"]).mean() * (100 if scale == 100 else 1)}
                        for x in xs}).T
    out["months"], out["avg N"] = len(R), R.n.mean()
    return out


# ---------------------------------------------------------------- Step 1
res = {}
for samp, sl in [(P, "all stocks"), (P[~P.micro], "all-but-microcaps")]:
    res[(sl, "realized beta on seasonal betas")] = fm(samp, ["beta_same", "beta_other"], y="beta_real", scale=1)
    res[(sl, "same-month return signal on seasonal betas")] = fm(samp, ["beta_same", "beta_other"], y="same", scale=1)
S1 = pd.concat(res, names=["sample", "regression", "var"])
corr = P.groupby("month").apply(lambda g: g[["beta_diff", "sig_diff"]].corr().iloc[0, 1])
S1.to_parquet(OUT / "sbeta_step1.parquet")
desc = pd.Series({"avg monthly corr(beta_same - beta_other, same - other)": corr.mean(),
                  "t (FM)": tstat(corr),
                  "avg cross-sectional SD of beta_same - beta_other": P.groupby("month").beta_diff.std().mean(),
                  "avg cross-sectional SD of beta_same": P.groupby("month").beta_same.std().mean(),
                  "avg cross-sectional SD of realized beta": P.groupby("month").beta_real.std().mean()})
log("Step 1:\n" + S1.round(3).to_string() + "\n" + desc.round(3).to_string())

# ---------------------------------------------------------------- Step 2
CTRL = ["logme", "log_bm", "r1", "r12_2"]
specs = {"(1) Table 1": CTRL + ["same", "other"],
         "(2) + seasonal betas": CTRL + ["same", "other", "beta_same", "beta_other"],
         "(3) + betas x calendar-month premium": CTRL + ["same", "other", "prem_same", "prem_other"],
         "(4) seasonal betas only": CTRL + ["beta_same", "beta_other"]}
res = {}
for per, (a, b) in {"1985-2024": (1985, 2024), "1985-2016": (1985, 2016)}.items():
    S = P[P.year.between(a, b)].dropna(subset=["beta_same", "beta_other", "prem_same", "same", "other"] + CTRL)
    for samp, sl in [(S, "all stocks"), (S[~S.micro], "all-but-microcaps")]:
        for k, xs in specs.items():
            res[(per, sl, k)] = fm(samp, xs)
S2 = pd.concat(res, names=["period", "sample", "spec", "var"])
S2.to_parquet(OUT / "sbeta_step2.parquet")
show = S2.reset_index()
show = show[show["var"].isin(["same", "other", "beta_same", "beta_other", "prem_same", "prem_other"])]
log("Step 2:\n" + show.round(2).to_string())

# ---------------------------------------------------------------- Step 3
sd_diff = P.groupby("month").beta_diff.std().mean()
same_eff = S2.loc[("1985-2024", "all stocks", "(1) Table 1", "same"), "effect of 1 sd (bp/month)"]
persist = S1.loc[("all stocks", "realized beta on seasonal betas", "beta_same"), "coef"]
dev = (P.prem_c - P.prem_oth).abs().mean()
S3 = pd.Series({"SD of estimated beta_same - beta_other": sd_diff,
                "  x 0.5% premium (bp/month), naive upper bound": sd_diff * 0.5 * 100,
                "  x avg |calendar-month premium deviation| (bp/month), naive": sd_diff * dev * 1e4,
                "persistence: realized beta on beta_same (FM slope)": persist,
                "SD of persistent seasonal beta (persistence x SD)": persist * sd_diff,
                "  x 0.5% premium (bp/month)": persist * sd_diff * 0.5 * 100,
                "  x avg |calendar-month premium deviation| (bp/month)": persist * sd_diff * dev * 1e4,
                "same-month signal: effect of 1 sd (bp/month)": same_eff})
S3.rename("value").to_frame().to_parquet(OUT / "sbeta_step3.parquet")
log("Step 3:\n" + S3.round(3).to_string())
log("done")
