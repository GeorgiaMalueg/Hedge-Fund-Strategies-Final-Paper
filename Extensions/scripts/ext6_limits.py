"""Extension 6: limits to arbitrage, re-tested with measured bid-ask spreads (paper's Table 6 and Table A5).

Proxies (all known at the end of month t-1):
  size     log ME
  ivol     std of residuals from a Fama-French 3-factor regression on daily returns in month t-1 (>= 15 days)
  io_adj   size-adjusted institutional ownership (Nagel 2005): residual of a monthly cross-sectional regression
           of logit(IO) on log ME and log ME^2. IO = 13F institutional shares / shares outstanding (capped at 1,
           0 if not held), from the quarter-end report two to four months earlier (filing lag).
  spread   Extension 2 half-spread (measured effective spreads from 2003; Hasbrouck Gibbs estimates before)

Table 6 replication: Fama-MacBeth with all regressors converted to cross-sectional z-scores (slopes x100);
controls BE/ME, r1, r12_2, r60_13; interactions = z(proxy) x z(signal). 1980-04 to 2016-12 as in the paper.
Our additions: the spread and its interactions; 1980-2024 and 2003-2024 (measured spreads) samples.
Table A5-style conditional sorts: sort on a proxy (size: micro/small/large at NYSE 20th/50th percentiles;
others: quintiles), then within each group into quintiles of same - other; equal-weighted Q5 - Q1 returns.

Outputs: data/results/ext6/
"""
import time

import numpy as np
import pandas as pd

from massive_client import ROOT

CRSP = ROOT / "data" / "crsp"
OUT = ROOT / "data" / "results" / "ext6"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- idiosyncratic volatility
def ivol_year(d, ff):
    """Per permno-month residual std from an FF3 regression on daily excess returns (>= 15 days)."""
    d = d.merge(ff, left_on="date", right_index=True, how="inner").dropna(subset=["ret"])
    d["y"] = d.ret - d.RF
    d["one"] = 1.0
    names = ["one", "MKTRF", "SMB", "HML"]
    T = {"yy": d.y ** 2}
    for i, a in enumerate(names):
        T[f"y_{a}"] = d.y * d[a]
        for b in names[i:]:
            T[f"x_{a}_{b}"] = d[a] * d[b]
    T = pd.DataFrame(T)
    T["permno"], T["month"] = d.permno.values, d.date.dt.to_period("M").values
    S = T.groupby(["permno", "month"]).sum()
    k = len(names)
    XtX = np.zeros((len(S), k, k))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            XtX[:, i, j] = S[f"x_{a}_{b}" if i <= j else f"x_{b}_{a}"].values
    Xty = np.stack([S[f"y_{a}"].values for a in names], axis=1)
    n = S["x_one_one"].values
    ok = n >= 15
    beta = np.full((len(S), k), np.nan)
    beta[ok] = np.linalg.solve(XtX[ok], Xty[ok][..., None])[..., 0]
    sse = S["yy"].values - np.einsum("ij,ij->i", np.nan_to_num(beta), Xty)
    iv = np.sqrt(np.maximum(sse, 0) / np.maximum(n - k, 1))
    return pd.Series(np.where(ok, iv, np.nan), index=S.index, name="ivol")


f_iv = OUT / "ivol.parquet"
if not f_iv.exists():
    ff = pd.read_parquet(ROOT / "data" / "french" / "ff3_daily.parquet")
    parts = []
    for y in range(1980, 2025):
        p = CRSP / ("dsf_ret" if y < 2003 else "dsf") / (f"dsf_ret_{y}.parquet" if y < 2003 else f"dsf_{y}.parquet")
        d = pd.read_parquet(p, columns=["permno", "date", "ret"])
        d["date"] = pd.to_datetime(d.date)
        parts.append(ivol_year(d, ff))
    iv = pd.concat(parts).reset_index()
    iv["month"] = iv.month + 1  # volatility of month t-1 used for month t
    iv.to_parquet(f_iv, index=False)
iv = pd.read_parquet(f_iv)
log(f"ivol: {len(iv):,} stock-months")

# ---------------------------------------------------------------- institutional ownership
io = pd.read_parquet(ROOT / "data" / "tfn" / "io_cusip_rdate.parquet")
io["rdate"] = pd.to_datetime(io.rdate)
nm = pd.read_parquet(CRSP / "msenames.parquet", columns=["permno", "ncusip", "namedt", "nameendt"]).dropna(subset=["ncusip"])
nm[["namedt", "nameendt"]] = nm[["namedt", "nameendt"]].apply(pd.to_datetime)
x = io.merge(nm, left_on="cusip", right_on="ncusip")
x = x[(x.rdate >= x.namedt) & (x.rdate <= x.nameendt.fillna(pd.Timestamp("2099-12-31")))]
x = x.groupby(["permno", "rdate"], as_index=False).inst_shares.sum()
msf = pd.read_parquet(CRSP / "msf.parquet", columns=["permno", "date", "shrout"])
msf["month"] = pd.to_datetime(msf.date).dt.to_period("M")
x["month"] = x.rdate.dt.to_period("M")
x = x.merge(msf[["permno", "month", "shrout"]], on=["permno", "month"], how="left")
x["io"] = (x.inst_shares / (x.shrout * 1000)).clip(upper=1)
qtrs = sorted(x.month.unique())
log(f"13F matched: {len(x):,} permno-quarters, {x.month.min()} to {x.month.max()}")

# ---------------------------------------------------------------- panel
P = pd.read_parquet(ROOT / "data" / "results" / "ext7" / "panel.parquet",
                    columns=["permno", "month", "year", "ret", "logme", "log_bm", "r1", "r12_2", "r60_13",
                             "same", "other", "micro"])
P = P[P.month >= pd.Period("1980-04", "M")]
P = P.merge(iv, on=["permno", "month"], how="left")
# IO from the quarter-end two to four months before month t
m2 = P.month - 2
P["io_q"] = m2 - (m2.dt.month % 3).values  # most recent quarter-end at or before t-2
P = P.merge(x[["permno", "month", "io"]].rename(columns={"month": "io_q"}), on=["permno", "io_q"], how="left")
covered_q = set(x.month.unique())
P.loc[P.io.isna() & P.io_q.isin(covered_q), "io"] = 0.0  # not held by any 13F institution
lo = np.log(P.io.clip(1e-4, 1 - 1e-4) / (1 - P.io.clip(1e-4, 1 - 1e-4)))
P["logit_io"] = lo


def resid(g):
    g = g.dropna(subset=["logit_io", "logme"])
    if len(g) < 30:
        return pd.Series(np.nan, index=g.index)
    X = np.column_stack([np.ones(len(g)), g.logme, g.logme ** 2])
    b, *_ = np.linalg.lstsq(X, g.logit_io.values, rcond=None)
    return pd.Series(g.logit_io.values - X @ b, index=g.index)


P["io_adj"] = P.groupby("month", group_keys=False).apply(resid)
sp = pd.read_parquet(ROOT / "data" / "results" / "ext2" / "stock_spreads.parquet", columns=["permno", "month", "hs_main"])
P = P.merge(sp.rename(columns={"hs_main": "spread"}), on=["permno", "month"], how="left")
P.to_parquet(OUT / "panel.parquet", index=False)
log(f"panel {len(P):,}; coverage ivol {P.ivol.notna().mean():.2f}, io {P.io.notna().mean():.2f}, spread {P.spread.notna().mean():.2f}")


# ---------------------------------------------------------------- Fama-MacBeth with z-scores
def fm_z(df, mains, inter, min_n=50):
    rows = []
    for m, g in df.groupby("month"):
        g = g.dropna(subset=["ret"] + mains)
        if len(g) < min_n:
            continue
        Z = (g[mains] - g[mains].mean()) / g[mains].std()
        cols = {c: Z[c].values for c in mains}
        for p_, s_ in inter:
            cols[f"{p_} x {s_}"] = Z[p_].values * Z[s_].values
        X = np.column_stack([np.ones(len(g))] + list(cols.values()))
        b, *_ = np.linalg.lstsq(X, g.ret.values, rcond=None)
        rows.append(dict(zip(["const"] + list(cols), b * 100), month=m, n=len(g)))
    B = pd.DataFrame(rows).set_index("month")
    xs = [c for c in B.columns if c not in ("const", "n")]
    res = pd.DataFrame({x: (B[x].mean(), B[x].mean() / B[x].std() * np.sqrt(len(B))) for x in xs}, index=["coef", "t"]).T
    res.loc["months"], res.loc["avg N"] = [len(B), np.nan], [B.n.mean(), np.nan]
    return res


CTRL = ["log_bm", "r1", "r12_2", "r60_13", "same", "other"]
LTA = ["logme", "ivol", "io_adj"]
I_LTA = [(p, s) for p in LTA for s in ("same", "other")]
I_SP = [("spread", s) for s in ("same", "other")]
specs = {
    "(1) Table 6, main effects": (CTRL + LTA, []),
    "(2) Table 6, with interactions": (CTRL + LTA, I_LTA),
    "(3) + spread and its interactions": (CTRL + LTA + ["spread"], I_LTA + I_SP),
    "(4) spread only": (CTRL + ["logme", "spread"], I_SP),
}
for pname, (a, b) in {"1980-2016": (1980, 2016), "1980-2024": (1980, 2024), "2003-2024": (2003, 2024)}.items():
    S = P[P.year.between(a, b)]
    res = {}
    for samp, lab in [(S, "All stocks"), (S[~S.micro], "All-but-microcaps")]:
        for k, (mains, inter) in specs.items():
            res[(lab, k)] = fm_z(samp, mains, inter)
    out = pd.concat({k: v for k, v in res.items()}, axis=1)
    out.to_parquet(OUT / f"t6_{pname.replace('-', '_')}.parquet")
    log(f"Table 6 done {pname}")


# ---------------------------------------------------------------- conditional sorts (Table A5 style)
def cond_sorts(S, proxy):
    S = S.dropna(subset=[proxy, "same", "other", "ret"]).copy()
    S["sig"] = S.same - S.other
    if proxy == "logme":
        bp = S[S.micro == False].groupby("month").logme.median()  # noqa: E712
        S = S.join(bp.rename("med"), on="month")
        S["grp"] = np.where(S.micro, "1 micro", np.where(S.logme <= S.med, "2 small", "3 large"))
    else:
        S["grp"] = S.groupby("month")[proxy].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1).astype(str)
    S["q"] = S.groupby(["month", "grp"]).sig.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    pr = S.groupby(["month", "grp", "q"]).ret.mean().unstack("q")
    spread = (pr[5] - pr[1]).unstack("grp") * 100
    rows = {g: {"Q5-Q1 %": spread[g].mean(), "t": spread[g].mean() / spread[g].std() * np.sqrt(spread[g].count())}
            for g in spread}
    hi, lo = spread.columns.max(), spread.columns.min()
    d = (spread[hi] - spread[lo]).dropna()
    rows[f"{hi} - {lo}"] = {"Q5-Q1 %": d.mean(), "t": d.mean() / d.std() * np.sqrt(len(d))}
    return pd.DataFrame(rows).T


res = {}
for pname, (a, b) in {"1980-2016": (1980, 2016), "2003-2024": (2003, 2024)}.items():
    S = P[P.year.between(a, b)]
    for proxy in ["logme", "ivol", "io_adj", "spread"]:
        res[(pname, proxy)] = cond_sorts(S, proxy)
pd.concat(res, names=["period", "proxy", "group"]).to_parquet(OUT / "cond_sorts.parquet")
log("done")
