"""Extension 2: trading costs of the seasonality factors.

1. Spreads (half-spreads, measured at the end of month t-1, when the portfolio for month t is formed):
   main      2003-2024: CRSP closing bid/ask on the last trading day of the month x the effective/quoted
             ratio measured from Massive trades that year (ext2_effective.py; interpolated, capped at 1).
             1963-2002: Hasbrouck (2009) Gibbs effective-cost estimates (annual, by PERMNO; public data).
             Daily-data estimators overstate spreads of liquid stocks, so pre-2003 costs are conservative.
   quoted    CRSP closing bid/ask (Nasdaq from 1983, NYSE/AMEX from ~1993). Before 2003, NYSE closing quotes
             include wide after-close quotes and overstate trading-hours spreads 2-3x.
   gibbs     Hasbrouck Gibbs estimates, 1926-2009.
   cs        Corwin-Schultz (2012) high-low estimator from daily ASKHI/BIDLO (negative 2-day estimates set to 0,
             overnight adjustment). Reference only: overstates spreads of liquid stocks several-fold after 2001.
   Missing stock spreads are filled with the median of the stock's NYSE size decile that month.
   Stocks sold after leaving the universe use their most recent past spread (up to 12 months back);
   a month's cost is reported only if spreads cover >= 95% of traded dollars.
2. Strategy weights W (signed, $1 long and $1 short). Base = the paper's 2x3 sort
   (W = 0.5 (SH + BH) - 0.5 (SL + BL), value-weighted within each portfolio; NANN reversed).
3. Turnover: positions drift with returns between rebalances. Drifted weight of stock i at the end
   of month t-1 is W_i (1 + r_i) / (1 + R_side), each side (long, short) renormalized to its target
   size. Trades at the end of t-1 = |W_t - drifted W_{t-1}|; turnover = sum of |trades|.
4. Cost_t = sum_i |trade_i| x half-spread_i; net return = gross - cost.
   Break-even half-spread = mean gross return / mean turnover.
Variants: base; buffer (enter at 30/70, exit at 40/60); large caps only (BH - BL);
large caps + buffer; 50/50 blends with our own momentum (UMD) and value (HML) factors built the same way,
where trades in the same stock net out.

Outputs: data/results/ext2/
"""
import time

import numpy as np
import pandas as pd

from massive_client import ROOT

CRSP = ROOT / "data" / "crsp"
OUT = ROOT / "data" / "results" / "ext2"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


# ================================================================ spreads
def corwin_schultz(df):
    """Monthly average Corwin-Schultz spread per permno from daily high/low."""
    df = df.sort_values(["permno", "date"])
    H, L, C = df.askhi.values.astype(float), df.bidlo.values.astype(float), np.abs(df.prc.values.astype(float))
    ok = (H > 0) & (L > 0) & (H >= L)
    H, L = np.where(ok, H, np.nan), np.where(ok, L, np.nan)
    same = np.r_[df.permno.values[1:] == df.permno.values[:-1], False]
    H1, L1 = np.r_[H[1:], np.nan], np.r_[L[1:], np.nan]
    H1, L1 = np.where(same, H1, np.nan), np.where(same, L1, np.nan)
    # overnight adjustment: shift day t+1 range if it lies entirely above/below day t's close
    up = np.where(L1 > C, L1 - C, 0.0)
    dn = np.where(H1 < C, C - H1, 0.0)
    H1, L1 = H1 - up + dn, L1 - up + dn
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.log(H / L) ** 2 + np.log(H1 / L1) ** 2
        gamma = np.log(np.fmax(H, H1) / np.fmin(L, L1)) ** 2
        k = 3 - 2 * np.sqrt(2)
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        S = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    S = np.where(np.isfinite(S), np.maximum(S, 0), np.nan)
    out = pd.DataFrame({"permno": df.permno.values, "month": df.date.dt.to_period("M").values, "S": S})
    g = out.dropna().groupby(["permno", "month"]).S
    m = g.mean()[g.count() >= 10]
    return (m / 2).rename("hs_cs")


def build_spreads():
    f = OUT / "spreads.parquet"
    if f.exists():
        return pd.read_parquet(f)
    cs = []
    for p in sorted((CRSP / "dsf_hl").glob("dsf_hl_*.parquet")):
        d = pd.read_parquet(p)
        d["date"] = pd.to_datetime(d.date)
        cs.append(corwin_schultz(d))
    cs = pd.concat(cs)
    log(f"Corwin-Schultz: {len(cs):,} permno-months")

    q = []
    files = sorted((CRSP / "dsf_ba").glob("dsf_ba_*.parquet")) + sorted((CRSP / "dsf").glob("dsf_*.parquet"))
    for p in files:
        d = pd.read_parquet(p, columns=["permno", "date", "bid", "ask"])
        d = d[(d.bid > 0) & (d.ask > d.bid)]
        d["date"] = pd.to_datetime(d.date)
        d["hs"] = (d.ask - d.bid) / (d.ask + d.bid)
        d = d[d.hs < 0.5]
        d["month"] = d.date.dt.to_period("M")
        q.append(d.sort_values("date").groupby(["permno", "month"]).hs.last().rename("hs_quoted"))
    q = pd.concat(q)
    log(f"quoted: {len(q):,} permno-months")

    sp = pd.concat([cs, q], axis=1).reset_index()
    sp.columns = ["permno", "month", "hs_cs", "hs_quoted"]

    eff = pd.read_parquet(ROOT / "data" / "massive" / "effective_sample.parquet")
    r = eff.groupby(eff.date.dt.year).ratio.median().clip(upper=1)
    years = np.arange(1925, 2025)
    ratio = pd.Series(np.interp(years, r.index.values, r.values), index=years)  # flat 1.0 before 2004
    sp["eff_ratio"] = sp.month.dt.year.map(ratio)
    sp.to_parquet(f, index=False)
    ratio.to_frame("eff_ratio").to_parquet(OUT / "eff_ratio.parquet")
    return sp


# ================================================================ panel
sm = pd.read_parquet(ROOT / "data" / "factors" / "stock_month.parquet")
ext = pd.read_parquet(ROOT / "data" / "results" / "ext1" / "panel.parquet", columns=["permno", "month", "r12_2", "log_bm"])
sm = sm.merge(ext, on=["permno", "month"], how="left")
sm = sm[(sm.n_same >= 5) & sm.me_lag.notna() & sm.ret.notna()].copy()
sm["month"] = sm.month.astype("period[M]")
log(f"universe: {len(sm):,} stock-months")

sp = build_spreads()
sp = sp.assign(month=sp.month + 1)  # spread at end of t-1 applies to trades for month t
sm = sm.merge(sp, on=["permno", "month"], how="left")
# fill missing spreads with the NYSE size-decile median in that month
dec_bp = sm[sm.exch_lag == 1].groupby("month").me_lag.quantile(np.arange(0.1, 1.0, 0.1)).unstack()
sm = sm.join(dec_bp, on="month")
sm["size_dec"] = (sm.me_lag.values[:, None] > sm[dec_bp.columns].values).sum(axis=1)
sm = sm.drop(columns=dec_bp.columns)

# Hasbrouck (2009) Gibbs effective-cost estimates (annual, by PERMNO, 1926-2009; c = half-spread in log price)
gb = pd.read_parquet(ROOT / "data" / "hasbrouck" / "gibbs.parquet", columns=["permno", "year", "c"])
sm["year"] = sm.month.dt.year
sm = sm.merge(gb.rename(columns={"c": "hs_gibbs"}), on=["permno", "year"], how="left")
# main measure: measured effective spreads from 2003 (CRSP closing quotes x Massive effective/quoted ratio);
# Gibbs estimates before 2003 (CRSP closing quotes before 2003 include wide after-close NYSE quotes)
sm["hs_main"] = np.where(sm.year >= 2003, sm.hs_quoted * sm.eff_ratio, sm.hs_gibbs)
for c in ["hs_cs", "hs_quoted", "hs_gibbs", "hs_main"]:
    sm[c + "_filled"] = sm[c].isna()
    sm[c] = sm[c].fillna(sm.groupby(["month", "size_dec"])[c].transform("median"))
log("spreads merged")
MEASURES = ("hs_main", "hs_quoted", "hs_gibbs", "hs_cs")


# ================================================================ weights
def sort_weights(df, signal, buffer=False, big_only=False):
    """Signed weights (long side sums to +1, short side to -1) for each month; high-minus-low."""
    d = df.dropna(subset=[signal])
    nyse = d[d.exch_lag == 1]
    q = nyse.groupby("month")[signal].quantile([0.3, 0.4, 0.6, 0.7]).unstack()
    q.columns = ["p30", "p40", "p60", "p70"]
    q["size_bp"] = nyse.groupby("month").me_lag.median()
    d = d.join(q, on="month").dropna(subset=["size_bp"])
    d["big"] = d.me_lag > d.size_bp
    if not buffer:
        d["bin"] = np.select([d[signal] <= d.p30, d[signal] >= d.p70], ["L", "H"], "M")
    else:
        bins, prev = [], {}
        for m, g in d.groupby("month", sort=True):
            pv = g.permno.map(prev).fillna("M").values
            s = g[signal].values
            b = np.where(s >= g.p70.values, "H", np.where(s <= g.p30.values, "L", "M"))
            b = np.where((pv == "H") & (s >= g.p60.values), "H", b)
            b = np.where((pv == "L") & (s <= g.p40.values), "L", b)
            bins.append(pd.Series(b, index=g.index))
            prev = dict(zip(g.permno.values, b))
        d["bin"] = pd.concat(bins)
    d = d[d.bin != "M"]
    if big_only:
        d = d[d.big]
    d["port"] = np.where(d.big, "B", "S") + d.bin
    d["w"] = d.me_lag / d.groupby(["month", "port"]).me_lag.transform("sum")
    n_ports = 1 if big_only else 2
    d["W"] = np.where(d.bin == "H", 1, -1) * d.w / n_ports
    return d[["permno", "month", "W"]]


def costs(W, panel, measures=MEASURES):
    """Monthly gross return, turnover and cost for signed weights W (permno, month, W)."""
    X = W.merge(panel[["permno", "month", "ret"] + list(measures)], on=["permno", "month"], how="left")
    X["ret"] = X.ret.fillna(0)
    X["side"] = np.sign(X.W)
    X["contrib"] = X.W * X.ret
    gross = X.groupby("month").contrib.sum()
    # drifted weights at end of month: W(1+r) / (1 + R_side), R_side = side return
    side_ret = (X.W * X.ret).groupby([X.month, X.side]).sum() / X.W.groupby([X.month, X.side]).sum()
    X = X.join(side_ret.rename("R_side"), on=["month", "side"])
    X["W_drift"] = X.W * (1 + X.ret) / (1 + X.R_side)
    drift = X[["permno", "month", "W_drift"]].assign(month=X.month + 1)  # held into next rebalance
    T = W.merge(drift, on=["permno", "month"], how="outer").fillna({"W": 0, "W_drift": 0})
    T = T[T.month.isin(W.month.unique()) & (T.month > W.month.min())]
    T["trade"] = (T.W - T.W_drift).abs()
    sp = panel[["permno", "month"] + list(measures)]
    T = T.merge(sp, on=["permno", "month"], how="left")
    # stocks sold after leaving the universe: use their most recent PAST spread (up to 12 months back)
    miss = T[list(measures)].isna().any(axis=1)
    if miss.any():
        L = T.loc[miss, ["permno", "month"]].copy()
        L["m"] = L.month.dt.year * 12 + L.month.dt.month
        S = sp.dropna().assign(m=lambda x: x.month.dt.year * 12 + x.month.dt.month).drop(columns="month")
        L = pd.merge_asof(L.reset_index().sort_values("m"), S.sort_values("m"), on="m", by="permno",
                          direction="backward", tolerance=12).set_index("index")
        for c in measures:
            T.loc[miss, c] = T.loc[miss, c].fillna(L[c])
    out = pd.DataFrame({"gross": gross, "turnover": T.groupby("month").trade.sum()})
    for c in measures:
        covered = (T.trade * T[c].notna()).groupby(T.month).sum() / T.groupby("month").trade.sum()
        cost = (T.trade * T[c]).groupby(T.month).sum(min_count=1)
        out["cost_" + c[3:]] = cost.where(covered >= 0.95)  # need spreads for 95% of traded dollars
    out.index = out.index.to_timestamp("M")
    return out.iloc[1:]


# ================================================================ run variants
base_sig = {"ANN": ("same", 1), "NANN": ("other", -1), "AMN": ("amn", 1)}
variants = {"base": {}, "buffer": {"buffer": True}, "big": {"big_only": True},
            "big+buffer": {"buffer": True, "big_only": True}}
W_all, res = {}, {}
for f, (sig, sign) in base_sig.items():
    for v, kw in variants.items():
        W = sort_weights(sm, sig, **kw)
        W["W"] *= sign
        W_all[(f, v)] = W
        res[(f, v)] = costs(W, sm)
        log(f"{f} {v}: turnover {res[(f, v)].turnover.mean():.2f}")

for f, sig in [("UMD", "r12_2"), ("HML", "log_bm")]:
    W = sort_weights(sm, sig)
    W_all[(f, "base")] = W
    res[(f, "base")] = costs(W, sm)
    log(f"{f} (own) base: turnover {res[(f, 'base')].turnover.mean():.2f}")

# 50/50 blends with netting at the stock level
for f in base_sig:
    for other in ["UMD", "HML"]:
        Wb = pd.concat([W_all[(f, "base")].assign(W=lambda x: x.W / 2),
                        W_all[(other, "base")].assign(W=lambda x: x.W / 2)])
        Wb = Wb.groupby(["permno", "month"], as_index=False).W.sum()
        Wb = Wb[Wb.W != 0]
        # renormalize each side to 1 so the blend is $1 long / $1 short after netting
        side = np.sign(Wb.W)
        Wb["W"] = Wb.W / Wb.W.abs().groupby([Wb.month, side]).transform("sum")
        res[(f, f"blend {other}")] = costs(Wb, sm)
        log(f"{f} + {other}: turnover {res[(f, f'blend {other}')].turnover.mean():.2f}")

allres = pd.concat({f"{k[0]}|{k[1]}": v for k, v in res.items()}, names=["strategy", "month"]).reset_index()
allres.to_parquet(OUT / "monthly.parquet", index=False)
sm[["permno", "month", "me_lag", "size_dec", "exch_lag", "eff_ratio"] + list(MEASURES)
   + [c + "_filled" for c in MEASURES]].to_parquet(OUT / "stock_spreads.parquet", index=False)
log("done")
