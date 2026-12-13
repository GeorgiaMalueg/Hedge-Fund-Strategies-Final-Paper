"""Build the seasonality factors (ANN, NANN, AMN) of Keloharju, Linnainmaa & Nyberg (2021).

Steps
1. CRSP monthly returns for ordinary common shares (SHRCD 10/11) on NYSE/AMEX/Nasdaq,
   with delisting returns: CRSP DLRET; if missing and performance-related
   (DLSTCD 500, 520-584), -30% for NYSE/AMEX and -55% for Nasdaq.
   2025 comes from CRSP v2 (wrds_pull_v2.py), whose MTHRET already includes delisting returns.
2. Cross-sectionally demean returns each month.
3. Signals for month t (formed at end of t-1):
     same  = mean demeaned return at lags 12, 24, ..., 240
     other = mean demeaned return at lags 13..240 excluding multiples of 12
     amn   = same - other
4. 2x3 sorts each month: size at NYSE median ME(t-1); signal at NYSE 30th/70th pct.
   Value-weighted by ME(t-1), rebalanced monthly.
     ANN  = (SH + BH)/2 - (SL + BL)/2   on same
     NANN = (SL + BL)/2 - (SH + BH)/2   on other
     AMN  = (SH + BH)/2 - (SL + BL)/2   on amn

Outputs (data/factors/):
  stock_month.parquet         panel with returns, ME, signals
  factors_min{K}.parquet      monthly factor and 6-portfolio returns
  holdings_min{K}.parquet     permno-month portfolio assignment and weight within portfolio
K = minimum number of same-month observations (years of history) required.
"""
import sys
import time

import numpy as np
import pandas as pd

from massive_client import ROOT

CRSP = ROOT / "data" / "crsp"
OUT = ROOT / "data" / "factors"
OUT.mkdir(parents=True, exist_ok=True)
MAX_YEARS = 20


def load_panel():
    msf = pd.read_parquet(CRSP / "msf.parquet",
                          columns=["permno", "date", "ret", "prc", "shrout", "shrcd", "exchcd"])
    msf["month"] = pd.to_datetime(msf.date).dt.to_period("M")
    msf = msf.drop_duplicates(["permno", "month"])

    dl = pd.read_parquet(CRSP / "msedelist.parquet")
    dl = dl[dl.dlstcd > 100].copy()  # 100 = still active
    dl["month"] = pd.to_datetime(dl.dlstdt).dt.to_period("M")
    dl = dl.drop_duplicates("permno", keep="last")

    # Delisting month may have no msf row: add one, carrying the last exchange code
    last = msf.sort_values("month").groupby("permno").tail(1)[["permno", "exchcd", "shrcd"]]
    extra = dl.merge(msf[["permno", "month"]], on=["permno", "month"], how="left", indicator=True)
    extra = extra[extra._merge == "left_only"][["permno", "month"]].merge(last, on="permno")
    msf = pd.concat([msf, extra], ignore_index=True)

    msf = msf.merge(dl[["permno", "month", "dlret", "dlstcd"]], on=["permno", "month"], how="left")
    perf = msf.dlstcd.eq(500) | msf.dlstcd.between(520, 584)
    impute = np.where(msf.exchcd.isin([1, 2]), -0.30, -0.55)
    dlret = msf.dlret.where(msf.dlret.notna(), np.where(perf, impute, np.nan))
    msf["ret_adj"] = np.where(msf.ret.notna() & dlret.notna(), (1 + msf.ret) * (1 + dlret) - 1,
                              msf.ret.where(msf.ret.notna(), dlret))
    msf["me"] = msf.prc.abs() * msf.shrout / 1000  # $ millions
    msf.loc[msf.me <= 0, "me"] = np.nan
    msf = msf[["permno", "month", "ret_adj", "me", "exchcd"]].rename(columns={"ret_adj": "ret"})

    # Extend with CRSP v2 (CIZ) for 2025: MTHRET already includes delisting returns
    v2f = CRSP / "msf_v2_2024_2025.parquet"
    if v2f.exists():
        v2 = pd.read_parquet(v2f)
        v2["month"] = pd.to_datetime(v2.date).dt.to_period("M")
        v2 = v2[v2.month > msf.month.max()].drop_duplicates(["permno", "month"])
        v2["me"] = v2.prc.abs() * v2.shrout / 1000
        v2.loc[v2.me <= 0, "me"] = np.nan
        msf = pd.concat([msf, v2[["permno", "month", "ret", "me", "exchcd"]]], ignore_index=True)
    return msf


def add_signals(p):
    R = p.pivot(index="month", columns="permno", values="ret")
    R = R.reindex(pd.period_range(R.index.min(), R.index.max(), freq="M"))
    D = R.sub(R.mean(axis=1), axis=0).astype("float32")  # cross-sectional demeaning
    V = D.notna().astype("float32")
    D0 = D.fillna(0)

    same_s = sum(D0.shift(12 * k) for k in range(1, MAX_YEARS + 1))
    same_n = sum(V.shift(12 * k) for k in range(1, MAX_YEARS + 1))
    # lags 13..240 = window of 228 months ending at lag 13
    win = 12 * MAX_YEARS - 12
    all_s = D0.shift(13).rolling(win, min_periods=1).sum()
    all_n = V.shift(13).rolling(win, min_periods=1).sum()
    sm_s = sum(D0.shift(12 * k) for k in range(2, MAX_YEARS + 1))  # same-month lags inside 13..240
    sm_n = sum(V.shift(12 * k) for k in range(2, MAX_YEARS + 1))
    oth_s, oth_n = all_s - sm_s, all_n - sm_n

    same = (same_s / same_n.where(same_n > 0)).stack().rename("same")
    other = (oth_s / oth_n.where(oth_n > 0)).stack().rename("other")
    nsame = same_n.stack().rename("n_same")
    sig = pd.concat([same, other, nsame], axis=1).reset_index()
    sig.columns = ["month", "permno", "same", "other", "n_same"]
    sig["amn"] = sig.same - sig.other
    p = p.merge(sig, on=["month", "permno"], how="left")
    # formation-time ME and exchange (end of t-1)
    p = p.sort_values(["permno", "month"])
    prev = p.groupby("permno")[["me", "exchcd", "month"]].shift(1)
    ok = prev.month == p.month - 1
    p["me_lag"] = prev.me.where(ok)
    p["exch_lag"] = prev.exchcd.where(ok)
    return p


def sort_factor(p, signal, min_years):
    d = p[(p.n_same >= min_years) & p.me_lag.notna() & p[signal].notna() & p.ret.notna()].copy()
    nyse = d[d.exch_lag == 1]
    bp = nyse.groupby("month").agg(size_bp=("me_lag", "median"),
                                   lo=(signal, lambda s: s.quantile(0.3)),
                                   hi=(signal, lambda s: s.quantile(0.7)))
    d = d.join(bp, on="month").dropna(subset=["size_bp"])
    d["size"] = np.where(d.me_lag <= d.size_bp, "S", "B")
    d["bin"] = np.select([d[signal] <= d.lo, d[signal] >= d.hi], ["L", "H"], "M")
    d["port"] = d["size"] + d["bin"]
    d["w"] = d.me_lag / d.groupby(["month", "port"]).me_lag.transform("sum")
    pr = (d.w * d.ret).groupby([d.month, d.port]).sum().unstack()
    n = d.groupby(["month", "port"]).size().unstack()
    hml = (pr.SH + pr.BH) / 2 - (pr.SL + pr.BL) / 2
    return hml, pr, n, d[["permno", "month", "port", "w", "ret", "me_lag"]]


def main(min_years_list=(1, 5)):
    t = time.time()
    p = load_panel()
    print(f"panel {len(p):,} rows ({time.time() - t:.0f}s)", flush=True)
    p = add_signals(p)
    p.to_parquet(OUT / "stock_month.parquet", index=False)
    print(f"signals done ({time.time() - t:.0f}s)", flush=True)

    for k in min_years_list:
        cols, holds = {}, []
        for name, sig, sign in [("ANN", "same", 1), ("NANN", "other", -1), ("AMN", "amn", 1)]:
            hml, pr, n, h = sort_factor(p, sig, k)
            cols[name] = sign * hml
            for c in pr.columns:
                cols[f"{name}_{c}"] = pr[c]
            cols[f"{name}_n"] = n.sum(axis=1)
            holds.append(h.assign(factor=name))
        f = pd.DataFrame(cols)
        f.index = f.index.to_timestamp("M")
        f.index.name = "month"
        f.to_parquet(OUT / f"factors_min{k}.parquet")
        pd.concat(holds).to_parquet(OUT / f"holdings_min{k}.parquet", index=False)

        s = f.loc["1963-01":"2016-12", ["ANN", "NANN", "AMN"]] * 100
        stats = pd.DataFrame({"mean %": s.mean(), "sd %": s.std(),
                              "t": s.mean() / s.std() * np.sqrt(s.count()), "N": s.count()})
        print(f"\nmin {k} year(s) of same-month history, 1963-2016:")
        print(stats.round(2).to_string())
    print("paper:   ANN 0.61 (t 8.37)   NANN 0.45 (t 4.89)   AMN 0.67 (t 9.93)")


if __name__ == "__main__":
    main(tuple(int(a) for a in sys.argv[1:]) or (1, 5))
