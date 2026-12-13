"""Follow-up #1: can the reversal fraction phi be identified with longer-horizon moments?

Ext. 5 showed that with the paper's 20 moments (lags up to 10 years) every phi in [0, 1] fits: the model's
long-term reversals (lags 13-120) produce the same negative non-annual slopes and Eq. (13) slope as seasonal
reversal. But in the model, long-term reversal stops at lag 120, while seasonal reversal (a permanent feature of
mu_{i,m}) affects other-month returns at ALL horizons. Moments at years 11-20 should therefore separate them.

Moments (41): cross-sectional variance; annual-lag slopes, years 1-20; non-annual average-return slopes,
years 2-20; Eq. (13). Weights 1 / ((1 + N/NS) SE^2). Profile J(phi), re-calibrating (sigma_mu, dbar, gamma, sigma_xi).
  Variant A: the paper's model, long-term reversal at lags 13-120.
  Variant B: long-term reversal allowed at lags 13-240 (does identification rely on the 120-month cut-off?).
Simulated panels: the same random third of stocks as Ext. 5. 95% confidence set: J(phi) - min J <= 3.84.
Outputs: data/results/followups/ident_*.parquet
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import fftconvolve

from ext5_sim import _cs_slope, _lag, eq13, load_data
from massive_client import ROOT

OUT = ROOT / "data" / "results" / "followups"
OUT.mkdir(parents=True, exist_ok=True)
YEARS = 20
BURN = 240


def moments41(R):
    D = R - np.nanmean(R, axis=1, keepdims=True)
    m = [np.nanmean(np.nanvar(R, axis=1))]
    for k in range(1, YEARS + 1):
        m.append(_cs_slope(D, _lag(D, 12 * k)))
    V = (~np.isnan(D)).astype("float32")
    cs = np.vstack([np.zeros((1, D.shape[1]), "float32"), np.cumsum(np.nan_to_num(D), axis=0)])
    cn = np.vstack([np.zeros((1, D.shape[1]), "float32"), np.cumsum(V, axis=0)])
    T = D.shape[0]
    for j in range(1, YEARS):
        lo, hi = 12 * j + 11, 12 * j + 1
        X = np.full_like(D, np.nan)
        t = np.arange(lo, T)
        c = cn[t - hi + 1] - cn[t - lo]
        X[lo:] = np.where(c >= 6, (cs[t - hi + 1] - cs[t - lo]) / np.maximum(c, 1), np.nan)
        m.append(_cs_slope(D, X))
    return np.array(m)


def slope_ses(R):
    D = R - np.nanmean(R, axis=1, keepdims=True)

    def series(Y, X):
        ok = ~np.isnan(Y) & ~np.isnan(X)
        n = ok.sum(1)
        Yz, Xz = np.where(ok, Y, 0.0), np.where(ok, X, 0.0)
        my, mx = Yz.sum(1) / np.maximum(n, 1), Xz.sum(1) / np.maximum(n, 1)
        cov = (np.where(ok, (Xz - mx[:, None]) * (Yz - my[:, None]), 0.0)).sum(1)
        var = (np.where(ok, (Xz - mx[:, None]) ** 2, 0.0)).sum(1)
        g = (n >= 30) & (var > 0)
        s = cov[g] / var[g]
        return s.std() / np.sqrt(len(s))

    se = [np.nanstd(np.nanvar(R, axis=1)) / np.sqrt(R.shape[0])]
    for k in range(1, YEARS + 1):
        se.append(series(D, _lag(D, 12 * k)))
    V = (~np.isnan(D)).astype(float)
    cs = np.vstack([np.zeros((1, D.shape[1])), np.cumsum(np.nan_to_num(D), axis=0)])
    cn = np.vstack([np.zeros((1, D.shape[1])), np.cumsum(V, axis=0)])
    T = D.shape[0]
    for j in range(1, YEARS):
        lo, hi = 12 * j + 11, 12 * j + 1
        X = np.full_like(D, np.nan)
        t = np.arange(lo, T)
        c = cn[t - hi + 1] - cn[t - lo]
        X[lo:] = np.where(c >= 6, (cs[t - hi + 1] - cs[t - lo]) / np.maximum(c, 1), np.nan)
        se.append(series(D, X))
    return np.array(se)


R, CAL = load_data()
T, N = R.shape
SIM_COLS = np.sort(np.random.default_rng(2026).choice(N, N // 3, replace=False))
ALIVE = ~np.isnan(R[:, SIM_COLS])
NS = len(SIM_COLS)
NAMES = (["cs_var"] + [f"annual_{k}" for k in range(1, YEARS + 1)]
         + [f"nonannual_{j}" for j in range(1, YEARS)] + ["eq13"])


def sim(x, phi, mue, xi, maxlag):
    smu, dbar, gam, sxi = np.exp(x[0]), x[1] / 100, x[2] / 1e4, np.exp(x[3])
    s2 = smu ** 2 / (1 - (2 * phi - phi ** 2) / 12)
    mu = mue * np.sqrt(s2)
    mu = mu - phi * mu.mean(0, keepdims=True)
    k = np.arange(13, maxlag + 1)
    kern = np.zeros(maxlag + 1, "float32")
    kern[13:] = np.minimum(dbar + k * gam, 0.0)
    e = xi * sxi
    eps = (fftconvolve(e, kern[:, None], mode="full", axes=0)[: T + BURN] + e)[BURN:]
    S = np.where(ALIVE, mu[CAL - 1] + eps, np.nan).astype("float32")
    return np.r_[moments41(S), eq13(S, CAL)]


def job(args):
    variant, phi, target, w = args
    maxlag = 120 if variant == "A" else 240
    rng = np.random.default_rng(0)
    mue = rng.normal(size=(12, NS)).astype("float32")
    xi = rng.normal(size=(T + BURN, NS)).astype("float32")
    n = {"k": 0}
    t0 = time.time()

    def obj(x):
        n["k"] += 1
        J = float(np.sum(w * (sim(x, phi, mue, xi, maxlag) - target) ** 2))
        if n["k"] % 50 == 0:
            print(f"  [{variant} phi={phi:.2f}] {n['k']} sims, {(time.time() - t0) / 60:.0f} min", flush=True)
        return J

    x0 = np.array([np.log(0.0175), -0.53, 0.4, np.log(0.164)])
    r = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 150, "xatol": 1e-3, "fatol": 1e-6})
    m = sim(r.x, phi, mue, xi, maxlag)
    return {"variant": variant, "phi": phi, "J": r.fun, "sigma_mu": np.exp(r.x[0]), "dbar": r.x[1] / 100,
            "gamma": r.x[2] / 1e4, "sigma_xi": np.exp(r.x[3]), "minutes": (time.time() - t0) / 60,
            **{f"m_{nm}": v for nm, v in zip(NAMES, m)}}


if __name__ == "__main__":
    t = time.time()
    dm = np.r_[moments41(R), eq13(R, CAL)]
    se = np.r_[slope_ses(R), pd.read_parquet(ROOT / "data" / "results" / "ext5" / "data_moments.parquet").loc["eq13", "se"]]
    pd.DataFrame({"data": dm, "se": se}, index=NAMES).to_parquet(OUT / "ident_data_moments.parquet")
    print(f"data moments in {time.time() - t:.0f}s", flush=True)
    print("non-annual slopes, years 2-20 (t):",
          " ".join(f"{d:.3f}({d / s:.1f})" for d, s in zip(dm[21:40], se[21:40])), flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "data":
        sys.exit()
    w = 1 / ((1 + N / NS) * se ** 2)
    jobs = [(v, p, dm, w) for v in ["A", "B"] for p in [0.0, 0.25, 0.5, 0.75, 1.0]]
    rows = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(job, jobs):
            rows.append(r)
            print(f"{r['variant']} phi={r['phi']:.2f}: J={r['J']:.2f} ({r['minutes']:.1f} min)", flush=True)
            pd.DataFrame(rows).to_parquet(OUT / "ident_runs.parquet", index=False)
    print("done", flush=True)
