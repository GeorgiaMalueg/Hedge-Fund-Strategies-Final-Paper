"""Extension 5: is the reversal of seasonalities perfect? (paper Section 2, Eqs. 9-13, Figs. 2-3)

Model (monthly returns, stocks i, calendar month m(t)):
  r_it = mu_{i,m(t)} + eps_it                                              (9)
  mu^e_{i,m} ~ N(0, s^2), m = 1..12;  mu_{i,m} = mu^e_{i,m} - phi * mean_m(mu^e_{i,m})   (10-11, generalized)
     phi = 1: the paper's perfect adding-up (seasonalities fully reverse within the year)
     phi = 0: no reversal; phi in between: that fraction reverses.
     s^2 is set so that Var(mu_{i,m}) = sigma_mu^2 for any phi: s^2 = sigma_mu^2 / (1 - (2 phi - phi^2) / 12).
  eps_it = sum_{k=13}^{120} delta_k xi_{i,t-k} + xi_it, xi ~ N(0, sigma_xi^2), delta_k = min(dbar + k*gamma, 0)   (12)
Simulated data keep the dimensions of the actual data (each stock's months alive in CRSP, 1963-2016).

Moments (as in Section 2.3): mean cross-sectional variance of returns; univariate Fama-MacBeth slopes of r_t on
r_{t-12k}, k = 1..10; and on the average return over months t-12j-11 .. t-12j-1, j = 1..9 (non-annual, skipping
a year). Eq. (13): stocks with >= 10 years of data; cross-sectionally demeaned returns; each stock's average
return in each calendar month regressed on the sum of its other 11 calendar-month averages.

This module provides data moments, the simulator and the moment function; ext5_run.py runs the experiments.
"""
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "ext5"
OUT.mkdir(parents=True, exist_ok=True)
BURN = 120


def load_data(start="1963-01", end="2016-12"):
    sm = pd.read_parquet(ROOT / "data" / "factors" / "stock_month.parquet", columns=["permno", "month", "ret"])
    sm = sm[(sm.month >= pd.Period(start, "M")) & (sm.month <= pd.Period(end, "M"))].dropna(subset=["ret"])
    months = pd.period_range(start, end, freq="M")
    R = sm.pivot(index="month", columns="permno", values="ret").reindex(months)
    return R.values.astype("float32"), np.array([m.month for m in months])


def _cs_slope(Y, X):
    """Monthly cross-sectional OLS slopes of Y on X (both months x stocks, NaN = missing); returns mean slope."""
    ok = ~np.isnan(Y) & ~np.isnan(X)
    n = ok.sum(1)
    Yz, Xz = np.where(ok, Y, 0.0), np.where(ok, X, 0.0)
    my, mx = Yz.sum(1) / np.maximum(n, 1), Xz.sum(1) / np.maximum(n, 1)
    cov = (np.where(ok, (Xz - mx[:, None]) * (Yz - my[:, None]), 0.0)).sum(1)
    var = (np.where(ok, (Xz - mx[:, None]) ** 2, 0.0)).sum(1)
    good = (n >= 30) & (var > 0)
    return np.mean(cov[good] / var[good])


def _lag(A, k):
    out = np.full_like(A, np.nan)
    out[k:] = A[:-k]
    return out


def moments(R):
    """20 calibration moments from a months x stocks return matrix (NaN = not alive)."""
    D = R - np.nanmean(R, axis=1, keepdims=True)
    m = [np.nanmean(np.nanvar(R, axis=1))]
    for k in range(1, 11):
        m.append(_cs_slope(D, _lag(D, 12 * k)))
    V = (~np.isnan(D)).astype(float)
    D0 = np.nan_to_num(D)
    cs = np.vstack([np.zeros((1, D.shape[1])), np.cumsum(D0, axis=0)])
    cn = np.vstack([np.zeros((1, D.shape[1])), np.cumsum(V, axis=0)])
    T = D.shape[0]
    for j in range(1, 10):
        lo, hi = 12 * j + 11, 12 * j + 1  # months t-lo .. t-hi
        X = np.full_like(D, np.nan)
        t = np.arange(lo, T)
        s = cs[t - hi + 1] - cs[t - lo]
        c = cn[t - hi + 1] - cn[t - lo]
        X[lo:] = np.where(c >= 6, s / np.maximum(c, 1), np.nan)
        m.append(_cs_slope(D, X))
    return np.array(m)


def eq13(R, cal_month, min_years=10):
    """Slope of a stock's average calendar-month return on the sum of its other 11 calendar-month averages."""
    D = R - np.nanmean(R, axis=1, keepdims=True)
    nobs = (~np.isnan(D)).sum(0)
    D = D[:, nobs >= 12 * min_years]
    avg = np.vstack([np.nanmean(D[cal_month == mm], axis=0) for mm in range(1, 13)])  # 12 x stocks
    ok = ~np.isnan(avg).any(0)
    avg = avg[:, ok]
    other = avg.sum(0, keepdims=True) - avg
    y, x = avg.ravel(), other.ravel()
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x * x).sum())


def simulate(alive, cal_month, sigma_mu, dbar, gamma, sigma_xi, phi, rng):
    """Simulated returns with the same alive pattern (months x stocks boolean)."""
    T, N = alive.shape
    s2 = sigma_mu ** 2 / (1 - (2 * phi - phi ** 2) / 12)
    mue = rng.normal(0, np.sqrt(s2), size=(12, N))
    mu = mue - phi * mue.mean(0, keepdims=True)
    xi = rng.normal(0, sigma_xi, size=(T + BURN, N))
    k = np.arange(13, 121)
    delta = np.minimum(dbar + k * gamma, 0.0)
    kern = np.zeros(121)
    kern[13:] = delta
    eps = fftconvolve(xi, kern[:, None], mode="full", axes=0)[: T + BURN] + xi
    eps = eps[BURN:]
    R = mu[cal_month - 1] + eps
    return np.where(alive, R, np.nan)


if __name__ == "__main__":
    import time
    t = time.time()
    R, cal = load_data()
    dm = moments(R)
    e13 = eq13(R, cal)
    pd.Series(np.r_[dm, e13], index=["cs_var"] + [f"annual_{k}" for k in range(1, 11)]
              + [f"nonannual_{j}" for j in range(1, 10)] + ["eq13"]).to_frame("data").to_parquet(OUT / "data_moments.parquet")
    print(f"data: {R.shape}, {time.time() - t:.0f}s")
    print("cs variance:", round(dm[0], 5), "| annual slopes:", np.round(dm[1:11], 4))
    print("non-annual slopes:", np.round(dm[11:], 4))
    print(f"Eq. (13) slope: {e13:.4f} (paper -0.057)")
    t = time.time()
    rng = np.random.default_rng(0)
    S = simulate(~np.isnan(R), cal, 0.01, -0.001, 0.0, 0.137, 1.0, rng)
    sm_ = moments(S)
    print(f"one simulation + moments: {time.time() - t:.1f}s; eq13 = {eq13(S, cal):.4f}")
