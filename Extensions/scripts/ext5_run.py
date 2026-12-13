"""Extension 5 experiments (uses ext5_sim.py).

5a  For phi in {0, .25, .5, .75, 1}: calibrate (sigma_mu, dbar, gamma, sigma_xi) by SMM on the paper's 20 moments
    with identity weights (as in the paper), then compute the Eq. (13) slope the calibrated model implies
    (average over 10 fresh simulations). Also: keep the phi = 1 parameters fixed and vary only phi.
5b  Add Eq. (13) as a 21st moment; weight moments by 1 / ((1 + N/NS) * SE^2) (data SE, inflated for simulation
    noise: simulated panels use NS = N/3 randomly chosen stocks); profile J(phi) over a grid, re-calibrating
    the other four parameters at each phi.
    phi_hat = argmin J; 95% CI = {phi : J(phi) - J_min <= 3.84}.
Common random numbers: the same draws are used for every parameter value within a calibration.
Data moment SEs: Fama-MacBeth SEs for slopes and the cross-sectional variance (monthly series);
block bootstrap over years (200 draws) for Eq. (13).
Outputs: data/results/ext5/
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ext5_sim import BURN, OUT, _lag, eq13, load_data, moments, simulate

R, CAL = load_data()
T, N = R.shape
DM = moments(R)  # data moments use ALL stocks
E13 = eq13(R, CAL)
# Simulated panels use a fixed random third of the stocks (each keeps its actual months alive):
# same model and moments, about 3x less memory and time. Simulation noise is accounted for in the
# 5b weights through the factor (1 + N / NS), the standard SMM adjustment for simulated sample size.
SIM_COLS = np.sort(np.random.default_rng(2026).choice(N, N // 3, replace=False))
ALIVE = ~np.isnan(R[:, SIM_COLS])
NS = len(SIM_COLS)


def moment_ses():
    D = R - np.nanmean(R, axis=1, keepdims=True)
    se = [np.nanstd(np.nanvar(R, axis=1)) / np.sqrt(T)]

    def slope_series(Y, X):
        ok = ~np.isnan(Y) & ~np.isnan(X)
        n = ok.sum(1)
        Yz, Xz = np.where(ok, Y, 0.0), np.where(ok, X, 0.0)
        my, mx = Yz.sum(1) / np.maximum(n, 1), Xz.sum(1) / np.maximum(n, 1)
        cov = (np.where(ok, (Xz - mx[:, None]) * (Yz - my[:, None]), 0.0)).sum(1)
        var = (np.where(ok, (Xz - mx[:, None]) ** 2, 0.0)).sum(1)
        g = (n >= 30) & (var > 0)
        return cov[g] / var[g]

    for k in range(1, 11):
        s = slope_series(D, _lag(D, 12 * k))
        se.append(s.std() / np.sqrt(len(s)))
    V = (~np.isnan(D)).astype(float)
    cs = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(D), axis=0)])
    cn = np.vstack([np.zeros((1, N)), np.cumsum(V, axis=0)])
    for j in range(1, 10):
        lo, hi = 12 * j + 11, 12 * j + 1
        X = np.full_like(D, np.nan)
        t = np.arange(lo, T)
        X[lo:] = np.where((cn[t - hi + 1] - cn[t - lo]) >= 6, (cs[t - hi + 1] - cs[t - lo]) / np.maximum(cn[t - hi + 1] - cn[t - lo], 1), np.nan)
        s = slope_series(D, X)
        se.append(s.std() / np.sqrt(len(s)))
    rng = np.random.default_rng(1)
    years = T // 12
    boots = []
    for _ in range(200):
        pick = rng.integers(0, years, years)
        rows = (pick[:, None] * 12 + np.arange(12)).ravel()
        boots.append(eq13(R[rows], CAL[rows]))
    se.append(np.std(boots))
    return np.array(se)


def sim_moments(x, phi, mue, xi, with_e13=False):
    smu, dbar, gam, sxi = np.exp(x[0]), x[1] / 100, x[2] / 1e4, np.exp(x[3])
    s2 = smu ** 2 / (1 - (2 * phi - phi ** 2) / 12)
    mu = mue * np.sqrt(s2)
    mu = mu - phi * mu.mean(0, keepdims=True)
    from scipy.signal import fftconvolve
    k = np.arange(13, 121)
    kern = np.zeros(121)
    kern[13:] = np.minimum(dbar + k * gam, 0.0)
    e = xi * sxi
    eps = (fftconvolve(e, kern[:, None], mode="full", axes=0)[: T + BURN] + e)[BURN:]
    S = np.where(ALIVE, mu[CAL - 1] + eps, np.nan).astype("float32")
    m = moments(S)
    return np.r_[m, eq13(S, CAL)] if with_e13 else m


def calibrate(phi, weights, use_e13, x0, seed=0, maxiter=150):
    rng = np.random.default_rng(seed)
    mue = rng.normal(size=(12, NS)).astype("float32")
    xi = rng.normal(size=(T + BURN, NS)).astype("float32")
    target = np.r_[DM, E13] if use_e13 else DM
    w = weights if use_e13 else np.ones(len(DM))

    state = {"n": 0, "best": np.inf, "t0": time.time()}

    def obj(x):
        m = sim_moments(x, phi, mue, xi, with_e13=use_e13)
        J = float(np.sum(w * (m - target) ** 2))
        state["n"] += 1
        state["best"] = min(state["best"], J)
        if state["n"] % 25 == 0:
            print(f"  [{'5b' if use_e13 else '5a'} phi={phi:.2f}] {state['n']} sims, best J={state['best']:.4g}, "
                  f"{(time.time() - state['t0']) / 60:.0f} min", flush=True)
        return J

    r = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-9})
    return r.x, r.fun


def eq13_fresh(x, phi, n=10):
    vals = []
    for s in range(100, 100 + n):
        rng = np.random.default_rng(s)
        mue, xi = rng.normal(size=(12, NS)).astype("float32"), rng.normal(size=(T + BURN, NS)).astype("float32")
        vals.append(sim_moments(x, phi, mue, xi, with_e13=True)[-1])
    return np.mean(vals), np.std(vals)


X0 = np.array([np.log(0.0155), -0.3, 0.2, np.log(0.15)])


def job(args):
    kind, phi, w = args
    t = time.time()
    x, J = calibrate(phi, w, kind == "5b", X0)
    e, es = eq13_fresh(x, phi)
    return {"kind": kind, "phi": phi, "J": J, "sigma_mu": np.exp(x[0]), "dbar": x[1] / 100, "gamma": x[2] / 1e4,
            "sigma_xi": np.exp(x[3]), "eq13_sim": e, "eq13_sim_sd": es, "minutes": (time.time() - t) / 60}


if __name__ == "__main__":
    f = OUT / "data_moments.parquet"
    if f.exists() and "se" in pd.read_parquet(f):
        se = pd.read_parquet(f)["se"].values  # same data; skip the slow bootstrap
    else:
        se = moment_ses()
    pd.DataFrame({"data": np.r_[DM, E13], "se": se},
                 index=["cs_var"] + [f"annual_{k}" for k in range(1, 11)] + [f"nonannual_{j}" for j in range(1, 10)]
                 + ["eq13"]).to_parquet(OUT / "data_moments.parquet")
    print(f"Eq.13 data {E13:.4f} (bootstrap SE {se[-1]:.4f})", flush=True)
    w = 1 / ((1 + N / NS) * se ** 2)
    print(f"simulating {NS:,} of {N:,} stocks", flush=True)
    jobs = [("5a", p, None) for p in [0.0, 0.25, 0.5, 0.75, 1.0]]
    jobs += [("5b", p, w) for p in [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]]
    rows = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(job, jobs):
            rows.append(r)
            print(f"{r['kind']} phi={r['phi']:.2f}: J={r['J']:.4g} eq13_sim={r['eq13_sim']:.4f} "
                  f"sigma_xi={r['sigma_xi']:.3f} ({r['minutes']:.1f} min)", flush=True)
            pd.DataFrame(rows).to_parquet(OUT / "runs.parquet", index=False)
    # 5a(i): phi = 1 calibration held fixed, vary phi only
    base = [r for r in rows if r["kind"] == "5a" and r["phi"] == 1.0][0]
    xb = np.array([np.log(base["sigma_mu"]), base["dbar"] * 100, base["gamma"] * 1e4, np.log(base["sigma_xi"])])
    fixed = []
    for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
        e, es = eq13_fresh(xb, p)
        fixed.append({"phi": p, "eq13_sim": e, "eq13_sim_sd": es})
    pd.DataFrame(fixed).to_parquet(OUT / "fixed_params.parquet", index=False)
    print("done", flush=True)
