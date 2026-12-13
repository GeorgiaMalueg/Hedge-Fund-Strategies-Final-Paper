"""Same-month / other-month return signals (Keloharju, Linnainmaa & Nyberg 2021).

All signals are averages of past *cross-sectionally demeaned* returns ("We
cross-sectionally demean returns when computing the averages of past returns").
For a prediction month t and a window of lags [lo, hi]:
  all   = mean of demeaned r over lags lo..hi
  same  = mean over the lags in [lo, hi] that are multiples of 12 (same calendar month)
  other = mean over the remaining lags in [lo, hi]
  diff  = same - other
Table 2 windows: year 1 = lags 1-12, years 2-5 = 13-60, 6-10 = 61-120,
11-15 = 121-180, 16-20 = 181-240. Table 1 / Table 7 use same-month lags
12, 24, ..., 240 and other-month lags 13..240 (skipping the most recent year).

Window sums use running sums over time (and running sums within each calendar-
month residue class for the same-month part), so a window costs O(T x N) memory
and time regardless of its length.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WINDOWS = {"1": (1, 12), "2-5": (13, 60), "6-10": (61, 120), "11-15": (121, 180), "16-20": (181, 240)}


def month_range(lo: int, hi: int) -> np.ndarray:
    p = pd.period_range(pd.Period(f"{lo // 100}-{lo % 100:02d}", "M"),
                        pd.Period(f"{hi // 100}-{hi % 100:02d}", "M"), freq="M")
    return (p.year * 100 + p.month).to_numpy()


def demean_rows(R: np.ndarray) -> np.ndarray:
    """Subtract each month's equal-weighted cross-sectional mean (over available assets)."""
    with np.errstate(invalid="ignore"):
        return R - np.nanmean(R, axis=1, keepdims=True)


@dataclass
class Window:
    all: np.ndarray
    same: np.ndarray
    other: np.ndarray
    n_all: np.ndarray
    n_same: np.ndarray
    n_other: np.ndarray

    @property
    def diff(self) -> np.ndarray:
        return self.same - self.other


class WindowSums:
    """Running sums of a (T x N) demeaned-return matrix for fast window averages.

    Output rows are the prediction months months[first:], i.e. only rows that
    have a full 240-month history inside the matrix.
    """

    def __init__(self, D: np.ndarray, first: int):
        V = ~np.isnan(D)
        X = np.where(V, D, 0.0)
        T, N = X.shape
        self.first = first
        # C[j] = sum of rows 0..j-1  ->  sum rows a..b = C[b+1] - C[a]
        self.C = np.zeros((T + 1, N)); np.cumsum(X, axis=0, out=self.C[1:])
        self.Cn = np.zeros((T + 1, N), dtype=np.int32); np.cumsum(V, axis=0, out=self.Cn[1:])
        # C12[t] = X[t] + X[t-12] + X[t-24] + ...   (same calendar month running sum)
        self.C12 = X.copy()
        self.Cn12 = V.astype(np.int32)
        for t in range(12, T):
            self.C12[t] += self.C12[t - 12]
            self.Cn12[t] += self.Cn12[t - 12]
        self.T = T

    def _range_sum(self, C, lo, hi):
        t = np.arange(self.first, self.T)
        return C[t - lo + 1] - C[t - hi]          # rows t-hi .. t-lo

    def _same_sum(self, C12, j1, j2):
        t = np.arange(self.first, self.T)
        a = C12[t - 12 * j1]
        b_idx = t - 12 * (j2 + 1)
        b = np.where((b_idx >= 0)[:, None], C12[np.maximum(b_idx, 0)], 0)
        return a - b                               # rows t-12*j1, ..., t-12*j2

    def window(self, lo: int, hi: int) -> Window:
        j1, j2 = -(-lo // 12), hi // 12               # same-month lags 12*j1 .. 12*j2
        s_all, n_all = self._range_sum(self.C, lo, hi), self._range_sum(self.Cn, lo, hi)
        s_same, n_same = self._same_sum(self.C12, j1, j2), self._same_sum(self.Cn12, j1, j2)
        s_oth, n_oth = s_all - s_same, n_all - n_same
        with np.errstate(invalid="ignore", divide="ignore"):
            return Window(s_all / n_all, s_same / n_same, s_oth / n_oth, n_all, n_same, n_oth)


def fama_macbeth_univariate(y: np.ndarray, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Monthly cross-sectional OLS slope of y on x (rows = months). Returns slope per month."""
    m = mask & np.isfinite(x) & np.isfinite(y)
    n = m.sum(1).astype(float)
    xm, ym = np.where(m, x, 0.0), np.where(m, y, 0.0)
    sx, sy = xm.sum(1), ym.sum(1)
    sxx, sxy = (xm * xm).sum(1), (xm * ym).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (sxy - sx * sy / n) / (sxx - sx * sx / n)
    b[n < 3] = np.nan
    return b


def fm_summary(b: np.ndarray, scale: float = 100.0) -> tuple[float, float, int]:
    """Fama-MacBeth average slope (x scale) and its t-value (plain time-series SE)."""
    b = b[np.isfinite(b)]
    return scale * b.mean(), b.mean() / (b.std(ddof=1) / np.sqrt(len(b))), len(b)
