"""Build the seasonality factors of Keloharju, Linnainmaa & Nyberg (2021), Section 5.1.

ANN  (seasonality)        sort on the average same-month return
NANN (seasonal reversal)  sort on the average other-month return (skips the most recent year);
                          factor = low minus high
AMN  (annual - non-annual) sort on same-month minus other-month

Paper: "HML-like factors that first sort stocks into six portfolios by market
capitalization and the sorting variable ... using monthly rebalancing. The return
on this factor is the difference between the value-weighted returns on the two
high-average portfolios and the two low-average portfolios." Signals are averages
of cross-sectionally demeaned returns using up to 20 years of history:
same-month lags 12, 24, ..., 240; other-month lags 13..240 that are not
multiples of 12.

HML-like construction (Fama-French): at the end of month t-1, size breakpoint =
NYSE median ME; signal breakpoints = NYSE 30th and 70th percentiles; six
value-weighted portfolios (weights = ME at t-1) held over month t;
factor = 1/2 (Small High + Big High) - 1/2 (Small Low + Big Low).

Minimum history (not stated for the factors; --rule):
  table1  >= 5 of the 20 same-month returns (Table 1: "at least five years of
          historical same-month returns") and >= 1 other-month return   <- default
  any     >= 1 same-month and >= 1 other-month return
  full    all 229 returns at lags 12..240

Output: data/processed/seasonal_factors.parquet  (ym, ANN, NANN, AMN, the six
portfolio returns per factor, and stock counts), predicted months 1946-01 .. 2024-12.

Run: .venv/bin/python src/factors.py [--rule table1]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signals import WindowSums, demean_rows, month_range  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MONTHS = month_range(192601, 202412)
H = 240                                   # first predicted month = 1946-01 (20 years of history)


def load(panel: Path):
    cols = ["permno", "ym", "ret", "me", "exchcd", "in_universe"]
    p = pd.read_parquet(panel, columns=cols)
    p = p[p["in_universe"] & p["ym"].between(MONTHS[0], MONTHS[-1])]
    permnos = np.sort(p["permno"].unique())
    c = np.searchsorted(permnos, p["permno"].to_numpy())
    r = np.searchsorted(MONTHS, p["ym"].to_numpy())
    R = np.full((len(MONTHS), len(permnos)), np.nan)
    R[r, c] = p["ret"].to_numpy(float)
    ME = np.full(R.shape, np.nan, dtype=np.float32)
    ME[r, c] = p["me"].to_numpy(np.float32)
    NYSE = np.zeros(R.shape, dtype=bool)
    NYSE[r, c] = (p["exchcd"] == 1).to_numpy()
    return R, ME, NYSE


def signals(R: np.ndarray, rule: str):
    ws = WindowSums(demean_rows(R), first=H)
    w = ws.window(12, 240)                # same = lags 12..240 step 12; other = 13..239 non-multiples
    del ws
    ok = (w.n_same >= 1) & (w.n_other >= 1)
    if rule == "table1":
        ok &= w.n_same >= 5
    elif rule == "full":
        ok &= w.n_all == 229
    same = np.where(ok, w.same, np.nan).astype(np.float32)
    other = np.where(ok, w.other, np.nan).astype(np.float32)
    return {"ANN": same, "NANN": other, "AMN": same - other}


def hml_like(sig: np.ndarray, me_lag: np.ndarray, nyse_lag: np.ndarray, ret: np.ndarray, sign: int = 1):
    """One month: 2x3 NYSE-breakpoint sort, value-weighted. Returns factor and six portfolio returns."""
    elig = np.isfinite(sig) & np.isfinite(me_lag) & (me_lag > 0)
    ny = elig & nyse_lag
    if ny.sum() < 20:
        return np.nan, [np.nan] * 6, [0] * 6
    size_bp = np.median(me_lag[ny])
    lo, hi = np.percentile(sig[ny], [30, 70])
    big = me_lag > size_bp
    grp = np.where(sig <= lo, 0, np.where(sig >= hi, 2, 1))   # 0 low, 1 mid, 2 high (FF: <=30th, >=70th)
    has_r = np.isfinite(ret)
    port, counts = [], []
    for s in (False, True):
        for g in (0, 1, 2):
            m = elig & has_r & (big == s) & (grp == g)
            w = me_lag[m].astype(float)
            port.append(np.sum(w * ret[m]) / w.sum() if w.sum() > 0 else np.nan)
            counts.append(int(m.sum()))
    sl, sm, sh, bl, bm, bh = port
    f = 0.5 * (sh + bh) - 0.5 * (sl + bl)
    return sign * f, port, counts


def build(panel: Path, rule: str = "table1") -> pd.DataFrame:
    R, ME, NYSE = load(panel)
    sig = signals(R, rule)
    rows = []
    for i, t in enumerate(range(H, len(MONTHS))):
        rec = {"ym": int(MONTHS[t])}
        for name, s in sig.items():
            f, port, cnt = hml_like(s[i], ME[t - 1], NYSE[t - 1], R[t], sign=-1 if name == "NANN" else 1)
            rec[name] = f
            for lab, v, n in zip(["SL", "SM", "SH", "BL", "BM", "BH"], port, cnt):
                rec[f"{name}_{lab}"] = v
                rec[f"{name}_n{lab}"] = n
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=ROOT / "data/processed/crsp_monthly.parquet")
    ap.add_argument("--rule", choices=["table1", "any", "full"], default="table1")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    df = build(a.panel, a.rule)
    out = a.out or ROOT / "data" / "processed" / ("seasonal_factors.parquet" if a.rule == "table1"
                                                    else f"seasonal_factors_rule-{a.rule}.parquet")
    df.to_parquet(out, index=False)
    s = df[(df.ym >= 196301) & (df.ym <= 201612)]
    for f in ("ANN", "NANN", "AMN"):
        x = 100 * s[f]
        print(f"{f:5s} 1963-2016: mean {x.mean():.2f}  sd {x.std():.2f}  t {x.mean() / x.std() * np.sqrt(len(x)):.2f}")
    print(f"Saved {out.relative_to(ROOT)}: {len(df)} months {df.ym.min()}-{df.ym.max()}")


if __name__ == "__main__":
    main()
