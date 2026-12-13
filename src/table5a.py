"""Replicate Table 5, Panel A of Keloharju, Linnainmaa & Nyberg (2021): monthly regressions
and mood months / mood betas.

Specification = Table 1 regression (3) (all stocks) and (6) (all-but-microcaps):
log(ME), log(BE/ME), r1, r12,2, r60,13, same-month, other-month; Jan 1963 - Dec 2016.
  (1)/(5) all predicted months             (= Table 1 columns 3 and 6)
  (2)/(6) only Jan, Mar, Sep, Oct          (Hirshleifer, Jiang & Meng 2018 mood months)
  (3)/(7) the other eight months
  (4)/(8) all months, adding the mood beta

Mood beta (paper, Section 4.1 and footnotes 11-12, following Hirshleifer et al. 2018):
  * at the end of each year, a CAPM regression of the stock's monthly excess return on
    the CRSP equally weighted index's excess return, using at most ten years of data;
  * the sample "is restricted to the pre-defined high- (January and March) and low-mood
    (September and October) months and, in addition, to the CRSP equally weighted
    index's realized high- and low-mood months" -> per year: Jan, Mar, Sep, Oct plus
    the year's best and worst EW-index months;
  * the regressor is the average of the betas estimated 2, 3, 4 and 5 years earlier.
The EW index here is the equal-weighted return of our CRSP universe (common stocks on
NYSE/Amex/Nasdaq, with delisting returns); RF is Ken French's (May 2020 file).

Built-in check (footnote 11): predicting Jan/Mar returns with the mood beta and Sep/Oct
returns with minus the mood beta gives 1.63 (t 5.17) in the paper.

Not stated (switches, settled against the published table; RMSE of slopes x100 in
columns 4 and 8 / footnote-11 check vs 1.63):
  --months    all4plus (above)        0.195 / 1.60   <- used
              realized2 (better of Jan/Mar + worse of Sep/Oct only), full window: 0.325 / 1.25
              all4 (Jan, Mar, Sep, Oct only), full window:                         0.885 / 1.48
  --min-share share of the possible mood months a beta needs: 0.5 -> 0.195 <- used;
              0.4 -> 0.836, 0.6 -> 0.995, 0.75 -> 0.616, 1.0 -> 0.855 (col. 4's other-month
              slope is sensitive to this threshold)
  --min-betas lagged betas needed for the average: 4 -> 0.195 <- used; 3 -> 0.830; 2 -> 1.220

Run: .venv/bin/python src/table5a.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import table1 as t1  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "reference" / "kln_table5a.csv"
MONTHS, H = t1.MONTHS, t1.H
SPEC = t1.SPECS[3]
MOOD_MONTHS = (1, 3, 9, 10)
VARS = ["logme", "logbm", "r1", "r12_2", "r60_13", "same", "other", "mood"]


def mood_betas(R: np.ndarray, min_share: float, min_betas: int, months: str = "all4plus") -> np.ndarray:
    """Average of mood betas estimated 2-5 years earlier, for prediction rows H.. (months x stocks).

    months: realized2 - per year, the better of Jan/Mar and the worse of Sep/Oct (EW index)
            all4      - per year, all of Jan, Mar, Sep, Oct
            all4plus  - Jan, Mar, Sep, Oct plus the year's best and worst EW-index months
    min_share: share (0-1] of the possible mood months in the 10-year window a beta needs."""
    rf = pd.read_parquet(ROOT / "data/raw/french_2020/ff3__main__monthly.parquet").set_index("date")["RF"]
    rf = rf.reindex(MONTHS).to_numpy(float) / 100
    with np.errstate(invalid="ignore"):
        mkt = np.nanmean(R, axis=1)                       # equal-weighted index
    Rx, mx = R - rf[:, None], mkt - rf
    yrs = MONTHS // 100
    mo = MONTHS % 100
    years = np.arange(yrs[0], yrs[-1] + 1)
    mood_rows = {}
    for y in years:
        jan, mar = np.flatnonzero((yrs == y) & (mo == 1))[0], np.flatnonzero((yrs == y) & (mo == 3))[0]
        sep, octo = np.flatnonzero((yrs == y) & (mo == 9))[0], np.flatnonzero((yrs == y) & (mo == 10))[0]
        hi = jan if mkt[jan] >= mkt[mar] else mar
        lo = sep if mkt[sep] <= mkt[octo] else octo
        if months == "realized2":
            mood_rows[y] = [hi, lo]
        else:
            rows_y = [jan, mar, sep, octo]
            if months == "all4plus":
                yr = np.flatnonzero(yrs == y)
                rows_y += [int(yr[np.argmax(mkt[yr])]), int(yr[np.argmin(mkt[yr])])]
            mood_rows[y] = sorted(set(rows_y))
    beta = {}
    for e in years:                                        # estimated at the end of year e
        rows = [r for y in range(max(years[0], e - 9), e + 1) for r in mood_rows[y]]
        need = int(np.ceil(min_share * sum(len(mood_rows[y]) for y in range(e - 9, e + 1)
                                                                       if y in mood_rows)))
        x, Y = mx[rows][:, None], Rx[rows]
        V = np.isfinite(Y)
        n = V.sum(0)
        X0, Y0 = np.where(V, x, 0.0), np.where(V, Y, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            xm, ym = X0.sum(0) / n, Y0.sum(0) / n
            sxy = (np.where(V, (x - xm) * (Y - ym), 0.0)).sum(0)
            sxx = (np.where(V, (x - xm) ** 2, 0.0)).sum(0)
            b = sxy / sxx
        b[n < need] = np.nan
        beta[e] = b
    out = np.full((len(MONTHS) - H, R.shape[1]), np.nan)
    for i, t in enumerate(range(H, len(MONTHS))):
        y = yrs[t]
        stack = np.vstack([beta[y - k] for k in (2, 3, 4, 5) if (y - k) in beta])
        cnt = np.isfinite(stack).sum(0)
        with np.errstate(invalid="ignore"):
            avg = np.nanmean(stack, 0)
        avg[cnt < min_betas] = np.nan
        out[i] = avg
    return out


def run(min_share: float = 0.5, min_betas: int = 4, months: str = "all4plus",
        panel: Path = ROOT / "data/processed/crsp_monthly.parquet", cache: dict | None = None):
    if cache is not None and "inputs" in cache:
        Y, X, nonmicro, R = cache["inputs"]
    else:
        Y, X, nonmicro, R, _ = t1.stock_inputs(panel, "full", "firm", extra=True)
        if cache is not None:
            cache["inputs"] = (Y, X, nonmicro, R)
    X = dict(X)
    X["mood"] = mood_betas(R, min_share, min_betas, months)
    mo = MONTHS[H:] % 100
    in_mood = np.isin(mo, MOOD_MONTHS)[:, None]
    allm = np.ones_like(nonmicro)
    res = {}
    for base, off in ((allm, 0), (nonmicro, 4)):
        res[1 + off] = t1.fama_macbeth(Y, X, SPEC, base)
        res[2 + off] = t1.fama_macbeth(Y, X, SPEC, base & in_mood)
        res[3 + off] = t1.fama_macbeth(Y, X, SPEC, base & ~in_mood)
        res[4 + off] = t1.fama_macbeth(Y, X, SPEC + ["mood"], base)
    # footnote 11 check: +beta in Jan/Mar, -beta in Sep/Oct, univariate, mood months only
    sign = np.where(np.isin(mo, (1, 3)), 1.0, -1.0)[:, None]
    chk = t1.fama_macbeth(Y, {"sb": X["mood"] * sign}, ["sb"], allm & in_mood)[0]["sb"]
    return res, chk


def table(res) -> pd.DataFrame:
    rows = []
    for v in VARS:
        for stat, k in (("b", 0), ("t", 1)):
            rows.append({"var": v, "stat": stat,
                         **{f"c{c}": res[c][0][v][k] if v in res[c][0] else np.nan for c in range(1, 9)}})
    rows.append({"var": "avgN", "stat": "", **{f"c{c}": res[c][1] for c in range(1, 9)}})
    rows.append({"var": "months", "stat": "", **{f"c{c}": res[c][2] for c in range(1, 9)}})
    return pd.DataFrame(rows)


def fit(ours: pd.DataFrame, cols=range(1, 9)):
    ref = pd.read_csv(REF).set_index(["var", "stat"])
    o = ours.set_index(["var", "stat"])
    d = np.array([o.loc[(v, "b"), f"c{c}"] - ref.loc[(v, "b"), f"c{c}"] for v in VARS for c in cols
                  if np.isfinite(ref.loc[(v, "b"), f"c{c}"])])
    return np.sqrt(np.mean(d ** 2)), np.abs(d).max()


def show(ours: pd.DataFrame) -> str:
    ref = pd.read_csv(REF).set_index(["var", "stat"])
    o = ours.set_index(["var", "stat"])
    lab = {"logme": "log(ME)", "logbm": "log(BE/ME)", "r1": "r1", "r12_2": "r12,2", "r60_13": "r60,13",
           "same": "same-month", "other": "other-month", "mood": "mood beta"}
    lines = ["ours / paper (slope x100; t below)",
             f"{'':12s}" + "".join(f"{f'({c})':>17s}" for c in range(1, 9))]
    for v in VARS:
        b = t = ""
        for c in range(1, 9):
            if np.isfinite(ref.loc[(v, "b"), f"c{c}"]):
                b += f"{o.loc[(v, 'b'), f'c{c}']:8.2f}/{ref.loc[(v, 'b'), f'c{c}']:7.2f} "
                t += f"({o.loc[(v, 't'), f'c{c}']:6.2f})/({ref.loc[(v, 't'), f'c{c}']:6.2f})"[:17].rjust(17)
            else:
                b += f"{'':17s}"; t += f"{'':17s}"
        lines += [f"{lab[v]:12s}{b}", f"{'':12s}{t}"]
    lines.append(f"{'avg N':12s}" + "".join(f"{o.loc[('avgN', ''), f'c{c}']:17.0f}" for c in range(1, 9)))
    lines.append(f"{'months':12s}" + "".join(f"{o.loc[('months', ''), f'c{c}']:17.0f}" for c in range(1, 9)))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-share", type=float, default=0.5)
    ap.add_argument("--min-betas", type=int, default=4)
    ap.add_argument("--months", choices=["all4plus", "realized2", "all4"], default="all4plus")
    a = ap.parse_args()
    res, chk = run(a.min_share, a.min_betas, a.months)
    ours = table(res)
    print(show(ours))
    rmse, mx = fit(ours)
    rmse48, mx48 = fit(ours, (4, 8))
    print(f"\nFit: all columns RMSE {rmse:.3f} (max {mx:.2f}); mood-beta columns (4),(8) RMSE {rmse48:.3f} (max {mx48:.2f})")
    print(f"Footnote 11 check (sign-adjusted mood beta, Jan/Mar/Sep/Oct): {chk[0]:.2f} (t {chk[1]:.2f}) vs paper 1.63 (t 5.17)")
    out = ROOT / "output" / "tables" / "table5a.csv"
    ours.round(4).to_csv(out, index=False)
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
