"""Replicate Table 3 of Keloharju, Linnainmaa & Nyberg (2021): daily Fama-MacBeth regressions.

Predicts each day's cross section of returns (Jan 1963 - Dec 2016, all stocks) with
the average past return over all days, over the same weekday, over the other
weekdays, and same minus other, for windows of years 1, 2-5, 6-10, 11-15, 16-20.
"The same-weekday average is, e.g., the average Monday return during the period
reported in the years column when the regression predicts the cross section of
Monday returns." Slopes x 100; plain Fama-MacBeth t-values over days.

Implementation (memory-light, 69M stock-days on 8.6 GB RAM):
  1. Daily returns of common stocks on NYSE/Amex/Nasdaq (WRDS crsp.dsf), with the
     month's CRSP delisting return (incl. Shumway imputation) compounded into the
     stock's last trading day.
  2. Each day, returns are demeaned across stocks (equal-weighted).
  3. Demeaned returns are summed by stock x calendar month x weekday.
  4. A window for prediction month t is the months t-hi .. t-lo (year 1 = the 12
     months before the current month, years 2-5 = months t-60 .. t-13, ...), i.e.
     the same calendar-month windows as Table 2.
  5. Daily univariate regressions are computed from per-day sums (n, sx, sy, sxx, sxy).

Not stated (switches, settled against the published table; RMSE of the 20 slopes x100):
  --windows  days : years counted back from each day: years 2-5 = (d-5y, d-1y], ...   <- used
             months: calendar-month windows as in Table 2                            1.25
  --skip     year 1 ends N trading days before d (src/validation/table3_sweep.py):
             N=5: year-1 row matches to 0.07 in every cell (RMSE 0.05); table 0.53 <- used
             N=4: year-1 RMSE 0.51; N=7: 1.16; N=3: 1.22; N=0 (includes yesterday): 13.95
             alternatives: year 1 ending 7 calendar days back 0.60; 12 calendar months
             before the current month 0.64; 252-trading-day years 0.73; all windows
             shifted back 5 days 0.48 overall but year 1 worse (kept the simpler rule)
  --rule     full : every trading day in the window has a return                     <- used
             any  : >= 1 same- and other-weekday return (month windows: 5.34 vs 1.34)
  --saturday exclude pre-1953 Saturday returns (month windows: 1.25 vs 1.34 include) <- used
With day windows the t-values also line up (e.g. same-weekday 2-5: 16.17 vs 16.23;
16-20: 9.12 vs 8.93), which the month windows did not.

Run: .venv/bin/python src/table3.py     (takes ~2 min, ~2 GB RAM; keep the Mac awake)
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signals import WINDOWS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "reference" / "kln_table3.csv"
Y0, Y1 = 1943, 2016
NM = (Y1 - Y0 + 1) * 12                    # months 1943-01 .. 2016-12
H = 240                                    # month index of Jan 1963


def load_daily():
    t0 = time.time()
    files = sorted(glob.glob(str(ROOT / "data/raw/wrds/crsp_dsf/dsf_*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d = d[d["ret"].notna()]
    # delisting: compound the month's delisting return into the stock's last trading day
    m = pd.read_parquet(ROOT / "data/processed/crsp_monthly.parquet", columns=["permno", "ym", "dlret_used"])
    m = m[m["dlret_used"].notna()]
    last = d.groupby("permno")["date"].max().rename("last_date").reset_index()
    last["ym"] = last["last_date"].dt.year * 100 + last["last_date"].dt.month
    dl = last.merge(m, on=["permno", "ym"])
    # delisting month may be after the last trading month (e.g. delisted early next month)
    nxt = last.copy()
    y, mo = nxt["ym"] // 100, nxt["ym"] % 100 + 1
    nxt["ym"] = np.where(mo > 12, (y + 1) * 100 + 1, y * 100 + mo)
    dl = pd.concat([dl, nxt.merge(m, on=["permno", "ym"])]).drop_duplicates("permno")
    d = d.merge(dl[["permno", "last_date", "dlret_used"]].rename(columns={"last_date": "date"}),
                on=["permno", "date"], how="left")
    hit = d["dlret_used"].notna()
    d.loc[hit, "ret"] = ((1 + d.loc[hit, "ret"].astype(float)) * (1 + d.loc[hit, "dlret_used"]) - 1).astype("float32")
    d = d.drop(columns="dlret_used")
    print(f"Loaded {len(d):,} stock-days; delisting returns applied: {int(hit.sum()):,} ({time.time() - t0:.0f}s)")
    return d


def prepare(d: pd.DataFrame, saturday: str):
    dates = np.sort(d["date"].unique())
    di = np.searchsorted(dates, d["date"].to_numpy()).astype(np.int32)
    dts = pd.DatetimeIndex(dates)
    day_month = ((dts.year - Y0) * 12 + dts.month - 1).to_numpy().astype(np.int32)
    day_wd = dts.weekday.to_numpy().astype(np.int8)          # Mon=0 .. Sat=5
    permnos = np.unique(d["permno"].to_numpy())
    pi = np.searchsorted(permnos, d["permno"].to_numpy()).astype(np.int32)
    r = d["ret"].to_numpy().astype(np.float64)
    # cross-sectional demeaning each day
    cnt = np.bincount(di, minlength=len(dates))
    mean = np.bincount(di, weights=r, minlength=len(dates)) / np.maximum(cnt, 1)
    dm = r - mean[di]
    if saturday == "exclude":
        keep_sig = day_wd[di] != 5
    else:
        keep_sig = np.ones(len(r), bool)
    return dict(dates=dates, di=di, pi=pi, r=r, dm=dm, keep_sig=keep_sig,
                day_month=day_month, day_wd=day_wd, N=len(permnos))


def monthly_weekday_sums(P):
    """S[w], C[w]: (NM x N) sums and counts of demeaned returns by weekday (Mon..Sat)."""
    N = P["N"]
    m = P["day_month"][P["di"]]
    w = P["day_wd"][P["di"]]
    S, C = [], []
    for wd in range(6):
        sel = (w == wd) & P["keep_sig"]
        lin = m[sel].astype(np.int64) * N + P["pi"][sel]
        S.append(np.bincount(lin, weights=P["dm"][sel], minlength=NM * N).reshape(NM, N))
        C.append(np.bincount(lin, minlength=NM * N).reshape(NM, N).astype(np.int32))
    present = sum(C) > 0
    return S, C, present


def window(A, lo, hi):
    """Sum of A over months t-hi .. t-lo for t = H .. NM-1 (A: NM x N)."""
    cs = np.vstack([np.zeros((1, A.shape[1]), A.dtype), np.cumsum(A, 0)])
    t = np.arange(H, NM)
    return cs[t - lo + 1] - cs[t - hi]


def run(P, S, C, present, rule: str) -> dict:
    di, pi = P["di"], P["pi"]
    pred = P["day_month"][di] >= H                            # predicted days: 1963+
    obs_t = P["day_month"][di][pred] - H                      # row in window arrays
    obs_p, obs_w, obs_d = pi[pred], P["day_wd"][di][pred], di[pred]
    y = P["r"][pred]
    nd = len(P["dates"])
    out = {}
    for years, (lo, hi) in WINDOWS.items():
        t0 = time.time()
        Sw = [window(s, lo, hi) for s in S]
        Cw = [window(c, lo, hi) for c in C]
        AS, AC = sum(Sw), sum(Cw)
        same_s = np.zeros(len(y)); same_c = np.zeros(len(y))
        for wd in range(6):
            k = obs_w == wd
            same_s[k] = Sw[wd][obs_t[k], obs_p[k]]
            same_c[k] = Cw[wd][obs_t[k], obs_p[k]]
        all_s, all_c = AS[obs_t, obs_p], AC[obs_t, obs_p]
        del Sw, Cw, AS, AC
        oth_c = all_c - same_c
        valid = (same_c >= 1) & (oth_c >= 1)
        if rule == "full":
            pres = window(present.astype(np.int32), lo, hi)[obs_t, obs_p]
            valid &= pres == (hi - lo + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            sig = {"all": all_s / all_c, "same": same_s / same_c, "other": (all_s - same_s) / oth_c}
        sig["diff"] = sig["same"] - sig["other"]
        for name, x in sig.items():
            m = valid & np.isfinite(x)
            dd, xx, yy = obs_d[m], x[m], y[m]
            n = np.bincount(dd, minlength=nd).astype(float)
            sx, sy = np.bincount(dd, xx, nd), np.bincount(dd, yy, nd)
            sxx, sxy = np.bincount(dd, xx * xx, nd), np.bincount(dd, xx * yy, nd)
            with np.errstate(invalid="ignore", divide="ignore"):
                b = (sxy - sx * sy / n) / (sxx - sx * sx / n)
            b = b[(n >= 3) & np.isfinite(b)]
            out[(years, name)] = (100 * b.mean(), b.mean() / (b.std(ddof=1) / np.sqrt(len(b))), len(b))
        out[(years, "avgN")] = valid.sum() / len(np.unique(obs_d))
        print(f"  window {years:>5}: done ({time.time() - t0:.0f}s)")
    return out


DAY_WINDOWS = {"1": (0, 1), "2-5": (1, 5), "6-10": (5, 10), "11-15": (10, 15), "16-20": (15, 20)}


def day_bounds(dates, sig_day, y1="week", unit="cal", skip=None, shift=False):
    """Inclusive day-index bounds [s, e] of each window for every day.

    unit  cal : a "year" is a calendar year counted back from day d
          td  : a "year" is 252 trading days (pre-1953 Saturdays not counted)
    y1    year-1 window when skip is None: none (includes yesterday), week (ends 7
          calendar days back), month (ends 1 month back), cal (12 calendar months
          before the current month)
    skip  if set: year 1 ends `skip` trading days before d (overrides y1)
    shift if set with skip: every window is moved back by the same `skip` days
    """
    D = len(dates)
    sig_idx = np.flatnonzero(sig_day)                         # day index of each signal day
    pos = np.searchsorted(sig_idx, np.arange(D))              # signal days strictly before d
    at = lambda q: sig_idx[np.clip(q, 0, len(sig_idx) - 1)]   # day index of signal-day position q
    month_start = dates.to_period("M").to_timestamp()
    off = skip if (shift and skip) else 0
    bounds = {}
    for years, (a, b) in DAY_WINDOWS.items():
        if unit == "td":
            s = at(pos - off - 252 * b)
            e = at(pos - off - 252 * a - 1) if a > 0 else None
        else:
            s = np.searchsorted(dates, dates - pd.DateOffset(years=b), side="right")
            e = np.searchsorted(dates, dates - pd.DateOffset(years=a), side="right") - 1 if a > 0 else None
            if off:
                s, e = at(np.searchsorted(sig_idx, s) - off), (None if e is None else at(np.searchsorted(sig_idx, e, "right") - 1 - off))
        if a == 0:
            if skip is not None:
                e = at(pos - 1 - skip)
            elif y1 == "none":
                e = np.arange(D) - 1
            elif y1 == "week":
                e = np.searchsorted(dates, dates - pd.DateOffset(days=7), side="right") - 1
            elif y1 == "month":
                e = np.searchsorted(dates, dates - pd.DateOffset(months=1), side="right") - 1
            else:  # cal
                s = np.searchsorted(dates, month_start - pd.DateOffset(years=1), side="left")
                e = np.searchsorted(dates, month_start, side="left") - 1
        ndays = np.cumsum(np.concatenate([[0], sig_day]))
        bounds[years] = (s, e, ndays[np.maximum(e + 1, 0)] - ndays[s])   # signal days in the window
    return bounds


def run_days(P, rule: str, chunk: int = 1500, y1: str = "week", unit: str = "cal",
             skip: int | None = None, shift: bool = False, only: list | None = None) -> dict:
    """Windows counted back from each day (see day_bounds). Stocks are processed in
    batches; per-day regression sums are accumulated across batches.
    rule: full (every signal day in the window has a return), p95 (>= 95% of them), any."""
    dates = pd.DatetimeIndex(P["dates"])
    D = len(dates)
    wd_day = P["day_wd"]
    sig_day = np.ones(D, bool) if P["keep_sig"].all() else (wd_day != 5)
    allb = day_bounds(dates, sig_day, y1, unit, skip, shift)
    bounds = {y: allb[y] for y in (only or DAY_WINDOWS)}
    pred_day = P["day_month"] >= H
    acc = {(y, s): np.zeros((5, D)) for y in bounds for s in ("all", "same", "other", "diff")}
    nobs = {y: 0 for y in bounds}
    order = np.argsort(P["pi"], kind="stable")
    pi_sorted = P["pi"][order]
    N = P["N"]
    for c0 in range(0, N, chunk):
        lo_i, hi_i = np.searchsorted(pi_sorted, [c0, min(c0 + chunk, N)])
        idx = order[lo_i:hi_i]
        if len(idx) == 0:
            continue
        p = P["pi"][idx] - c0
        d = P["di"][idx]
        k = min(chunk, N - c0)
        use = P["keep_sig"][idx]
        X = np.zeros((D, k)); X[d[use], p[use]] = P["dm"][idx][use]
        V = np.zeros((D, k), np.int32); V[d[use], p[use]] = 1
        CA = np.vstack([np.zeros((1, k)), np.cumsum(X, 0)])
        NA = np.vstack([np.zeros((1, k), np.int32), np.cumsum(V, 0)])
        po = pred_day[d]                                         # prediction observations in this batch
        od, op, oy, ow = d[po], p[po], P["r"][idx][po], wd_day[d[po]]
        same_s = {y: np.zeros(len(od)) for y in bounds}
        same_n = {y: np.zeros(len(od)) for y in bounds}
        for w in range(6):
            mw = (wd_day == w)[:, None]
            CW = np.vstack([np.zeros((1, k)), np.cumsum(X * mw, 0)])
            NW = np.vstack([np.zeros((1, k), np.int32), np.cumsum(V * mw, 0)])
            sel = ow == w
            for years in bounds:
                s, e, _ = bounds[years]
                ss, ee = s[od[sel]], e[od[sel]]
                same_s[years][sel] = CW[ee + 1, op[sel]] - CW[ss, op[sel]]
                same_n[years][sel] = NW[ee + 1, op[sel]] - NW[ss, op[sel]]
            del CW, NW
        for years in bounds:
            s, e, nd_win = bounds[years]
            ss, ee = s[od], e[od]
            all_s = CA[ee + 1, op] - CA[ss, op]
            all_n = NA[ee + 1, op] - NA[ss, op]
            oth_n = all_n - same_n[years]
            valid = (same_n[years] >= 1) & (oth_n >= 1) & (ee >= ss)
            if rule == "full":
                valid &= all_n == nd_win[od]
            elif rule == "p95":
                valid &= all_n >= 0.95 * nd_win[od]
            with np.errstate(invalid="ignore", divide="ignore"):
                sig = {"all": all_s / all_n, "same": same_s[years] / same_n[years],
                       "other": (all_s - same_s[years]) / oth_n}
            sig["diff"] = sig["same"] - sig["other"]
            nobs[years] += int(valid.sum())
            for name, x in sig.items():
                m = valid & np.isfinite(x)
                dd, xx, yy = od[m], x[m], oy[m]
                A = acc[(years, name)]
                A[0] += np.bincount(dd, minlength=D); A[1] += np.bincount(dd, xx, D); A[2] += np.bincount(dd, yy, D)
                A[3] += np.bincount(dd, xx * xx, D); A[4] += np.bincount(dd, xx * yy, D)
        del X, V, CA, NA
    out = {}
    ndays_pred = int(pred_day.sum())
    for (years, name), A in acc.items():
        n, sx, sy, sxx, sxy = A
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (sxy - sx * sy / n) / (sxx - sx * sx / n)
        b = b[(n >= 3) & np.isfinite(b)]
        out[(years, name)] = (100 * b.mean(), b.mean() / (b.std(ddof=1) / np.sqrt(len(b))), len(b))
    for years in bounds:
        out[(years, "avgN")] = nobs[years] / ndays_pred
    return out


DEFAULT_SETUP = ("full", "exclude", "days", "week", "cal", 5, False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["any", "full", "p95"], default="full")
    ap.add_argument("--saturday", choices=["include", "exclude"], default="exclude")
    ap.add_argument("--windows", choices=["months", "days"], default="days",
                    help="calendar-month windows (as Table 2) or years counted back from each day")
    ap.add_argument("--y1", choices=["none", "week", "month", "cal"], default="week",
                    help="year-1 window when --windows days and --skip is not given (see day_bounds)")
    ap.add_argument("--unit", choices=["cal", "td"], default="cal", help="calendar years or 252-trading-day years")
    ap.add_argument("--skip", type=int, default=5, help="year 1 ends this many trading days before d (-1: use --y1)")
    ap.add_argument("--shift", action="store_true", help="move every window back by --skip days")
    a = ap.parse_args()
    d = load_daily()
    P = prepare(d, a.saturday)
    del d
    if a.skip is not None and a.skip < 0:
        a.skip = None
    if a.windows == "days":
        res = run_days(P, a.rule, y1=a.y1, unit=a.unit, skip=a.skip, shift=a.shift)
    else:
        S, C, present = monthly_weekday_sums(P)
        res = run(P, S, C, present, a.rule)
    ref = pd.read_csv(REF, dtype={"years": str}).set_index("years")
    rows, errs = [], []
    print(f"\nTable 3 (rule={a.rule}, saturday={a.saturday}): ours / paper, slope x100 (t)")
    print(f"{'years':>6} " + "".join(f"{s:>28s}" for s in ["All days", "Same weekday", "Other weekday", "Same - Other"]))
    for years in WINDOWS:
        rec = {"years": years}
        cells = []
        for s in ["all", "same", "other", "diff"]:
            b, t, nd = res[(years, s)]
            rec[f"{s}_b"], rec[f"{s}_t"] = b, t
            pb, pt = ref.loc[years, f"{s}_b"], ref.loc[years, f"{s}_t"]
            errs.append(b - pb)
            cells.append(f"{b:6.2f} ({t:6.2f}) / {pb:6.2f}")
        rec["avgN"] = res[(years, "avgN")]
        rows.append(rec)
        print(f"{years:>6} " + "".join(f"{c:>28s}" for c in cells) + f"   N~{rec['avgN']:.0f}")
    e = np.array(errs)
    print(f"RMSE of slopes {np.sqrt(np.mean(e ** 2)):.2f}, mean diff {e.mean():+.2f}, max |diff| {np.abs(e).max():.2f}; days {nd}")
    setup = (a.rule, a.saturday, a.windows, a.y1, a.unit, a.skip, a.shift)
    tag = "" if setup == DEFAULT_SETUP else "_" + "_".join(str(x) for x in setup)
    out = ROOT / "output" / "tables" / f"table3{tag}.csv"
    pd.DataFrame(rows).round(4).to_csv(out, index=False)
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
