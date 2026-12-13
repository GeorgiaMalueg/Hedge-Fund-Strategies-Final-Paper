"""Replicate Table 2 of Keloharju, Linnainmaa & Nyberg (2021).

Univariate Fama-MacBeth regressions of month-t returns on the average past
demeaned return ("All"), the same-month average, the other-month average, and
same minus other, for formation windows: year 1 (t-12..t-1), years 2-5
(t-60..t-13), 6-10, 11-15, 16-20. Predicted months: Jan 1963 - Dec 2016.
Panels: all stocks; all-but-microcaps (ME at t-1 below the NYSE 20th percentile
is a microcap); 48 value-weighted Fama-French industries. Slopes x 100.

Construction (paper): common stocks on NYSE/Amex/Nasdaq; returns are demeaned
across stocks each month before averaging; plain Fama-MacBeth t-values.

Not stated in the paper: how much history a window needs. Rules (--rules):
  full    every month in the window has a return               <- default
  any     the window has >= 1 same-month and >= 1 other-month return
  table1  'any' plus Table 1's filter: >= 5 of the 20 same-month returns
          (lags 12, 24, ..., 240) available
Within a row, all four regressions use the same stocks.
'full' matches the published table far better in every panel (preliminary CRSP,
RMSE of slopes x100: stocks 0.92 vs 1.58-1.64, all-but-microcaps 0.29 vs 1.24-1.36,
industries 0.65 vs 1.12-1.21) and fits the paper's wording: "the average of all 48
returns from month t-60 to t-13 ... the four returns ... the other 44 months".

Run:
  .venv/bin/python src/table2.py                                   # final (WRDS panel)
  .venv/bin/python src/table2.py --panel data/processed/crsp_monthly_prelim.parquet
  .venv/bin/python src/table2.py --rules full any table1           # re-run the rule test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signals import WINDOWS, WindowSums, demean_rows, fama_macbeth_univariate, fm_summary, month_range

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "reference" / "kln_table2.csv"
FIRST, LAST = 196301, 201612
MONTHS = month_range(194301, LAST)          # 240 months of history before Jan 1963
H = 240                                     # index of Jan 1963 in MONTHS
SIGS = ["all", "same", "other", "diff"]


def stock_inputs(panel: Path, extra: bool = False):
    """Universe return matrix (months x permnos) and the non-microcap flag.

    extra=True also returns the inputs for robustness checks: returns of all
    ordinary common shares on any exchange, all CRSP returns, and our NYSE p20.
    """
    cols = ["permno", "ym", "ret", "me", "exchcd", "shrcd", "in_universe"]
    p = pd.read_parquet(panel, columns=cols)
    p = p[p["ym"].between(MONTHS[0], MONTHS[-1])]
    permnos = np.sort(p.loc[p["in_universe"], "permno"].unique())
    p = p[p["permno"].isin(permnos)]
    col = np.searchsorted(permnos, p["permno"].to_numpy())
    row = np.searchsorted(MONTHS, p["ym"].to_numpy())
    shape = (len(MONTHS), len(permnos))
    uni = p["in_universe"].to_numpy()

    def mat(values, where):
        M = np.full(shape, np.nan)
        M[row[where], col[where]] = values[where]
        return M
    ret = p["ret"].to_numpy(dtype=float)
    R = mat(ret, uni)
    ME = mat(p["me"].to_numpy(dtype=float), uni)
    nyse = np.zeros(shape, dtype=bool); nyse[row[uni], col[uni]] = (p["exchcd"].to_numpy() == 1)[uni]
    with np.errstate(invalid="ignore"):
        nyse_me = np.where(nyse & (ME > 0), ME, np.nan)
    p20 = np.nanpercentile(nyse_me, 20, axis=1)          # NYSE 20th percentile each month
    nonmicro = ME >= p20[:, None]                          # month t-1 status is used for month t
    if not extra:
        return R, nonmicro
    common = p["shrcd"].isin([10, 11]).to_numpy()
    return R, nonmicro, dict(R_common_any_exch=mat(ret, common), R_all_crsp=mat(ret, np.ones_like(uni)),
                             ME=ME, p20=p20)


IND_DIRS = {"2020": ROOT / "data/raw/french_2020", "2017": ROOT / "data/raw/french_2017",
            "current": ROOT / "data/raw/french"}
# Industries panel fit (RMSE of slopes x100): 2020 file 0.04, 2017 file 0.15, current 0.65.
# See data/raw/ARCHIVED_FRENCH_FILES.md.


def industry_inputs(vintage: str = "2020"):
    f = pd.read_parquet(IND_DIRS[vintage] / "ind48__average_value_weighted_returns_monthly__monthly.parquet")
    f = f.set_index("date").reindex(MONTHS)
    return f.to_numpy(dtype=float) / 100.0


def run(R: np.ndarray, sample_tm1: np.ndarray | None, rule: str,
        R_sig: np.ndarray | None = None, demean_over_sample: bool = False) -> dict:
    """Return {(years, sig): (b, t, T)} for one panel.

    R_sig: returns used to build the signals (default: R, the universe returns).
    demean_over_sample: demean past returns across the panel's own sample
    (e.g. non-microcaps at each month) instead of across all stocks.
    """
    Rs = R if R_sig is None else R_sig
    if demean_over_sample and sample_tm1 is not None:
        in_s = np.zeros_like(sample_tm1)
        in_s[1:] = sample_tm1[:-1]                         # month-s status = ME at s-1
        Rs = np.where(in_s, Rs, np.nan)
    D = demean_rows(Rs)
    ws = WindowSums(D, first=H)
    Y = R[H:]
    base = np.isfinite(Y)
    if sample_tm1 is not None:
        base &= sample_tm1[H - 1:-1]                       # status at t-1 for each predicted month t
    if rule == "table1":
        base &= ws.window(12, 240).n_same >= 5
    out = {}
    for years, (lo, hi) in WINDOWS.items():
        w = ws.window(lo, hi)
        valid = (w.n_same >= 1) & (w.n_other >= 1)
        if rule == "full":
            valid = w.n_all == (hi - lo + 1)
        mask = base & valid
        for s in SIGS:
            out[(years, s)] = fm_summary(fama_macbeth_univariate(Y, getattr(w, s), mask))
        out[(years, "avgN")] = mask.sum(1).mean()
    return out


def to_frame(res: dict, panel: str) -> pd.DataFrame:
    rows = []
    for years in WINDOWS:
        r = {"panel": panel, "years": years}
        for s in SIGS:
            b, t, _ = res[(years, s)]
            r[f"{s}_b"], r[f"{s}_t"] = b, t
        r["avgN"] = res[(years, "avgN")]
        rows.append(r)
    return pd.DataFrame(rows)


def fit(ours: pd.DataFrame) -> pd.DataFrame:
    ref = pd.read_csv(REF, dtype={"years": str})
    m = ours.merge(ref, on=["panel", "years"], suffixes=("", "_paper"))
    stats = []
    for panel, g in m.groupby("panel", sort=False):
        eb = np.concatenate([g[f"{s}_b"] - g[f"{s}_b_paper"] for s in SIGS])
        et = np.concatenate([g[f"{s}_t"] - g[f"{s}_t_paper"] for s in SIGS])
        stats.append({"panel": panel, "RMSE_b": np.sqrt((eb ** 2).mean()), "mean_err_b": eb.mean(),
                      "RMSE_t": np.sqrt((et ** 2).mean()), "max_abs_err_b": np.abs(eb).max()})
    return pd.DataFrame(stats)


def side_by_side(ours: pd.DataFrame) -> str:
    ref = pd.read_csv(REF, dtype={"years": str})
    m = ours.merge(ref, on=["panel", "years"], suffixes=("", "_paper"))
    lines = []
    for panel, g in m.groupby("panel", sort=False):
        lines.append(f"\n{panel}   (ours / paper)   b (t)")
        lines.append(f"{'years':>6} " + "".join(f"{s:>26}" for s in ["All", "Same", "Other", "Same-Other"]) + f"{'avg N':>8}")
        for _, r in g.iterrows():
            cells = "".join(f"{r[f'{s}_b']:7.2f} ({r[f'{s}_t']:5.2f}) / {r[f'{s}_b_paper']:6.2f}" for s in SIGS)
            lines.append(f"{r['years']:>6} {cells}{r['avgN']:8.0f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=ROOT / "data/processed/crsp_monthly.parquet")
    ap.add_argument("--rules", nargs="+", default=["full"], choices=["full", "any", "table1"])
    a = ap.parse_args()
    tag = "_prelim" if "prelim" in a.panel.name else ""
    R_s, nonmicro = stock_inputs(a.panel)
    R_i = industry_inputs()
    summary = []
    for rule in a.rules:
        ours = pd.concat([to_frame(run(R_s, None, rule), "stocks"),
                          to_frame(run(R_s, nonmicro, rule), "nonmicro"),
                          to_frame(run(R_i, None, rule), "industries")], ignore_index=True)
        name = "table2" if rule == "full" else f"table2_rule-{rule}"
        out = ROOT / "output" / "tables" / f"{name}{tag}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        ours.round(4).to_csv(out, index=False)
        f = fit(ours).assign(rule=rule)
        summary.append(f)
        print(f"\n=== rule: {rule} ===  (saved {out.relative_to(ROOT)})")
        print(side_by_side(ours))
    print("\n=== Fit vs published Table 2 (slopes x100) ===")
    print(pd.concat(summary)[["rule", "panel", "RMSE_b", "mean_err_b", "max_abs_err_b", "RMSE_t"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
