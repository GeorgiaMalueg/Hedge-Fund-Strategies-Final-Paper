"""Replicate Table 1 of Keloharju, Linnainmaa & Nyberg (2021).

Monthly Fama-MacBeth regressions, Jan 1963 - Dec 2016, slopes x 100:
  (1)/(4)/(7)  log(ME), log(BE/ME), r1, r12,2, same-month average
  (2)/(5)/(8)  + other-month average
  (3)/(6)/(9)  + r60,13
Samples: all stocks (1-3), all-but-microcaps (4-6), 48 value-weighted FF industries (7-9).

Paper rules:
  * common stocks on NYSE/Amex/Nasdaq, CRSP delisting returns (footnote 4)
  * microcap = ME at the end of t-1 below the NYSE 20th percentile
  * "at least five years of historical same-month returns"; averages of
    cross-sectionally demeaned returns over up to 20 years; same-month lags
    12, 24, ..., 240; other-month lags 13..240 (skipping a year)
  * BE from annual Compustat + Davis-Fama-French, "standard conventions to time
    this information": BE of the fiscal year ending in calendar year y-1 divided
    by December y-1 ME, used from July y to June y+1 (Fama-French 1992)
Not stated, settled against the published table (stocks, RMSE of slopes x100):
  * r12,2 / r60,13 require every month (full: 0.123) vs >= 8/36 months (0.160)
  * BE/ME timing: Fama-French June convention (0.123) vs BE/ME at t-1 (0.576)
    vs 6-month-lagged rolling BE (0.537); firm- vs security-level ME ~ no change

Industries: Ken French's 48 VW industry returns (May 2020 archived file, which makes
Table 2's industry panel exact; see data/raw/ARCHIVED_FRENCH_FILES.md); log(ME) from
Number of Firms x Average Firm Size; log(BE/ME) from his "Sum of BE / Sum of ME".
Known gap: with the stated 20-year history the industry same-month slope is ~15
vs the paper's ~19 (other-month ~-46 vs -43). Alternatives tested and rejected:
industry average firm size, VW-average BE/ME, full-history or any-history signal
rules, 1963-only history, no demeaning, dropping late-starting industries, other
file vintages. Only longer (25-40 year) histories get close, which contradicts the
paper's "up to 20 years", so the stated rule is kept.

Run: .venv/bin/python src/table1.py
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
REF = ROOT / "data" / "reference" / "kln_table1.csv"
MONTHS = month_range(194301, 201612)
H = 240                                            # row of Jan 1963
VARS = ["logme", "logbm", "r1", "r12_2", "r60_13", "same", "other"]
SPECS = {1: ["logme", "logbm", "r1", "r12_2", "same"],
         2: ["logme", "logbm", "r1", "r12_2", "same", "other"],
         3: ["logme", "logbm", "r1", "r12_2", "r60_13", "same", "other"]}


# --------------------------------------------------------------------------- helpers
def compound(R: np.ndarray, lo: int, hi: int, min_obs: int) -> np.ndarray:
    """Cumulative return over lags lo..hi for prediction rows H.. (rows t-hi .. t-lo)."""
    V = np.isfinite(R)
    L = np.where(V, np.log1p(np.where(V, R, 0.0)), 0.0)
    C = np.vstack([np.zeros((1, R.shape[1])), np.cumsum(L, 0)])
    N = np.vstack([np.zeros((1, R.shape[1]), dtype=np.int32), np.cumsum(V, 0, dtype=np.int32)])
    t = np.arange(H, R.shape[0])
    s, n = C[t - lo + 1] - C[t - hi], N[t - lo + 1] - N[t - hi]
    out = np.expm1(s)
    out[n < min_obs] = np.nan
    return out


def seasonal(R: np.ndarray):
    w = WindowSums(demean_rows(R), first=H).window(12, 240)
    ok = (w.n_same >= 5) & (w.n_other >= 1)       # "at least five years of historical same-month returns"
    return np.where(ok, w.same, np.nan), np.where(ok, w.other, np.nan)


def fama_macbeth(y: np.ndarray, X: dict, cols: list, mask: np.ndarray):
    """Monthly OLS with intercept; returns (coef x100, t) per column and average N."""
    coefs, ns = [], []
    for i in range(y.shape[0]):
        m = mask[i] & np.isfinite(y[i])
        for c in cols:
            m &= np.isfinite(X[c][i])
        n = m.sum()
        if n < len(cols) + 10:
            continue
        A = np.column_stack([np.ones(n)] + [X[c][i][m] for c in cols])
        b, *_ = np.linalg.lstsq(A, y[i][m], rcond=None)
        coefs.append(b[1:]); ns.append(n)
    B = np.array(coefs)
    mean, se = B.mean(0), B.std(0, ddof=1) / np.sqrt(len(B))
    return {c: (100 * mean[j], mean[j] / se[j]) for j, c in enumerate(cols)}, float(np.mean(ns)), len(B)


# --------------------------------------------------------------------------- stocks
def stock_inputs(panel: Path, mom_rule: str, bm_me: str, bm_conv: str = "ff", size: str = "permno",
                 extra: bool = False):
    """bm_conv: 'ff'      BE(y-1) / Dec y-1 ME, held July y - June y+1 (Fama-French 1992)
                'ff_mlag' BE(y-1) held July y - June y+1, divided by ME at t-1
                'lag6'    latest BE with fiscal year-end >= 6 months before t (max 18), / ME at t-1
       size:    'permno' security ME at t-1, or 'firm' PERMCO-level ME at t-1."""
    p = pd.read_parquet(panel, columns=["permno", "permco", "ym", "ret", "me", "exchcd", "in_universe"])
    p = p[p["in_universe"] & p["ym"].between(MONTHS[0], MONTHS[-1])]
    p["me_firm"] = p.groupby(["permco", "ym"])["me"].transform("sum", min_count=1)
    permnos = np.sort(p["permno"].unique())
    c = np.searchsorted(permnos, p["permno"].to_numpy())
    r = np.searchsorted(MONTHS, p["ym"].to_numpy())
    shape = (len(MONTHS), len(permnos))

    def mat(col, dtype=float):
        M = np.full(shape, np.nan, dtype=dtype)
        M[r, c] = p[col].to_numpy(dtype)
        return M
    R, ME, MEF = mat("ret"), mat("me"), mat("me_firm")
    NYSE = np.zeros(shape, bool); NYSE[r, c] = (p["exchcd"] == 1).to_numpy()
    with np.errstate(invalid="ignore"):
        p20 = np.nanpercentile(np.where(NYSE & (ME > 0), ME, np.nan), 20, axis=1)

    be = pd.read_parquet(ROOT / "data/processed/book_equity.parquet")
    be = be[be["permno"].isin(permnos) & (be["be"] > 0)]
    LBM = np.full(shape, np.nan)
    ME_den = MEF if bm_me == "firm" else ME
    if bm_conv == "lag6":
        # BE becomes usable 6 months after the fiscal year-end; stays usable for 12 more months
        be = be.assign(avail=(be["datadate"].dt.year * 100 + be["datadate"].dt.month))
        a_idx = np.searchsorted(MONTHS, be["avail"].to_numpy())
        y, mth = divmod(a_idx + 6, 1)
        BEm = np.full(shape, np.nan)
        rows_ = a_idx + 6
        ok = rows_ < len(MONTHS)
        BEm[rows_[ok], np.searchsorted(permnos, be["permno"].to_numpy())[ok]] = be["be"].to_numpy()[ok]
        BEm = pd.DataFrame(BEm).ffill(limit=11).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            LBM[1:] = np.log(BEm[1:] / ME_den[:-1])
    else:
        # BE(fiscal year y-1), held July y .. June y+1; denominator Dec y-1 ME ('ff') or ME at t-1 ('ff_mlag')
        dec = p[p["ym"] % 100 == 12][["permno", "ym", "me", "me_firm"]].copy()
        dec["fyear_cal"] = dec["ym"] // 100
        bm = be.merge(dec, on=["permno", "fyear_cal"], how="left" if bm_conv == "ff_mlag" else "inner")
        bm["val"] = (np.log(bm["be"] / bm["me_firm" if bm_me == "firm" else "me"]) if bm_conv == "ff"
                     else np.log(bm["be"]))
        years = MONTHS // 100
        hold_year = np.where(MONTHS % 100 >= 7, years, years - 1) - 1    # fiscal/Dec year used in month t
        bm = bm[np.isfinite(bm["val"])]
        piv = bm.pivot_table(index="fyear_cal", columns="permno", values="val").reindex(columns=permnos)
        yidx = piv.index.to_numpy()
        for t in range(len(MONTHS)):
            k = np.searchsorted(yidx, hold_year[t])
            if k < len(yidx) and yidx[k] == hold_year[t]:
                LBM[t] = piv.iloc[k].to_numpy()
        if bm_conv == "ff_mlag":
            with np.errstate(invalid="ignore", divide="ignore"):
                LBM[1:] = LBM[1:] - np.log(ME_den[:-1])
                LBM[0] = np.nan

    full = mom_rule == "full"
    same, other = seasonal(R)
    SZ = MEF if size == "firm" else ME
    X = {
        "logme": np.log(np.where(SZ[H - 1:-1] > 0, SZ[H - 1:-1], np.nan)),
        "logbm": LBM[H:],
        "r1": R[H - 1:-1],
        "r12_2": compound(R, 2, 12, 11 if full else 8),
        "r60_13": compound(R, 13, 60, 48 if full else 36),
        "same": same, "other": other,
    }
    nonmicro = ME[H - 1:-1] >= p20[H - 1:-1, None]
    if extra:                       # full 1943-2016 return matrix and column order, for Table 5
        return R[H:], X, nonmicro, R, permnos
    return R[H:], X, nonmicro


# --------------------------------------------------------------------------- industries
IND_DIRS = {"2020": ROOT / "data/raw/french_2020", "2017": ROOT / "data/raw/french_2017",
            "current": ROOT / "data/raw/french"}


def industry_inputs(mom_rule: str, vintage: str = "2020"):
    fr = IND_DIRS[vintage]
    get = lambda f: pd.read_parquet(fr / f).set_index("date")
    R = get("ind48__average_value_weighted_returns_monthly__monthly.parquet").reindex(MONTHS).to_numpy(float) / 100
    nf = get("ind48__number_of_firms_in_portfolios__monthly.parquet").reindex(MONTHS).to_numpy(float)
    sz = get("ind48__average_firm_size__monthly.parquet").reindex(MONTHS).to_numpy(float)
    bm = get("ind48__sum_of_be_sum_of_me__annual.parquet")           # formed June of year y
    years = MONTHS // 100
    form_year = np.where(MONTHS % 100 >= 7, years, years - 1)
    BM = bm.reindex(form_year).to_numpy(float)
    full = mom_rule == "full"
    same, other = seasonal(R)
    with np.errstate(invalid="ignore", divide="ignore"):
        X = {
            "logme": np.log(nf * sz)[H:],                             # French: firm size at start of month
            "logbm": np.log(np.where(BM > 0, BM, np.nan))[H:],
            "r1": R[H - 1:-1],
            "r12_2": compound(R, 2, 12, 11 if full else 8),
            "r60_13": compound(R, 13, 60, 48 if full else 36),
            "same": same, "other": other,
        }
    return R[H:], X


# --------------------------------------------------------------------------- table
def run(panel: Path, mom_rule: str = "full", bm_me: str = "firm", vintage: str = "2020") -> pd.DataFrame:
    Y, X, nonmicro = stock_inputs(panel, mom_rule, bm_me)
    res = {}
    for spec, cols in SPECS.items():
        res[spec] = fama_macbeth(Y, X, cols, np.ones_like(nonmicro))
        res[spec + 3] = fama_macbeth(Y, X, cols, nonmicro)
    del X
    Yi, Xi = industry_inputs(mom_rule, vintage)
    for spec, cols in SPECS.items():
        res[spec + 6] = fama_macbeth(Yi, Xi, cols, np.ones(Yi.shape, bool))
    rows = []
    for v in VARS:
        for stat, k in (("b", 0), ("t", 1)):
            rows.append({"var": v, "stat": stat,
                         **{f"c{c}": res[c][0][v][k] if v in res[c][0] else np.nan for c in range(1, 10)}})
    rows.append({"var": "avgN", "stat": "", **{f"c{c}": res[c][1] for c in range(1, 10)}})
    return pd.DataFrame(rows)


def compare(ours: pd.DataFrame) -> dict:
    ref = pd.read_csv(REF).set_index(["var", "stat"])
    o = ours.set_index(["var", "stat"])
    out = {}
    for lab, cols in (("stocks", [1, 2, 3]), ("nonmicro", [4, 5, 6]), ("industries", [7, 8, 9])):
        d = np.array([o.loc[(v, "b"), f"c{c}"] - ref.loc[(v, "b"), f"c{c}"] for v in VARS for c in cols
                      if np.isfinite(ref.loc[(v, "b"), f"c{c}"])])
        out[lab] = (np.sqrt(np.mean(d ** 2)), np.abs(d).max())
    return out


def show(ours: pd.DataFrame) -> str:
    ref = pd.read_csv(REF).set_index(["var", "stat"])
    o = ours.set_index(["var", "stat"])
    lab = {"logme": "log(ME)", "logbm": "log(BE/ME)", "r1": "r1", "r12_2": "r12,2", "r60_13": "r60,13",
           "same": "same-month", "other": "other-month"}
    lines = ["ours / paper (slope x100; t below)", f"{'':12s}" + "".join(f"{f'({c})':>16s}" for c in range(1, 10))]
    for v in VARS:
        b = "".join(f"{o.loc[(v, 'b'), f'c{c}']:7.2f}/{ref.loc[(v, 'b'), f'c{c}']:6.2f}  " if np.isfinite(ref.loc[(v, 'b'), f'c{c}'])
                    else f"{'':16s}" for c in range(1, 10))
        t = "".join(f"({o.loc[(v, 't'), f'c{c}']:6.2f})/({ref.loc[(v, 't'), f'c{c}']:5.2f})" if np.isfinite(ref.loc[(v, 't'), f'c{c}'])
                    else f"{'':16s}" for c in range(1, 10))
        lines += [f"{lab[v]:12s}{b}", f"{'':12s}{t}"]
    lines.append(f"{'avg N':12s}" + "".join(f"{o.loc[('avgN', ''), f'c{c}']:16.0f}" for c in range(1, 10)))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=ROOT / "data/processed/crsp_monthly.parquet")
    ap.add_argument("--mom", choices=["full", "partial"], default="full",
                    help="r12,2 / r60,13: require every month (full) or >= 8/36 months (partial)")
    ap.add_argument("--bm-me", choices=["firm", "permno"], default="firm",
                    help="December ME in BE/ME: firm-level (PERMCO sum) or security-level")
    a = ap.parse_args()
    ours = run(a.panel, a.mom, a.bm_me)
    tag = "" if (a.mom, a.bm_me) == ("full", "firm") else f"_mom-{a.mom}_bm-{a.bm_me}"
    out = ROOT / "output" / "tables" / f"table1{tag}.csv"
    ours.round(4).to_csv(out, index=False)
    print(show(ours))
    for k, (rmse, mx) in compare(ours).items():
        print(f"{k:10s} RMSE of slopes {rmse:.3f}, max |diff| {mx:.2f}")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
