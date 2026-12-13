"""Replicate Figure 4 of Keloharju, Linnainmaa & Nyberg (2021).

Panel A: average cross-sectional covariance between month t and month t+k
         returns, cov^cs(r_{i,t}, r_{i,t+k}), for k = 1..240, scaled by 10,000.
Panel B: cumulative sum over k of the Panel A covariances, scaled by 10,000.
Sample: all common stocks (shrcd 10/11) listed on NYSE, Amex, Nasdaq
        (exchcd 1/2/3); sample begins Jan 1963 and ends Dec 2016.

For each pair of months (t, t+k) the covariance is the sample covariance across
the stocks that are in the universe with a non-missing return in both months.
The figure averages these monthly covariances with equal weight per month.

The paper does not say whether "sample begins in January 1963" restricts only
the later month (t+k) or both months. Both are computed:
  later : t+k in 1963-01..2016-12 (t may reach back to 1943-01), the same
          timing as the paper's Fama-MacBeth regressions, whose predicted month
          is 1963-2016 and whose lagged returns reach back 20 years
  both  : t and t+k both in 1963-01..2016-12
"later" is used: against the digitized published figure its seasonal spikes
match with RMSE 0.11 (bias -0.02) vs RMSE 0.24 (bias +0.13) for "both".

Sample filter (--sample, default table1): the caption says "all common stocks",
but the published figure is matched far better when the later month t+k is
restricted to the paper's regression sample, i.e. stocks with at least five
years of historical same-month returns (Table 1 note). With WRDS CRSP data:
  all pairs          Panel A RMSE 0.192, Panel B RMSE 8.0, B at 10y -40.2 (paper -31.9)
  table1 at t+k      Panel A RMSE 0.083, Panel B RMSE 2.4, B at 10y -34.1
  table1 at t        Panel A RMSE 0.182, Panel B RMSE 5.0, B at 10y -25.1
  table1 at both     Panel A RMSE 0.182, Panel B RMSE 5.0
The k=1 covariance becomes -9.40 vs the paper's -9.21.

Axes follow the published figure: x from k=1 (1/12 year) to 20 years; Panel A
y from -2.13 to 3.61 (the k=1 value is clipped, as in the paper); Panel B y from
-39 to 3.3. If data/reference/kln_fig4_digitized.csv exists (made by
src/validation/digitize_paper_fig4.py), a comparison plot and fit statistics
against the published figure are also produced.

Run:
  .venv/bin/python src/figure4.py                       # final (WRDS panel)
  .venv/bin/python src/figure4.py --panel data/processed/crsp_monthly_prelim.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from signals import WindowSums, demean_rows  # noqa: E402

K = 240
FIRST, LAST = 196301, 201612


def month_index(ym_lo: int, ym_hi: int) -> np.ndarray:
    p = pd.period_range(pd.Period(f"{ym_lo // 100}-{ym_lo % 100:02d}", "M"),
                        pd.Period(f"{ym_hi // 100}-{ym_hi % 100:02d}", "M"), freq="M")
    return (p.year * 100 + p.month).to_numpy()


def covariances(panel: Path, sample: str = "table1") -> pd.DataFrame:
    p = pd.read_parquet(panel, columns=["permno", "ym", "ret", "in_universe"])
    months = month_index(194301, LAST)  # 20 years before Jan 1963
    p = p[p["in_universe"] & p["ret"].notna() & p["ym"].between(months[0], months[-1])]
    R = p.pivot(index="ym", columns="permno", values="ret").reindex(months).to_numpy(np.float64)
    V = ~np.isnan(R)
    R0 = np.where(V, R, 0.0)

    # Eligibility of the later month t+k: Table 1's ">= 5 years of historical same-month returns"
    elig = np.ones_like(V)
    if sample == "table1":
        ws = WindowSums(demean_rows(R), first=240)       # rows from Jan 1963 have full 20y history
        elig = np.zeros_like(V)
        elig[240:] = ws.window(12, 240).n_same >= 5
        del ws

    rows = []
    for k in range(1, K + 1):
        m = V[:-k] & V[k:] & elig[k:]
        x = R0[:-k] * m
        y = R0[k:] * m
        n = m.sum(1)
        sx, sy, sxy = x.sum(1), y.sum(1), (x * y).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = (sxy - sx * sy / n) / (n - 1)
        early, late = months[:-k], months[k:]
        ok = n >= 2
        sel_later = ok & (late >= FIRST) & (late <= LAST)
        sel_both = ok & (early >= FIRST) & (late <= LAST)
        rows.append({
            "k": k,
            "cov_later": cov[sel_later].mean(), "months_later": int(sel_later.sum()),
            "avg_n_later": n[sel_later].mean(),
            "cov_both": cov[sel_both].mean(), "months_both": int(sel_both.sum()),
            "avg_n_both": n[sel_both].mean(),
        })
    df = pd.DataFrame(rows)
    for w in ("later", "both"):
        df[f"cumsum_{w}"] = df[f"cov_{w}"].cumsum()
    return df


REF = ROOT / "data" / "reference" / "kln_fig4_digitized.csv"


def axes_like_paper(ax1, ax2):
    for ax in (ax1, ax2):
        ax.axhline(0, color="black", lw=0.8, ls=(0, (6, 4)))
        ax.set_xlim(1 / 12, 20)
        ax.set_xticks(range(1, 21))
        ax.set_xlabel("Years")
        ax.tick_params(direction="in", top=True, right=True)
    ax1.set_ylim(-2.13, 3.61)  # published range; the k=1 value falls below and is clipped
    ax1.set_yticks(range(-2, 4))
    ax2.set_ylim(-39, 3.3)
    ax2.set_yticks(range(-35, 1, 5))


def plot(df: pd.DataFrame, window: str, path: Path, note: str = "") -> None:
    years = df["k"] / 12
    a = 1e4 * df[f"cov_{window}"]
    b = 1e4 * df[f"cumsum_{window}"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.6))
    axes_like_paper(ax1, ax2)
    ax1.plot(years, a, color="black", lw=0.8)
    ax1.set_ylabel(r"$10{,}000 \times \mathrm{cov}(r_{i,t}, r_{i,t+k})$")
    ax1.set_title(r"Panel A: Covariances between month $t$ and month $t+k$ returns", fontsize=11)
    ax2.plot(years, b, color="black", lw=0.8)
    ax2.set_ylabel(r"$10{,}000 \times \sum_{\tau=1}^{k} \mathrm{cov}(r_{i,t}, r_{i,t+\tau})$")
    ax2.set_title("Panel B: Cumulative sums of covariances", fontsize=11)
    if note:
        fig.text(0.5, 0.005, note, ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def compare(df: pd.DataFrame, window: str, path: Path, note: str = "") -> None:
    """Overlay on the digitized published figure and print fit statistics."""
    ref = pd.read_csv(REF).set_index("k")
    d = df.set_index("k")
    a, b = 1e4 * d[f"cov_{window}"], 1e4 * d[f"cumsum_{window}"]
    ea, eb = (a - ref["paperA"]).dropna(), (b - ref["paperB"]).dropna()
    spikes = [12 * j for j in range(1, 20)]
    print(f"\nFit vs published Figure 4 ({window} window):")
    print(f"  Panel A  RMSE {np.sqrt((ea ** 2).mean()):.3f} | seasonal lags: bias {ea.loc[spikes].mean():+.3f}, "
          f"RMSE {np.sqrt((ea.loc[spikes] ** 2).mean()):.3f} | other lags: bias {ea.drop(spikes, errors='ignore').mean():+.3f}")
    print(f"  Panel B  RMSE {np.sqrt((eb ** 2).mean()):.2f} | at 1y {b[12]:.1f} vs {ref.paperB[12]:.1f}, "
          f"5y {b[60]:.1f} vs {ref.paperB[60]:.1f}, 10y {b[120]:.1f} vs {ref.paperB[120]:.1f}, "
          f"19.7y {b[236]:.1f} vs {ref.paperB[236]:.1f}")
    years = d.index / 12
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.6))
    axes_like_paper(ax1, ax2)
    ax1.plot(years, ref["paperA"], color="#c0392b", lw=1.1, label="Published (digitized)")
    ax1.plot(years, a, color="black", lw=0.8, label="Ours")
    ax1.set_ylabel(r"$10{,}000 \times \mathrm{cov}$")
    ax1.set_title("Panel A: ours vs published", fontsize=11)
    ax1.legend(loc="upper right", fontsize=8, frameon=False)
    ax2.plot(years, ref["paperB"], color="#c0392b", lw=1.1, label="Published (digitized)")
    ax2.plot(years, b, color="black", lw=0.8, label="Ours")
    ax2.set_ylabel(r"$10{,}000 \times \sum \mathrm{cov}$")
    ax2.set_title("Panel B: ours vs published", fontsize=11)
    ax2.legend(loc="upper right", fontsize=8, frameon=False)
    if note:
        fig.text(0.5, 0.005, note, ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=ROOT / "data/processed/crsp_monthly.parquet")
    ap.add_argument("--window", choices=["later", "both"], default="later")
    ap.add_argument("--sample", choices=["table1", "all"], default="table1")
    a = ap.parse_args()
    prelim = "prelim" in a.panel.name
    tag = ("_prelim" if prelim else "") + ("" if a.sample == "table1" else "_allpairs")
    df = covariances(a.panel, a.sample)
    out_csv = ROOT / "output" / "tables" / f"figure4_covariances{tag}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    note = "PRELIMINARY: CRSP extract without delisting returns" if prelim else ""
    figs = ROOT / "output" / "figures"
    plot(df, a.window, figs / f"figure4{tag}.png", note)
    show = df.set_index("k").loc[[1, 2, 12, 24, 36, 60, 120, 180, 240]]
    print((1e4 * show[["cov_later", "cumsum_later", "cov_both", "cumsum_both"]]).round(2).to_string())
    print(f"\nMonths averaged at k=240: later={show.loc[240, 'months_later']}, both={show.loc[240, 'months_both']}")
    if REF.exists():
        for w in ("later", "both"):
            compare(df, w, figs / f"figure4_vs_paper_{w}{tag}.png", note)
    print(f"\nSaved {out_csv.relative_to(ROOT)}, output/figures/figure4{tag}.png/.pdf and comparison plots")


if __name__ == "__main__":
    main()
