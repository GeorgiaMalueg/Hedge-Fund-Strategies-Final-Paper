"""Replicate Figure 1, Panel A of Keloharju, Linnainmaa & Nyberg (2021).

Data subpanel: average Fama-MacBeth slope from cross-sectional regressions of
month-t returns on month t-k returns,  r_i,t = a_t + b_t * r_i,t-k + e_i,t,
for k = 1..120 months. One regression per predicted month t (Jan 1963 - Dec 2016,
648 months, lagged months may reach back to 1953); the figure plots 100 x the
average of the monthly slopes b_t.
Sample: common stocks (shrcd 10/11) on NYSE, Amex, Nasdaq with CRSP delisting
returns (data/processed/crsp_monthly.parquet, in_universe).

The paper does not say whether the regression sample is restricted, so both are
computed:
  all     every stock with a return in both months            <- used
  table1  the predicted month t restricted to stocks with >= 5 years of
          same-month history (Table 1's sample; this matched Figure 4 best)
Annual-lag slopes (x100) read off the published Data panel, years 1-10:
  1.68 0.88 0.98 0.90 0.40 0.98 0.70 0.85 0.78 0.72
  all    : 1.68 0.94 0.95 1.04 0.43 1.04 0.80 0.87 0.97 0.92  (gap ~0.11)
  table1 : 1.78 1.30 1.04 1.16 0.43 1.03 0.80 0.87 0.97 0.92  (gap ~0.19)
so, unlike Figure 4, Figure 1 matches the unrestricted sample, as its caption says.

Model subpanels are the paper's theoretical predictions (equations 3, 5 and 8),
drawn without simulation noise and scaled to the data's average slope at annual
lags of years 2-10:
  Model 1  constant expected returns        b at every lag
  Model 2  seasonal expected returns        b at annual lags, 0 otherwise
  Model 3  seasonal, adding up to zero      b at annual lags, -b/11 otherwise

Outputs: output/tables/figure1_slopes.csv, output/figures/figure1.png (2x2, paper
layout, all stocks), output/figures/figure1_table1.png (filtered variant) and
output/slides_handoff/figures/fig1_slide.png (1x3 for the deck).

Run: .venv/bin/python src/figure1.py
"""
from __future__ import annotations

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
from figure4 import month_index  # noqa: E402

K = 120
FIRST, LAST = 196301, 201612
BLUE, ORANGE, DARK, GREY = "#2A78D6", "#E8683A", "#333333", "#BFBFBF"


def slopes(panel: Path = ROOT / "data/processed/crsp_monthly.parquet") -> pd.DataFrame:
    p = pd.read_parquet(panel, columns=["permno", "ym", "ret", "in_universe"])
    months = month_index(194301, LAST)  # 240 months of history for the table1 filter
    p = p[p["in_universe"] & p["ret"].notna() & p["ym"].between(months[0], months[-1])]
    R = p.pivot(index="ym", columns="permno", values="ret").reindex(months).to_numpy(np.float64)
    V = ~np.isnan(R)
    R0 = np.where(V, R, 0.0)
    ws = WindowSums(demean_rows(R), first=240)
    elig = np.zeros_like(V)
    elig[240:] = ws.window(12, 240).n_same >= 5
    del ws, R
    pred = (months >= FIRST) & (months <= LAST)

    out = {"k": np.arange(1, K + 1)}
    for name, filt in (("all", None), ("table1", elig)):
        b_mean, b_t, n_avg = [], [], []
        for k in range(1, K + 1):
            m = V[:-k] & V[k:]                          # row j: lagged month j, predicted month j+k
            if filt is not None:
                m &= filt[k:]
            x, y = R0[:-k] * m, R0[k:] * m
            n = m.sum(1)
            sx, sy = x.sum(1), y.sum(1)
            sxy, sxx = (x * y).sum(1), (x * x).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                b = (sxy - sx * sy / n) / (sxx - sx * sx / n)
            sel = pred[k:] & (n >= 10) & np.isfinite(b)
            bb = b[sel]
            b_mean.append(bb.mean())
            b_t.append(bb.mean() / (bb.std(ddof=1) / np.sqrt(len(bb))))
            n_avg.append(n[sel].mean())
        out[f"b_{name}"] = np.array(b_mean)
        out[f"t_{name}"] = np.array(b_t)
        out[f"n_{name}"] = np.array(n_avg)
    return pd.DataFrame(out)


def models(b_ann: float) -> dict[str, np.ndarray]:
    k = np.arange(1, K + 1)
    annual = k % 12 == 0
    return {"m1": np.full(K, b_ann),
            "m2": np.where(annual, b_ann, 0.0),
            "m3": np.where(annual, b_ann, -b_ann / 11)}


def style(ax, ylab=True):
    ax.axhline(0, color=GREY, lw=0.8, zorder=0)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(-1.2, 2.0)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("Lag, years")
    if ylab:
        ax.set_ylabel("Slope × 100")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def draw_model(ax, y, spike_col, base_col):
    k = np.arange(1, K + 1)
    ax.plot(k / 12, y, color=spike_col, lw=1.4)
    off = k % 12 != 0
    ax.plot(k[off] / 12, np.where(off, y, np.nan)[off], ".", color=base_col, ms=2.5)


def draw_data(ax, b):
    k = np.arange(1, K + 1)
    ax.plot(k / 12, b, color=DARK, lw=1.0)
    ann = k % 12 == 0
    ax.scatter(k[ann] / 12, b[ann], s=14, color=BLUE, zorder=3)


def main() -> None:
    df = slopes()
    out_csv = ROOT / "output/tables/figure1_slopes.csv"
    df.round(6).to_csv(out_csv, index=False)
    annual = df.k % 12 == 0
    for name in ("all", "table1"):
        b = 100 * df[f"b_{name}"]
        print(f"{name:7s} lag1 {b.iloc[0]:6.2f}  lag12 {b[df.k == 12].iloc[0]:5.2f}  "
              f"annual yrs2-10 mean {b[annual & (df.k >= 24)].mean():5.2f}  "
              f"non-annual yrs2-10 mean {b[~annual & (df.k > 12)].mean():6.3f}  "
              f"avg N {df[f'n_{name}'].mean():.0f}")
    print(f"Saved {out_csv.relative_to(ROOT)}")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GREY,
                         "xtick.color": "#595959", "ytick.color": "#595959", "axes.labelcolor": "#595959"})
    for name in ("all", "table1"):
        b = 100 * df[f"b_{name}"].to_numpy()
        b_ann = b[(annual & (df.k >= 24)).to_numpy()].mean()
        m = models(b_ann)
        # 2x2, paper layout
        fig, axs = plt.subplots(2, 2, figsize=(8, 5.6), dpi=200, sharey=True)
        draw_data(axs[0, 0], b); axs[0, 0].set_title("Data (our CRSP replication)", fontsize=10)
        draw_model(axs[0, 1], m["m1"], DARK, DARK); axs[0, 1].set_title("Model 1: constant expected returns", fontsize=10)
        draw_model(axs[1, 0], m["m2"], BLUE, GREY); axs[1, 0].set_title("Model 2: seasonal expected returns", fontsize=10)
        draw_model(axs[1, 1], m["m3"], BLUE, ORANGE); axs[1, 1].set_title("Model 3: seasonal, adding up to zero", fontsize=10)
        for (i, j), ax in np.ndenumerate(axs):
            style(ax, ylab=(j == 0))
        fig.tight_layout()
        fig.savefig(ROOT / f"output/figures/figure1{'' if name == 'all' else '_table1'}.png")
        plt.close(fig)
        if name != "all":
            continue
        # 1x3 for the slide: risk prediction, mispricing prediction, data
        fig, axs = plt.subplots(1, 3, figsize=(9.3, 2.75), dpi=250, sharey=True)
        draw_model(axs[0], m["m2"], BLUE, GREY)
        axs[0].set_title("If it's risk: nothing given back", fontsize=10.5, color=DARK)
        draw_model(axs[1], m["m3"], BLUE, ORANGE)
        axs[1].set_title("If it's mispricing: given back", fontsize=10.5, color=DARK)
        draw_data(axs[2], b)
        axs[2].set_title("What the data show, 1963–2016", fontsize=10.5, color=DARK)
        for j, ax in enumerate(axs):
            style(ax, ylab=(j == 0))
        axs[1].annotate("other months\nslightly negative", xy=(5.5, -b_ann / 11), xytext=(4.2, -0.95),
                        color=ORANGE, fontsize=9, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
        axs[0].annotate("other months\nexactly zero", xy=(5.5, 0), xytext=(4.2, -0.95),
                        color="#595959", fontsize=9, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
        fig.tight_layout(w_pad=1.2)
        fig.savefig(ROOT / "output/slides_handoff/figures/fig1_slide.png")
        plt.close(fig)
    print("Saved output/figures/figure1.png, figure1_table1.png, output/slides_handoff/figures/fig1_slide.png")


if __name__ == "__main__":
    main()
