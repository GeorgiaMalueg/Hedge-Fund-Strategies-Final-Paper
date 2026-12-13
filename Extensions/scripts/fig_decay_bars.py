"""Slide figure: average monthly factor return (%) in each window around the two papers' sample ends and publications.
Data: data/results/ext3/period_means.parquet (scripts/ext3_publication.py, notebook §3)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
C = {"ANN": "#2a78d6", "NANN": "#eb6834", "AMN": "#1baf7a"}
plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ae",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 12, "axes.labelcolor": "#52514e", "xtick.color": "#33322f", "ytick.color": "#52514e", "legend.frameon": False})
pm = pd.read_parquet(ROOT / "data/results/ext3/period_means.parquet")
order = ["1963-2002", "2003-2008/01", "2008/02-2016", "2017-2020/06", "2020/07-2025"]
labels = ["1963–2002\nHeston-Sadka\nsample", "2003–Jan 2008\nafter their sample,\nbefore publication",
          "Feb 2008–2016\nafter Heston-Sadka\npublished", "2017–Jun 2020\nafter this paper's sample,\nbefore publication",
          "Jul 2020–2025\nafter this paper\npublished"]
g = pm.pivot(index="period", columns="factor", values="mean %").loc[order, ["ANN", "NANN", "AMN"]]
print(g.round(2))
fig, ax = plt.subplots(figsize=(12, 4.4))
x = np.arange(len(order)); w = 0.26
for k, f in enumerate(g.columns):
    ax.bar(x + (k - 1) * w, g[f], w, color=C[f], label=f)
    for xi, v in enumerate(g[f]):
        ax.annotate(f"{v:.2f}", (xi + (k - 1) * w, v), xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=10, color="#33322f")
for xi in (0.5, 2.5):
    ax.axvline(xi, color="#8a8984", ls="--", lw=1)
ax.text(0.52, 0.93, "Heston-Sadka\nsample ends", fontsize=9, color="#52514e", va="top")
ax.text(2.52, 0.93, "this paper's\nsample ends", fontsize=9, color="#52514e", va="top")
ax.axhline(0, color="#52514e", lw=0.8)
ax.set_xticks(x, labels, fontsize=10.5)
ax.set_ylabel("% per month"); ax.set_ylim(-1.05, 1.0)
ax.legend(loc="lower left", ncol=3, fontsize=11)
ax.set_title("Average monthly return before and after each paper's sample and publication", fontweight="bold", fontsize=14)
plt.tight_layout()
out = ROOT / "slide_figures" / "Slide 14 - Decay.png"
plt.savefig(out, dpi=200, bbox_inches="tight"); print(out)
