"""Slide figure: return before costs, cost and return after costs, 2003-2024 (measured spreads).
Same data as notebook §2.2-2.3 (data/results/ext2/monthly.parquet, cost_main)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data"
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "grey": "#8a8984"}
plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ae",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 13, "axes.labelcolor": "#52514e", "xtick.color": "#33322f", "ytick.color": "#52514e", "legend.frameon": False})
mon = pd.read_parquet(D / "results" / "ext2" / "monthly.parquet")
mon[["factor", "variant"]] = mon.strategy.str.split("|", expand=True)
mon["month"] = pd.to_datetime(mon.month).dt.to_period("M")
rows = []
for lab, f, v in [("ANN", "ANN", "base"), ("AMN", "AMN", "base"), ("NANN", "NANN", "base"), ("Large-cap ANN", "ANN", "big")]:
    s = mon[(mon.factor == f) & (mon.variant == v)].set_index("month").loc["2003-01":"2024-12"]
    s = s[s.cost_main.notna()]
    n = s.gross - s.cost_main
    t = lambda x: x.mean() / x.std() * np.sqrt(len(x))
    rows.append(dict(strategy=lab, gross=s.gross.mean()*100, tg=t(s.gross), cost=s.cost_main.mean()*100,
                     net=n.mean()*100, tn=t(n), months=len(s)))
T = pd.DataFrame(rows).set_index("strategy"); print(T.round(2))
fig, ax = plt.subplots(figsize=(12, 4.3))
x = np.arange(len(T)); w = 0.26
for k, (col, c, lab) in enumerate([("gross", C["blue"], "before costs"), ("cost", C["grey"], "spread cost"), ("net", C["orange"], "after costs")]):
    b = ax.bar(x + (k - 1) * w, T[col], w, color=c, label=lab)
    for xi, (val, name) in enumerate(zip(T[col], T.index)):
        txt = f"{val:.2f}%"
        if col == "net": txt += f"\n(t {T.tn.iloc[xi]:.2f})"
        ax.annotate(txt, (xi + (k - 1) * w, max(val, 0)), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=11, color="#33322f",
                    fontweight="bold" if col == "net" else "normal")
ax.axhline(0, color="#52514e", lw=0.8)
ax.set_xticks(x, T.index, fontsize=14, fontweight="bold")
ax.set_ylabel("% per month"); ax.set_ylim(min(-0.12, T.net.min() - 0.05), T.gross.max() + 0.17)
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=12)
ax.set_title("Average monthly return before and after trading costs, 2003-2024 (measured spreads)",
             fontweight="bold", fontsize=15, pad=26)
plt.tight_layout()
out = ROOT / "slide_figures" / "Slide 12 - Trading costs.png"
plt.savefig(out, dpi=200, bbox_inches="tight"); print(out)
