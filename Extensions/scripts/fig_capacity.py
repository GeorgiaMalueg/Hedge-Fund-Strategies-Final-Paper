"""Slide figure: large-cap ANN net return after spreads and square-root price impact, by fund size, 2003-2024.
Data: data/results/followups/largecap_impact.parquet (scripts/fu_largecap.py, notebook §8.2)."""
from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
C = {"blue": "#2a78d6", "orange": "#eb6834", "green": "#1baf7a"}
plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ae",
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 13, "axes.labelcolor": "#52514e", "xtick.color": "#33322f", "ytick.color": "#52514e", "legend.frameon": False})
d = pd.read_parquet(ROOT / "data/results/followups/largecap_impact.parquet")
d = d[d.period == "2003-2024"]
labels = {1e7: "$10M", 1e8: "$100M", 3e8: "$300M", 1e9: "$1B", 3e9: "$3B", 1e10: "$10B"}
fig, ax = plt.subplots(figsize=(8.6, 4.1))
for Y, ls, lab in [(0.5, "-", "price impact Y = 0.5 (mid-range)"), (1.0, "--", "price impact Y = 1 (academic estimate)")]:
    s = d[d.Y == Y].sort_values("fund size $")
    ax.plot(s["fund size $"], s["net %"], ls=ls, marker="o", color=C["blue"], lw=2.4, label=lab)
    if Y == 0.5:
        for x, y in zip(s["fund size $"], s["net %"]):
            ax.annotate(f"{y:+.2f}%", (x, y), xytext=(0, 10) if y > 0 else (14, 8), textcoords="offset points", ha="center" if y > 0 else "left", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
                        fontsize=11, fontweight="bold", color="#33322f")
ax.axhline(0, color="#52514e", lw=1)
ax.axhspan(0, 0.75, color=C["green"], alpha=0.06, lw=0)
ax.text(5e9, 0.3, "makes money", color=C["green"], fontsize=11, ha="center", va="center")
ax.set_xscale("log"); ax.set_xticks(list(labels), list(labels.values()))
ax.minorticks_off()
ax.set_ylim(-3.3, 0.75); ax.set_xlim(7e6, 1.45e10)
ax.set(xlabel="fund size ($ on each side)", ylabel="return after costs (% per month)")
ax.set_title("Large-cap ANN after spreads and price impact, 2003-2024", fontweight="bold", fontsize=14)
ax.legend(loc="lower left", fontsize=11)
plt.tight_layout()
out = ROOT / "slide_figures" / "Slide 13 - Capacity.png"
plt.savefig(out, dpi=200, bbox_inches="tight"); print(out)
