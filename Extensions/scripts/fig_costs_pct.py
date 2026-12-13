"""Slide figure: gross vs net of trading costs, cumulative return in % (monthly returns added up).
Same data as notebook §2 cell 'Gross vs net of trading costs'; only the y-axis units differ."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data"
C = {"blue": "#2a78d6", "orange": "#eb6834", "grey": "#8a8984"}
plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ae",
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2.2, "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e", "legend.frameon": False})
mon = pd.read_parquet(D / "results" / "ext2" / "monthly.parquet")
mon[["factor", "variant"]] = mon.strategy.str.split("|", expand=True)
mon["month"] = pd.to_datetime(mon.month).dt.to_period("M")
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
for a, f in zip(ax, ["ANN", "NANN", "AMN"]):
    s = mon[(mon.factor == f) & (mon.variant == "base")].set_index("month").loc["1963":"2024"]
    x = s.index.to_timestamp()
    g = s.gross.cumsum() * 100; n = (s.gross - s.cost_main).cumsum() * 100
    a.plot(x, g, color=C["blue"], label="before costs")
    a.plot(x, n, color=C["orange"], label="after costs")
    a.axvline(pd.Timestamp("2003-01-01"), color=C["grey"], ls="--", lw=1)
    a.axhline(0, color="#52514e", lw=0.8)
    a.set(title=f)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0%"))
    for ser, col in [(g, C["blue"]), (n, C["orange"])]:
        a.annotate(f"{ser.iloc[-1]:+.0f}%", (x[-1], ser.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                   va="center", color=col, fontsize=11, fontweight="bold")
    post = s.loc["2003":]; print(f, "gross total", round(g.iloc[-1]), "net total", round(n.iloc[-1]),
        "| 2003-2024 gross sum", round(post.gross.sum()*100), "net sum", round((post.gross-post.cost_main).sum()*100))
ax[0].set_ylabel("cumulative return (%)"); ax[0].legend(loc="upper left")
ax[0].text(pd.Timestamp("2004-01-01"), 0.97, "measured costs\nfrom 2003", transform=ax[0].get_xaxis_transform(), va="top", fontsize=10, color="#52514e")
plt.suptitle("Return before and after trading costs, 1963-2024 (monthly returns added up)", fontweight="bold", fontsize=15, y=1.0)
plt.tight_layout()
out = ROOT / "slide_figures" / "Backup - Trading costs 1963-2024.png"
plt.savefig(out, dpi=200, bbox_inches="tight"); print(out)
