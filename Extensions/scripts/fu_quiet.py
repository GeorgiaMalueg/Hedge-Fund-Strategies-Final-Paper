"""Follow-up #4: are seasonality and seasonal reversal absent in "quiet" months?

Ext. 7 found that in 1975-2024 both effects are weak in months that are neither mood months (Jan, Mar, Sep, Oct)
nor expected earnings-announcement months. Tests here (Fama-MacBeth, Table 1 controls, slopes x100):
  1. Pooled interaction regression: same, other, quiet, same x quiet, other x quiet (a direct test).
  2. The same, by sub-period (1975-1999, 2000-2024) and for all-but-microcaps.
  3. A broader definition of "event month" that also counts expected dividend months (quiet2).
  4. Separate regressions in quiet vs event months, by sub-period.
Output: data/results/followups/quiet.parquet
"""
import numpy as np
import pandas as pd

from massive_client import ROOT

OUT = ROOT / "data" / "results" / "followups"
OUT.mkdir(parents=True, exist_ok=True)

P = pd.read_parquet(ROOT / "data" / "results" / "ext7" / "panel.parquet")
div = pd.read_parquet(ROOT / "data" / "results" / "ext1" / "panel.parquet", columns=["permno", "month", "exp_div"])
P = P.merge(div, on=["permno", "month"], how="left")
P = P[P.year.between(1975, 2024) & P.exp_ea.notna()].copy()
P["quiet"] = (~P.mood & (P.exp_ea == 0)).astype(float)
P["quiet2"] = (~P.mood & (P.exp_ea == 0) & (P.exp_div.fillna(0) == 0)).astype(float)
for q in ["quiet", "quiet2"]:
    P[f"same_x_{q}"], P[f"other_x_{q}"] = P.same * P[q], P.other * P[q]

CTRL = ["logme", "log_bm", "r1", "r12_2", "r60_13"]


def fm(df, xs, min_n=30):
    rows = []
    for m, g in df.groupby("month"):
        g = g.dropna(subset=["ret"] + xs)
        if len(g) < min_n:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[x].values for x in xs])
        b, *_ = np.linalg.lstsq(X, g.ret.values, rcond=None)
        rows.append(dict(zip(xs, b[1:] * 100), month=m, n=len(g)))
    B = pd.DataFrame(rows).set_index("month")
    out = {x: {"coef": B[x].mean(), "t": B[x].mean() / B[x].std() * np.sqrt(len(B))} for x in xs}
    out["avg N"] = {"coef": B.n.mean(), "t": np.nan}
    out["months"] = {"coef": len(B), "t": np.nan}
    return pd.DataFrame(out).T


res = {}
periods = {"1975-2024": (1975, 2024), "1975-1999": (1975, 1999), "2000-2024": (2000, 2024)}
for pname, (a, b) in periods.items():
    S = P[P.year.between(a, b)]
    for samp, slab in [(S, "all"), (S[~S.micro], "no micro")]:
        for q in ["quiet", "quiet2"]:
            res[(pname, slab, f"interaction: {q}")] = fm(samp, CTRL + ["same", "other", q, f"same_x_{q}", f"other_x_{q}"])
        res[(pname, slab, "quiet months only")] = fm(samp[samp.quiet == 1], CTRL + ["same", "other"])
        res[(pname, slab, "event months only")] = fm(samp[samp.quiet == 0], CTRL + ["same", "other"])
out = pd.concat(res, names=["period", "sample", "spec", "var"])
out.to_parquet(OUT / "quiet.parquet")
share = P.groupby("year").quiet.mean()
print(f"share of stock-months that are quiet: {P.quiet.mean():.2f} (quiet2: {P.quiet2.mean():.2f})")
keep = ["same", "other", "quiet", "same_x_quiet", "other_x_quiet", "quiet2", "same_x_quiet2", "other_x_quiet2", "avg N"]
show = out.reset_index()
show = show[show["var"].isin(keep)]
show["cell"] = [f"{c:.2f} ({t:.2f})" if pd.notna(t) else f"{c:,.0f}" for c, t in zip(show.coef, show.t)]
print(show.pivot_table(index=["period", "sample", "spec"], columns="var", values="cell", aggfunc="first")[
    [k for k in keep if k in show["var"].unique()]].to_string())
