"""Replicate Table 7 of Keloharju, Linnainmaa & Nyberg (2021): factor returns and correlations.

Panel A: average monthly % return, standard deviation and t-value, Jan 1963 - Dec 2016.
Panel B: monthly return correlations.
MKTRF, SMB, HML, UMD, LTREV come from Ken French's data library (the paper's LTREV
is French's: "another HML-like factor ... five-year-skip-a-year return (Fama and
French 1996)"). ANN, NANN, AMN come from src/factors.py.

Factor-construction choice settled against the published table (1963-2016):
  history rule  ANN mean/sd/t        NANN               AMN
  table1        0.61/1.86/8.38       0.45/2.33/4.87     0.67/1.71/9.91   <- used
  any           0.55/1.78/7.85       0.44/2.27/4.95     0.63/1.64/9.83
  full          0.64/2.16/7.57       0.42/2.23/4.81     0.72/2.13/8.64
  paper         0.61/1.85/8.37       0.45/2.33/4.89     0.67/1.71/9.93

Run: .venv/bin/python src/table7.py   (after src/factors.py)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Ken French factor files: the May 2020 archived version (202003 CRSP) matches the paper's
# Table 7 rows to 0.02 vs 0.11 for today's file (see data/raw/ARCHIVED_FRENCH_FILES.md).
FRENCH = {"2020": ROOT / "data" / "raw" / "french_2020", "current": ROOT / "data" / "raw" / "french"}
ORDER = ["MKTRF", "SMB", "HML", "UMD", "LTREV", "ANN", "NANN", "AMN"]
NAMES = {"MKTRF": "Market", "SMB": "Size", "HML": "Value", "UMD": "Momentum", "LTREV": "Long-term reversal",
         "ANN": "Seasonality", "NANN": "Seasonal reversal", "AMN": "Annual - Non-annual"}


def factor_returns(factors: Path, lo: int = 196301, hi: int = 201612, french: str = "2020") -> pd.DataFrame:
    """Monthly % returns of all eight factors, indexed by YYYYMM."""
    FR = FRENCH[french]
    ff = pd.read_parquet(FR / "ff3__main__monthly.parquet").set_index("date")
    umd = pd.read_parquet(FR / "umd__main__monthly.parquet").set_index("date").iloc[:, 0]
    ltr = pd.read_parquet(FR / "ltrev__main__monthly.parquet").set_index("date").iloc[:, 0]
    s = pd.read_parquet(factors).set_index("ym")[["ANN", "NANN", "AMN"]] * 100
    f = pd.concat([ff["Mkt-RF"].rename("MKTRF"), ff["SMB"], ff["HML"], umd.rename("UMD"),
                   ltr.rename("LTREV"), s], axis=1)
    return f.loc[lo:hi, ORDER]


def panel_a(f: pd.DataFrame) -> pd.DataFrame:
    n = f.notna().sum()
    return pd.DataFrame({"name": [NAMES[c] for c in f.columns], "mean": f.mean(), "sd": f.std(),
                         "t": f.mean() / f.std() * np.sqrt(n), "months": n})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factors", type=Path, default=ROOT / "data/processed/seasonal_factors.parquet")
    ap.add_argument("--french", choices=["2020", "current"], default="2020",
                    help="Ken French factor file version (archived May 2020, or today's)")
    a = ap.parse_args()
    f = factor_returns(a.factors, french=a.french)
    A = panel_a(f)
    B = f.corr()
    out = ROOT / "output" / "tables"
    A.round(4).to_csv(out / "table7_panelA.csv", index_label="factor")
    B.round(4).to_csv(out / "table7_panelB.csv", index_label="factor")

    refA = pd.read_csv(ROOT / "data/reference/kln_table7_panelA.csv").set_index("factor")
    refB = pd.read_csv(ROOT / "data/reference/kln_table7_panelB.csv").set_index("factor")
    print("Panel A: monthly % returns, Jan 1963 - Dec 2016 (ours / paper)")
    print(f"{'factor':7s} {'name':22s} {'mean':>14s} {'sd':>14s} {'t':>14s}")
    for c in ORDER:
        r, p = A.loc[c], refA.loc[c]
        print(f"{c:7s} {r['name']:22s} {r['mean']:6.2f} / {p['mean']:5.2f} {r['sd']:6.2f} / {p['sd']:5.2f} {r['t']:6.2f} / {p['t']:5.2f}")
    print("\nPanel B: correlations (ours / paper)")
    print(f"{'':7s}" + "".join(f"{c:>13s}" for c in ORDER))
    diffs = []
    for i, r in enumerate(ORDER):
        cells = []
        for j, c in enumerate(ORDER):
            if j > i:
                cells.append(f"{'':>13s}")
                continue
            cells.append(f"{B.loc[r, c]:6.2f}/{refB.loc[r, c]:5.2f} ")
            if j < i:
                diffs.append(B.loc[r, c] - refB.loc[r, c])
        print(f"{r:7s}" + "".join(cells))
    d = np.abs(diffs)
    print(f"\nCorrelations: mean |diff| {d.mean():.3f}, max |diff| {d.max():.2f}, within 0.02: {(d <= 0.02).sum()}/{len(d)}")
    print(f"Saved {(out / 'table7_panelA.csv').relative_to(ROOT)} and table7_panelB.csv")


if __name__ == "__main__":
    main()
