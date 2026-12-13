"""Book equity by PERMNO and fiscal year, for the log(BE/ME) control in Table 1.

Paper (footnote 4): "We use the book values of equity from the annual Compustat
files, supplemented with the Davis, Fama, and French (2000) data, and follow the
standard conventions to time this information."

Definition (Fama-French / Ken French's data library):
  BE = SE + TXDITC - PS
  SE = SEQ; if missing CEQ + PSTK; if missing AT - LT
  PS = PSTKRV; if missing PSTKL; if missing PSTK; if missing 0
  TXDITC missing -> 0
Fiscal year = calendar year of DATADATE (the last report if a firm has two in a year).
GVKEY -> PERMNO via the CCM link table (LU/LC links, primary P/C), valid at DATADATE.
Davis-Fama-French BE (Ken French's Historical_BE_Data, by PERMNO) fills permno-years
that have no usable Compustat BE.

Output: data/processed/book_equity.parquet (permno, fyear_cal, be, source)
Run:    .venv/bin/python src/book_equity.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def compustat_be() -> pd.DataFrame:
    f = pd.read_parquet(ROOT / "data/raw/wrds/comp_funda.parquet")
    se = f["seq"].fillna(f["ceq"] + f["pstk"]).fillna(f["at"] - f["lt"])
    ps = f["pstkrv"].fillna(f["pstkl"]).fillna(f["pstk"]).fillna(0.0)
    f["be"] = se + f["txditc"].fillna(0.0) - ps
    f["fyear_cal"] = f["datadate"].dt.year
    f = f.dropna(subset=["be"]).sort_values("datadate").drop_duplicates(["gvkey", "fyear_cal"], keep="last")

    link = pd.read_parquet(ROOT / "data/raw/wrds/ccm_link.parquet")
    link["linkenddt"] = link["linkenddt"].fillna(pd.Timestamp("2099-12-31"))
    m = f[["gvkey", "datadate", "fyear_cal", "be"]].merge(
        link[["gvkey", "lpermno", "linkprim", "linkdt", "linkenddt"]], on="gvkey")
    m = m[(m["datadate"] >= m["linkdt"]) & (m["datadate"] <= m["linkenddt"])]
    # one BE per permno-year: prefer primary link, then latest report
    m["prim"] = (m["linkprim"] == "P").astype(int)
    m = m.sort_values(["prim", "datadate"]).drop_duplicates(["lpermno", "fyear_cal"], keep="last")
    return m.rename(columns={"lpermno": "permno"})[["permno", "fyear_cal", "datadate", "be"]].assign(source="compustat")


def dff_be() -> pd.DataFrame:
    d = pd.read_parquet(ROOT / "data/raw/french/dff_be__annual.parquet")
    d = d.rename(columns={"year": "fyear_cal"})
    d["datadate"] = pd.to_datetime(d["fyear_cal"].astype(str) + "-12-31")  # Moody's data: calendar year ends
    return d.assign(source="dff")


def build() -> pd.DataFrame:
    c, d = compustat_be(), dff_be()
    d = d[~d.set_index(["permno", "fyear_cal"]).index.isin(c.set_index(["permno", "fyear_cal"]).index)]
    be = pd.concat([c, d], ignore_index=True)
    be["permno"] = be["permno"].astype(int)
    return be.sort_values(["permno", "fyear_cal"], ignore_index=True)


def main() -> None:
    be = build()
    out = ROOT / "data" / "processed" / "book_equity.parquet"
    be.to_parquet(out, index=False)
    print(f"Saved {out.relative_to(ROOT)}: {len(be):,} permno-years "
          f"({(be.source == 'compustat').sum():,} Compustat, {(be.source == 'dff').sum():,} Davis-Fama-French); "
          f"BE <= 0: {(be.be <= 0).mean():.1%}")
    print(be.groupby((be.fyear_cal // 10) * 10).agg(n=("be", "size"), dff=("source", lambda s: (s == "dff").sum())).T.to_string())


if __name__ == "__main__":
    main()
