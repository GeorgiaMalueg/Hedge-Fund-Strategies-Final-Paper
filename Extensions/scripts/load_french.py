"""Parse Ken French CSVs (data/french/) into tidy monthly tables, returns in decimals.

Outputs: data/french/ff_monthly.parquet (MKTRF, SMB, HML, RMW, CMA, RF, UMD, STREV, LTREV)
         data/french/ind48_vw_monthly.parquet (value-weighted 48 industries)
"""
import io

import pandas as pd

from massive_client import ROOT

FR = ROOT / "data" / "french"


def monthly_block(fname, block=0):
    """Return the `block`-th table of YYYYMM rows in a French CSV."""
    lines = (FR / fname).read_text(errors="ignore").splitlines()
    blocks, cur, header = [], [], None
    for ln in lines:
        first = ln.split(",")[0].strip()
        if first.isdigit() and len(first) == 6:
            cur.append(ln)
        else:
            if cur:
                blocks.append((header, cur))
                cur = []
            if ln.strip().startswith(","):
                header = ln
    if cur:
        blocks.append((header, cur))
    header, rows = blocks[block]
    df = pd.read_csv(io.StringIO("\n".join([header] + rows)), index_col=0)
    df.columns = [c.strip() for c in df.columns]
    df.index = pd.to_datetime(df.index.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    df.index.name = "month"
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)
    return df.mask(df <= -99.99) / 100  # -99.99 / -999 are French's missing codes


ff3 = monthly_block("F-F_Research_Data_Factors.csv")
ff5 = monthly_block("F-F_Research_Data_5_Factors_2x3.csv")
mom = monthly_block("F-F_Momentum_Factor.csv")
st = monthly_block("F-F_ST_Reversal_Factor.csv")
lt = monthly_block("F-F_LT_Reversal_Factor.csv")

ff = pd.concat([ff3.rename(columns={"Mkt-RF": "MKTRF"})[["MKTRF", "SMB", "HML", "RF"]],
                ff5[["RMW", "CMA"]], mom.iloc[:, 0].rename("UMD"),
                st.iloc[:, 0].rename("STREV"), lt.iloc[:, 0].rename("LTREV")], axis=1, sort=True)
ff.to_parquet(FR / "ff_monthly.parquet")

ind = monthly_block("48_Industry_Portfolios.csv", block=0)  # first block = value-weighted monthly
ind.to_parquet(FR / "ind48_vw_monthly.parquet")

print(f"ff_monthly: {ff.index.min():%Y-%m} to {ff.index.max():%Y-%m}, columns {list(ff.columns)}")
print(f"ind48: {ind.index.min():%Y-%m} to {ind.index.max():%Y-%m}, {ind.shape[1]} industries")
s = ff.loc["1963":"2016"] * 100
print("1963-2016 mean %: " + ", ".join(f"{c} {s[c].mean():.2f}" for c in ["MKTRF", "SMB", "HML", "UMD", "LTREV"]))
print("paper Table 7:      MKTRF 0.52, SMB 0.23, HML 0.38, UMD 0.66, LTREV 0.29")
