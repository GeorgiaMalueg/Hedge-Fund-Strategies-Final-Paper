"""Build the CRSP monthly stock panel used throughout the KLN replication.

Paper rules (Keloharju, Linnainmaa & Nyberg, footnote 4 and table notes):
  * ordinary common shares only            -> shrcd in (10, 11)
  * stocks listed on NYSE, Amex, Nasdaq    -> exchcd in (1, 2, 3)
  * CRSP delisting returns are used; if a delisting return is missing and the
    delisting is performance-related, impute -30% for NYSE/Amex stocks and
    -55% for Nasdaq stocks (Shumway 1997; Shumway & Warther 1999).
    Performance-related = dlstcd 500 or 520-584 (Shumway 1997).

Sources:
  --source wrds (default)
      data/raw/wrds/crsp_msf.parquet + crsp_delist.parquet  (from src/download_wrds.py)
      -> data/processed/crsp_monthly.parquet
  --source csv --csv PATH
      a plain CRSP extract with columns PERMNO,date,SHRCD,EXCHCD,PRC,RET,SHROUT.
      It has NO delisting returns, so the output is PRELIMINARY:
      -> data/processed/crsp_monthly_prelim.parquet

Output columns:
  permno, ym (YYYYMM int), date, ret (delisting-adjusted when available),
  ret_msf (raw monthly return), dlret_used, shrcd, exchcd, prc, shrout,
  me ($ millions, |prc| * shrout / 1000), in_universe (shrcd 10/11 & exchcd 1/2/3)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "wrds"
OUT = ROOT / "data" / "processed"


def performance_related(code: pd.Series) -> pd.Series:
    """Shumway (1997) performance-related delisting codes. Missing code -> False.

    Cast to plain float first: with pandas' nullable Int64, comparisons on a
    missing code return <NA>, and a <NA> in a .where() mask means "replace".
    """
    c = pd.to_numeric(code, errors="coerce").astype(float)
    return ((c == 500) | ((c >= 520) & (c <= 584))).fillna(False).astype(bool)


def finish(df: pd.DataFrame) -> pd.DataFrame:
    df["me"] = df["prc"].abs() * df["shrout"] / 1000.0  # shrout in thousands -> $ millions
    df["in_universe"] = df["shrcd"].isin([10, 11]) & df["exchcd"].isin([1, 2, 3])
    if "permco" not in df:
        df["permco"] = pd.NA
    cols = ["permno", "permco", "ym", "date", "ret", "ret_msf", "dlret_used", "shrcd", "exchcd",
            "prc", "shrout", "me", "in_universe"]
    return df[cols].sort_values(["permno", "ym"], ignore_index=True)


def from_wrds() -> pd.DataFrame:
    msf = pd.read_parquet(RAW / "crsp_msf.parquet")
    dl = pd.read_parquet(RAW / "crsp_delist.parquet")
    if "dlstdt" not in dl.columns:
        raise SystemExit("crsp_delist.parquet is in CIZ format; add the CIZ branch before using it.")

    msf = msf.rename(columns={"ret": "ret_msf"})
    msf["ym"] = msf["date"].dt.year * 100 + msf["date"].dt.month
    msf = msf.drop_duplicates(["permno", "ym"], keep="last")

    dl = dl[dl["dlstcd"].fillna(100) != 100].copy()  # 100 = still active, not a delisting
    dl["ym"] = dl["dlstdt"].dt.year * 100 + dl["dlstdt"].dt.month
    dl = dl.sort_values("dlstdt").drop_duplicates("permno", keep="last")
    dl = dl[["permno", "ym", "dlret", "dlstcd", "dlstdt"]]

    # Delisting month with no msf row: append a row so the delisting return is not lost.
    last = msf.sort_values("ym").groupby("permno").tail(1)
    extra = dl.merge(last[["permno", "ym"]].rename(columns={"ym": "last_ym"}), on="permno")
    extra = extra[extra["ym"] > extra["last_ym"]]
    if len(extra):
        carry = last.set_index("permno")[["permco", "shrcd", "exchcd", "prc", "shrout"]]
        add = extra[["permno", "ym", "dlstdt"]].join(carry, on="permno")
        add["date"] = add["dlstdt"]
        add["ret_msf"] = np.nan
        msf = pd.concat([msf, add.drop(columns="dlstdt")], ignore_index=True)
    print(f"Delisting events: {len(dl):,}; appended rows for delisting months after last msf month: {len(extra):,}")

    df = (msf.merge(dl[["permno", "ym", "dlret", "dlstcd"]], on=["permno", "ym"], how="left")
             .sort_values(["permno", "ym"], ignore_index=True))

    # Exchange used for the Shumway imputation: current exchcd if 1-3, else last listing in 1-3.
    # (computed after sorting with a fresh index so the numpy arrays below line up row by row)
    listed = df["exchcd"].astype(float).where(df["exchcd"].isin([1, 2, 3]))
    exch = listed.groupby(df["permno"]).ffill()
    impute = np.where(exch.isin([1, 2]), -0.30, np.where(exch == 3, -0.55, np.nan))
    df["dlret"] = df["dlret"].astype(float)
    need = (df["dlret"].isna() & performance_related(df["dlstcd"])).to_numpy()
    df["dlret_used"] = np.where(need, impute, df["dlret"].to_numpy())
    if df["dlret_used"].notna().sum() > 2 * len(dl):
        raise SystemExit("Sanity check failed: more delisting returns applied than delisting events.")

    r, d = df["ret_msf"], df["dlret_used"]
    df["ret"] = np.where(r.notna() & d.notna(), (1 + r) * (1 + d) - 1, np.where(r.isna(), d, r))
    print(f"Delisting returns applied: {d.notna().sum():,} (of which imputed: {(need & d.notna()).sum():,})")
    return finish(df)


def from_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"RET": str})
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    df["ym"] = df["date"].dt.year * 100 + df["date"].dt.month
    df["ret_msf"] = pd.to_numeric(df["ret"], errors="coerce")  # letter codes (B, C, ...) -> missing
    df["ret"] = df["ret_msf"]
    df["dlret_used"] = np.nan
    for c in ("shrcd", "exchcd"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return finish(df)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["wrds", "csv"], default="wrds")
    ap.add_argument("--csv", type=Path, help="CRSP CSV extract (for --source csv)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.source == "wrds":
        df, out = from_wrds(), OUT / "crsp_monthly.parquet"
    else:
        df, out = from_csv(a.csv), OUT / "crsp_monthly_prelim.parquet"
        print("PRELIMINARY panel: source has no delisting returns.")
    df.to_parquet(out, index=False)
    u = df[df["in_universe"]]
    print(f"Saved {out.relative_to(ROOT)}: {len(df):,} rows; universe rows {len(u):,}; "
          f"{u['ym'].min()}-{u['ym'].max()}")


if __name__ == "__main__":
    main()
