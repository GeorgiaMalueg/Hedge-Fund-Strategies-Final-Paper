"""Download CRSP and Compustat data from WRDS for the KLN replication.

Pulls (all saved to data/raw/wrds/ as parquet):
  crsp_msf.parquet        CRSP monthly stock file, ordinary common shares, 1925-12 onward
                          (returns, prices, shares, exchange/share codes, SIC)
  crsp_delist.parquet     CRSP delisting returns and codes (Shumway adjustment)
  comp_funda.parquet      Compustat annual fundamentals needed for book equity
  ccm_link.parquet        CRSP-Compustat link table
  manifest.json           row counts, date ranges, which CRSP format was used

Tables/figures served: 1, 2, 7, 8, 9, A1 and Figures 4, 6.

Legacy CRSP (crsp.msf / msenames / msedelist) is used if available; otherwise the
script falls back to the CIZ format (crsp.msf_v2 / crsp.stkdelists).

Run in your own terminal (it prompts for your WRDS password and WRDS sends a
Duo push you must approve):
    .venv/bin/python src/download_wrds.py
Optional: put WRDS_USERNAME=<your username> in .env to skip the username prompt.
Dry run (prints SQL, no connection):
    .venv/bin/python src/download_wrds.py --dry-run
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "wrds"
START = "1925-12-01"  # CRSP monthly begins Dec 1925; signals need 20y lookback

# ---------------------------------------------------------------- SQL (legacy)
SQL_MSF_LEGACY = """
select m.permno, m.permco, m.date, m.ret, m.retx, m.prc, m.shrout, m.vol,
       m.cfacpr, m.cfacshr,
       n.shrcd, n.exchcd, n.siccd, n.ticker, n.ncusip, n.comnam
from crsp.msf as m
join crsp.msenames as n
  on m.permno = n.permno and m.date between n.namedt and n.nameendt
where m.date >= :lo and m.date < :hi
  and n.shrcd in (10, 11)
"""

SQL_DELIST_LEGACY = """
select permno, dlstdt, dlstcd, dlret, dlretx, dlpdt, nwperm, nwcomp
from crsp.msedelist
"""

# ------------------------------------------------------------------- SQL (CIZ)
# CRSP's documented CIZ equivalent of shrcd 10/11 is:
#   sharetype='NS', securitytype='EQTY', securitysubtype='COM',
#   usincflg='Y', issuertype in ('ACOR','CORP')
CIZ_MSF_WANTED = [
    "permno", "permco", "mthcaldt", "mthret", "mthretx", "mthprc", "shrout", "mthvol",
    "mthcap", "primaryexch", "conditionaltype", "tradingstatusflg", "sharetype",
    "securitytype", "securitysubtype", "usincflg", "issuertype", "siccd", "ticker",
    "cusip", "issuernm",
]
CIZ_RENAME = {"mthcaldt": "date", "mthret": "ret", "mthretx": "retx",
              "mthprc": "prc", "mthvol": "vol"}
SQL_DELIST_CIZ = "select * from crsp.stkdelists"

# ------------------------------------------------------------------- Compustat
SQL_FUNDA = """
select gvkey, datadate, fyear, fyr, conm, curcd,
       seq, ceq, at, lt, mib, pstk, pstkl, pstkrv, txditc, txdb, itcb
from comp.funda
where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'
  and datadate >= '1950-01-01'
"""

SQL_CCM = """
select gvkey, liid, linktype, linkprim, lpermno, lpermco, linkdt, linkenddt
from crsp.ccmxpf_lnkhist
where linktype in ('LU', 'LC') and linkprim in ('P', 'C')
"""

NUMERIC = ["ret", "retx", "prc", "shrout", "vol", "cfacpr", "cfacshr", "mthcap",
           "dlret", "dlretx", "seq", "ceq", "at", "lt", "mib", "pstk", "pstkl",
           "pstkrv", "txditc", "txdb", "itcb", "delret"]


def decades(start_year: int = 1925, end_year: int | None = None):
    end_year = end_year or pd.Timestamp.today().year + 1
    y = start_year
    while y <= end_year:
        lo = f"{y}-12-01" if y == 1925 else f"{y}-01-01"
        hi_y = min(y + 10 - (y % 10), end_year + 1)
        yield lo, f"{hi_y}-01-01"
        y = hi_y


def clean(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if c in NUMERIC:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        elif c in ("permno", "permco", "lpermno", "lpermco", "shrcd", "exchcd",
                   "siccd", "dlstcd", "nwperm", "fyear", "fyr"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
        elif c.endswith("dt") or c in ("date", "datadate", "dlstdt", "dlpdt"):
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def connect():
    load_dotenv(ROOT / ".env")
    user = os.environ.get("WRDS_USERNAME") or input("WRDS username: ").strip()
    pw = getpass.getpass(f"WRDS password for {user}: ")
    url = URL.create("postgresql+psycopg", username=user, password=pw,
                     host="wrds-pgdata.wharton.upenn.edu", port=9737, database="wrds",
                     query={"sslmode": "require", "application_name": "fin572_kln"})
    print("Connecting... approve the Duo push on your phone if prompted.")
    eng = create_engine(url, pool_pre_ping=True)
    try:
        with eng.connect() as c:
            c.execute(text("select 1"))
    except OperationalError as e:
        msg = str(e.orig) if getattr(e, "orig", None) else str(e)
        if "authentication failed" in msg:
            sys.exit(
                f"\nWRDS rejected the login for user '{user}'. Check:\n"
                "  1. This is your WRDS username (as used at wrds-www.wharton.upenn.edu),\n"
                "     not your university NetID.\n"
                "  2. If you log in to WRDS through university single sign-on, you may need to\n"
                "     set a WRDS password for direct database access.\n"
                "  3. You approved the Duo push in time (no push = rerun and watch your phone).\n"
                "  4. The password was typed correctly (it is hidden as you type).\n"
                "Tip: put WRDS_USERNAME=<username> in .env to skip the username prompt.")
        sys.exit(f"\nCould not connect to WRDS: {msg}")
    print("Connected.")
    return eng


def table_exists(eng, schema: str, table: str) -> bool:
    q = text("select 1 from information_schema.tables "
             "where table_schema = :s and table_name = :t")
    with eng.connect() as c:
        return c.execute(q, {"s": schema, "t": table}).first() is not None


def columns(eng, schema: str, table: str) -> list[str]:
    q = text("select column_name from information_schema.columns "
             "where table_schema = :s and table_name = :t")
    with eng.connect() as c:
        return [r[0] for r in c.execute(q, {"s": schema, "t": table})]


def read(eng, sql: str, **params) -> pd.DataFrame:
    with eng.connect() as c:
        return clean(pd.read_sql(text(sql), c, params=params))


def pull_msf(eng, fmt: str) -> pd.DataFrame:
    if fmt == "legacy":
        sql = SQL_MSF_LEGACY
    else:
        have = set(columns(eng, "crsp", "msf_v2"))
        cols = [c for c in CIZ_MSF_WANTED if c in have]
        missing = {"permno", "mthcaldt", "mthret", "mthprc", "shrout"} - have
        if missing:
            sys.exit(f"crsp.msf_v2 is missing {missing}. Columns available: {sorted(have)}")
        sql = (f"select {', '.join(cols)} from crsp.msf_v2 "
               "where mthcaldt >= :lo and mthcaldt < :hi "
               "and sharetype = 'NS' and securitytype = 'EQTY' and securitysubtype = 'COM' "
               "and usincflg = 'Y' and issuertype in ('ACOR', 'CORP')")
    parts = []
    for lo, hi in decades():
        t0 = time.time()
        df = read(eng, sql, lo=lo, hi=hi)
        if fmt == "ciz":
            df = clean(df.rename(columns=CIZ_RENAME))
        print(f"  CRSP monthly {lo[:4]}-{int(hi[:4]) - 1}: {len(df):>9,} rows ({time.time() - t0:.0f}s)")
        parts.append(df)
    return pd.concat(parts, ignore_index=True).sort_values(["permno", "date"], ignore_index=True)


def save(df: pd.DataFrame, name: str, manifest: dict, date_col: str | None) -> None:
    path = OUT / f"{name}.parquet"
    df.to_parquet(path, index=False)
    info = {"rows": len(df), "columns": list(df.columns)}
    if date_col and date_col in df:
        info["first"] = str(df[date_col].min().date())
        info["last"] = str(df[date_col].max().date())
    manifest[name] = info
    print(f"Saved {path.relative_to(ROOT)}: {len(df):,} rows"
          + (f", {info['first']} to {info['last']}" if "first" in info else ""))


def sanity(msf: pd.DataFrame) -> None:
    ex = "exchcd" if "exchcd" in msf else "primaryexch"
    ok = msf[ex].isin([1, 2, 3]) if ex == "exchcd" else msf[ex].isin(["N", "A", "Q"])
    s = msf[ok].assign(ym=msf["date"].dt.to_period("M"))
    counts = s.groupby("ym")["permno"].nunique()
    print("\nSanity check: NYSE/Amex/Nasdaq common stocks per month")
    for ym in ["1943-12", "1963-01", "1973-01", "1990-01", "2000-01", "2016-12"]:
        p = pd.Period(ym, "M")
        print(f"  {ym}: {counts.get(p, 0):,}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print SQL and exit")
    args = ap.parse_args()
    if args.dry_run:
        for name, sql in [("CRSP monthly (legacy)", SQL_MSF_LEGACY), ("Delisting (legacy)", SQL_DELIST_LEGACY),
                          ("Compustat funda", SQL_FUNDA), ("CCM link", SQL_CCM)]:
            print(f"--- {name}\n{sql.strip()}\n")
        print("CRSP monthly chunks:", list(decades()))
        return

    OUT.mkdir(parents=True, exist_ok=True)
    eng = connect()
    manifest: dict = {"pulled_at": pd.Timestamp.now().isoformat(timespec="seconds")}

    fmt = "legacy" if table_exists(eng, "crsp", "msf") and table_exists(eng, "crsp", "msenames") else "ciz"
    manifest["crsp_format"] = fmt
    print(f"CRSP format: {fmt}")

    msf = pull_msf(eng, fmt)
    save(msf, "crsp_msf", manifest, "date")

    delist = read(eng, SQL_DELIST_LEGACY if fmt == "legacy" else SQL_DELIST_CIZ)
    save(delist, "crsp_delist", manifest, "dlstdt" if fmt == "legacy" else None)

    funda = read(eng, SQL_FUNDA)
    save(funda, "comp_funda", manifest, "datadate")

    ccm = read(eng, SQL_CCM)
    save(ccm, "ccm_link", manifest, None)

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    sanity(msf)
    if fmt == "ciz":
        print("\nNOTE: CIZ format used. Check whether mthret already includes delisting "
              "returns before applying the Shumway adjustment.")


if __name__ == "__main__":
    main()
