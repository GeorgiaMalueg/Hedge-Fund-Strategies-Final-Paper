"""Download the CRSP tables needed for the project into data/crsp/ (parquet).

Uses one WRDS connection (credentials in ~/.pgpass); a Duo push may need approval.
Universe: common shares (SHRCD 10, 11) on NYSE/AMEX/Nasdaq (EXCHCD 1, 2, 3),
applied via crsp.msenames date ranges, as in the paper.
"""
import os
import time
import warnings

import pandas as pd
import psycopg2

from massive_client import ROOT

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
OUT = ROOT / "data" / "crsp"
OUT.mkdir(parents=True, exist_ok=True)

conn = psycopg2.connect(host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
                        user=os.environ["WRDS_USER"], sslmode="require", connect_timeout=300)
print("connected", flush=True)

UNIVERSE = """join crsp.msenames n on s.permno = n.permno
  and s.date between n.namedt and coalesce(n.nameendt, '9999-12-31')
  where n.shrcd in (10, 11) and n.exchcd in (1, 2, 3)"""


def pull(name, sql):
    t = time.time()
    df = pd.read_sql(sql, conn)
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    print(f"{name}: {len(df):,} rows, {time.time() - t:.0f}s", flush=True)
    return df


# Small reference tables (full, unfiltered)
pull("stocknames", "select * from crsp.stocknames")
pull("msenames", "select * from crsp.msenames")
pull("msedelist", "select permno, dlstdt, dlstcd, dlret, dlretx, dlprc, nwperm from crsp.msedelist")
pull("msedist", "select * from crsp.msedist")

# Monthly stock file, full history (signals need up to 20 years before 1963)
pull("msf", f"""select s.permno, s.date, s.ret, s.retx, s.prc, s.shrout, s.vol, s.cfacpr, s.cfacshr,
  n.shrcd, n.exchcd, n.siccd, n.ticker
  from crsp.msf s {UNIVERSE}""")

# Daily stock file 2003+, one year at a time
DAILY = OUT / "dsf"
DAILY.mkdir(exist_ok=True)
for y in range(2003, 2025):
    t = time.time()
    df = pd.read_sql(f"""select s.permno, s.date, s.ret, s.retx, s.prc, s.vol, s.shrout,
      s.bid, s.ask, s.cfacpr, n.exchcd
      from crsp.dsf s {UNIVERSE} and s.date between '{y}-01-01' and '{y}-12-31'""", conn)
    for c in ["ret", "retx", "prc", "bid", "ask", "cfacpr"]:
        df[c] = df[c].astype("float32")
    df.to_parquet(DAILY / f"dsf_{y}.parquet", index=False)
    print(f"dsf {y}: {len(df):,} rows, {time.time() - t:.0f}s", flush=True)

# How far do the v2 (CIZ) files go?
cur = conn.cursor()
cur.execute("select max(mthcaldt) from crsp.msf_v2")
print("msf_v2 max date:", cur.fetchone()[0])
cur.execute("select max(dlycaldt) from crsp.dsf_v2")
print("dsf_v2 max date:", cur.fetchone()[0])
conn.close()
print("done")
