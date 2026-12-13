"""Data for Extension 6 (limits to arbitrage):
1. Institutional ownership: Thomson Reuters 13F (tfn.s34), 1980+. For each manager, report date and
   CUSIP, keep the first filing vintage (earliest fdate); sum shares across managers on the server.
   Output data/tfn/io_cusip_rdate.parquet (cusip [8-digit], rdate, inst_shares).
2. CRSP daily returns 1980-2002 (for idiosyncratic volatility; 2003+ already in data/crsp/dsf/).
   Output data/crsp/dsf_ret/dsf_ret_{y}.parquet.
"""
import os
import time
import warnings

import pandas as pd
import psycopg2

from massive_client import ROOT

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
conn = psycopg2.connect(host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
                        user=os.environ["WRDS_USER"], sslmode="require", connect_timeout=300)
print("connected", flush=True)

out = ROOT / "data" / "crsp" / "dsf_ret"
out.mkdir(parents=True, exist_ok=True)
for y in range(1980, 2003):
    f = out / f"dsf_ret_{y}.parquet"
    if f.exists():
        continue
    t = time.time()
    df = pd.read_sql(f"""select s.permno, s.date, s.ret from crsp.dsf s join crsp.msenames n on s.permno = n.permno
        and s.date between n.namedt and coalesce(n.nameendt, '9999-12-31')
      where n.shrcd in (10, 11) and n.exchcd in (1, 2, 3) and s.date between '{y}-01-01' and '{y}-12-31'""", conn)
    df["ret"] = df.ret.astype("float32")
    df.to_parquet(f, index=False)
    print(f"dsf_ret {y}: {len(df):,} rows, {time.time() - t:.0f}s", flush=True)

tdir = ROOT / "data" / "tfn"
tdir.mkdir(exist_ok=True)
t = time.time()
io = pd.read_sql("""select cusip, rdate, sum(shares) as inst_shares, count(*) as n_mgr from (
    select distinct on (mgrno, rdate, cusip) mgrno, rdate, cusip, shares
    from tfn.s34 where rdate >= '1980-01-01' and shares > 0
    order by mgrno, rdate, cusip, fdate) x
  group by cusip, rdate""", conn)
io.to_parquet(tdir / "io_cusip_rdate.parquet", index=False)
print(f"13F: {len(io):,} cusip-quarters, {time.time() - t:.0f}s", flush=True)
conn.close()
print("done")
