"""Download CRSP daily high/low (ASKHI, BIDLO) and price for 1963-2024 into data/crsp/dsf_hl/.

Used for Corwin-Schultz (2012) high-low spread estimates (Extension 2). Same universe as wrds_pull.py.
"""
import os
import time
import warnings

import pandas as pd
import psycopg2

from massive_client import ROOT

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
OUT = ROOT / "data" / "crsp" / "dsf_hl"
OUT.mkdir(parents=True, exist_ok=True)
conn = psycopg2.connect(host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
                        user=os.environ["WRDS_USER"], sslmode="require", connect_timeout=300)
print("connected", flush=True)
for y in range(1963, 2025):
    f = OUT / f"dsf_hl_{y}.parquet"
    if f.exists():
        continue
    t = time.time()
    df = pd.read_sql(f"""select s.permno, s.date, s.prc, s.askhi, s.bidlo
      from crsp.dsf s join crsp.msenames n on s.permno = n.permno
        and s.date between n.namedt and coalesce(n.nameendt, '9999-12-31')
      where n.shrcd in (10, 11) and n.exchcd in (1, 2, 3)
        and s.date between '{y}-01-01' and '{y}-12-31'""", conn)
    for c in ["prc", "askhi", "bidlo"]:
        df[c] = df[c].astype("float32")
    df.to_parquet(f, index=False)
    print(f"{y}: {len(df):,} rows, {time.time() - t:.0f}s", flush=True)
conn.close()
print("done")
