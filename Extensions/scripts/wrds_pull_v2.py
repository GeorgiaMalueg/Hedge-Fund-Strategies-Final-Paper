"""Pull CRSP v2 (CIZ) monthly stock data for 2024-2025 into data/crsp/msf_v2_2024_2025.parquet.

Extends the legacy msf (ends 2024-12) by one year. Universe approximates SHRCD 10/11 and EXCHCD 1-3:
ordinary common equity, US-incorporated, primary exchange NYSE/AMEX/Nasdaq. v2 MTHRET already
includes delisting returns. 2024 is pulled to check v2 against legacy msf on the overlap.
"""
import os
import warnings

import pandas as pd
import psycopg2

from massive_client import ROOT

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
conn = psycopg2.connect(host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
                        user=os.environ["WRDS_USER"], sslmode="require", connect_timeout=300)
df = pd.read_sql("""select permno, mthcaldt as date, mthret as ret, mthretx as retx, mthprc as prc, shrout,
    primaryexch, siccd, ticker
  from crsp.msf_v2
  where mthcaldt between '2024-01-01' and '2025-12-31'
    and sharetype = 'NS' and securitytype = 'EQTY' and securitysubtype = 'COM' and usincflg = 'Y'
    and issuertype in ('ACOR', 'CORP') and primaryexch in ('N', 'A', 'Q')""", conn)
conn.close()
df["exchcd"] = df.primaryexch.map({"N": 1, "A": 2, "Q": 3})
df.to_parquet(ROOT / "data" / "crsp" / "msf_v2_2024_2025.parquet", index=False)
print(f"{len(df):,} rows, {df.date.min()} to {df.date.max()}")
