"""Pull Compustat quarterly earnings announcement dates (RDQ) and link them to CRSP PERMNOs.

Output: data/compustat/rdq.parquet (permno, rdq, datadate, fyearq, fqtr)
"""
import os
import warnings

import pandas as pd
import psycopg2

from massive_client import ROOT

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
OUT = ROOT / "data" / "compustat"
conn = psycopg2.connect(host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
                        user=os.environ["WRDS_USER"], sslmode="require", connect_timeout=300)
q = pd.read_sql("""select gvkey, datadate, fyearq, fqtr, rdq from comp.fundq
  where indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C' and rdq is not null""", conn)
conn.close()
q["rdq"], q["datadate"] = pd.to_datetime(q.rdq), pd.to_datetime(q.datadate)
q = q[(q.rdq >= q.datadate) & (q.rdq <= q.datadate + pd.Timedelta(days=180))]  # drop implausible dates
lk = pd.read_parquet(OUT / "ccm_link.parquet")
lk["linkdt"] = pd.to_datetime(lk.linkdt)
lk["linkenddt"] = pd.to_datetime(lk.linkenddt).fillna(pd.Timestamp("2099-12-31"))
m = q.merge(lk, on="gvkey")
m = m[(m.rdq >= m.linkdt) & (m.rdq <= m.linkenddt)]
m = m.drop_duplicates(["permno", "rdq"])[["permno", "gvkey", "rdq", "datadate", "fyearq", "fqtr"]]
m.to_parquet(OUT / "rdq.parquet", index=False)
print(f"{len(m):,} announcements for {m.permno.nunique():,} PERMNOs, {m.rdq.min().date()} to {m.rdq.max().date()}")
print(m.groupby(m.rdq.dt.year).size().loc[[1971, 1972, 1975, 1980, 1990, 2000, 2010, 2024]].to_dict())
