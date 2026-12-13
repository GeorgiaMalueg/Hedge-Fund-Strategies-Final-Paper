"""Pull Compustat quarterly sales (SALEQ) with fiscal-quarter dates and announcement dates, linked to CRSP PERMNOs.

Output: data/compustat/saleq.parquet (permno, gvkey, datadate, fyearq, fqtr, rdq, saleq)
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
q = pd.read_sql("""select gvkey, datadate, fyearq, fqtr, rdq, saleq from comp.fundq
  where indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C'
    and saleq is not null and fqtr is not null""", conn)
conn.close()
q["datadate"], q["rdq"] = pd.to_datetime(q.datadate), pd.to_datetime(q.rdq)
lk = pd.read_parquet(OUT / "ccm_link.parquet")
lk["linkdt"] = pd.to_datetime(lk.linkdt)
lk["linkenddt"] = pd.to_datetime(lk.linkenddt).fillna(pd.Timestamp("2099-12-31"))
m = q.merge(lk, on="gvkey")
m = m[(m.datadate >= m.linkdt) & (m.datadate <= m.linkenddt)]
m = m.drop_duplicates(["permno", "datadate"])[["permno", "gvkey", "datadate", "fyearq", "fqtr", "rdq", "saleq"]]
m.to_parquet(OUT / "saleq.parquet", index=False)
print(f"{len(m):,} firm-quarters for {m.permno.nunique():,} PERMNOs, {m.datadate.min().date()} to {m.datadate.max().date()}")
print(f"rdq available: {m.rdq.notna().mean():.2f}")
