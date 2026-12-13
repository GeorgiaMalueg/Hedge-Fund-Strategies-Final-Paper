"""Pull Compustat annual book equity and build log(BE/ME) by PERMNO-month (Fama-French timing).

BE = SEQ (else CEQ + PSTK, else AT - LT) + TXDITC - preferred (PSTKRV, else PSTKL, else PSTK).
BE for fiscal years ending in calendar year y-1 is used from July of y to June of y+1,
divided by CRSP ME in December of y-1 (summed over a company's PERMNOs is skipped: per PERMNO).
The Davis, Fama & French (2000) pre-Compustat book data are not included.
Output: data/compustat/bm.parquet (permno, month, log_bm)
"""
import os
import warnings

import numpy as np
import pandas as pd
import psycopg2

from massive_client import ROOT

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
OUT = ROOT / "data" / "compustat"
OUT.mkdir(parents=True, exist_ok=True)

if (OUT / "funda.parquet").exists() and (OUT / "ccm_link.parquet").exists():
    fa, lk = pd.read_parquet(OUT / "funda.parquet"), pd.read_parquet(OUT / "ccm_link.parquet")
else:
  conn = psycopg2.connect(host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
                          user=os.environ["WRDS_USER"], sslmode="require", connect_timeout=300)
  fa = pd.read_sql("""select gvkey, datadate, fyear, seq, ceq, pstk, pstkrv, pstkl, at, lt, txditc
  from comp.funda where indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C'""", conn)
  lk = pd.read_sql("""select gvkey, lpermno as permno, linkdt, linkenddt from crsp.ccmxpf_lnkhist
  where linktype in ('LU','LC') and linkprim in ('P','C')""", conn)
  conn.close()
  fa.to_parquet(OUT / "funda.parquet", index=False)
  lk.to_parquet(OUT / "ccm_link.parquet", index=False)
print(f"funda {len(fa):,} rows; links {len(lk):,}")

fa["datadate"] = pd.to_datetime(fa.datadate)
pref = fa.pstkrv.fillna(fa.pstkl).fillna(fa.pstk).fillna(0)
se = fa.seq.fillna(fa.ceq + fa.pstk.fillna(0)).fillna(fa["at"] - fa["lt"])
fa["be"] = se + fa.txditc.fillna(0) - pref
fa = fa[fa.be > 0].sort_values("datadate").drop_duplicates(["gvkey", "datadate"])
fa["y"] = fa.datadate.dt.year + 1  # used from July of y
fa = fa.drop_duplicates(["gvkey", "y"], keep="last")

lk["linkdt"] = pd.to_datetime(lk.linkdt)
lk["linkenddt"] = pd.to_datetime(lk.linkenddt).fillna(pd.Timestamp("2099-12-31"))
m = fa.merge(lk, on="gvkey")
m = m[(m.datadate >= m.linkdt) & (m.datadate <= m.linkenddt)]
m = m.drop_duplicates(["permno", "y"], keep="last")[["permno", "y", "be"]]

sm = pd.read_parquet(ROOT / "data" / "factors" / "stock_month.parquet", columns=["permno", "month", "me"])
dec = sm[sm.month.dt.month == 12].assign(y=lambda d: d.month.dt.year + 1)[["permno", "y", "me"]]
m = m.merge(dec, on=["permno", "y"])
m["log_bm"] = np.log(m.be / m.me)  # be in $ millions (Compustat), me in $ millions

# expand to months July y .. June y+1
rows = []
for k in range(12):
    mm = m.copy()
    mm["month"] = pd.PeriodIndex.from_fields(year=mm.y, month=np.full(len(mm), 7), freq="M") + k
    rows.append(mm[["permno", "month", "log_bm"]])
bm = pd.concat(rows).replace([np.inf, -np.inf], np.nan).dropna()
bm.to_parquet(OUT / "bm.parquet", index=False)
print(f"bm: {len(bm):,} permno-months, {bm.month.min()} to {bm.month.max()}")
