"""Match Massive (ticker, date) pairs to CRSP PERMNOs using crsp.stocknames date ranges.

Massive writes share classes as 'BRK.B'; CRSP stores ticker 'BRK' + shrcls 'B'.
CRSP data end 2024-12-31, so name ranges still open then are extended to the present.
"""
import numpy as np
import pandas as pd

from massive_client import ROOT

CRSP = ROOT / "data" / "crsp"


def load_names():
    sn = pd.read_parquet(CRSP / "stocknames.parquet",
                         columns=["permno", "namedt", "nameenddt", "ticker", "shrcls", "shrcd", "exchcd", "comnam"])
    sn = sn.dropna(subset=["ticker"])
    sn["namedt"] = pd.to_datetime(sn.namedt)
    sn["nameenddt"] = pd.to_datetime(sn.nameenddt)
    last = sn.nameenddt.max()
    sn.loc[sn.nameenddt >= last, "nameenddt"] = pd.Timestamp("2099-12-31")
    sn["shrcls"] = sn.shrcls.fillna("")
    sn["common"] = sn.shrcd.isin([10, 11]) & sn.exchcd.isin([1, 2, 3])
    return sn


def split_ticker(t):
    base, _, cls = str(t).upper().partition(".")
    return base, cls


def match(df, ticker_col="ticker", date_col="date", names=None, later_ticker=True):
    """Add permno, match_type, n_candidates to df (index preserved).

    match_type: 'exact' (ticker + class + date, one PERMNO),
                'common' (several candidates, exactly one common share on NYSE/AMEX/Nasdaq),
                'later_ticker' (no match on the date; unique PERMNO that took this ticker later),
                'ambiguous', 'none'.
    """
    sn = load_names() if names is None else names
    q = df[[ticker_col, date_col]].copy()
    q["_row"] = np.arange(len(q))
    q["_date"] = pd.to_datetime(q[date_col])
    q[["_base", "_cls"]] = q[ticker_col].apply(lambda t: pd.Series(split_ticker(t)))

    m = q.merge(sn, left_on="_base", right_on="ticker", how="inner", suffixes=("", "_crsp"))
    m = m[(m._date >= m.namedt) & (m._date <= m.nameenddt)]
    # Class must agree when Massive gives one; when it doesn't, prefer CRSP rows without a class
    m = m[(m._cls == "") | (m.shrcls == m._cls)]
    m["_cls_ok"] = (m._cls != "") | (m.shrcls == "")
    m = m.drop_duplicates(["_row", "permno"])

    out = []
    for row, g in m.groupby("_row", sort=False):
        if g.permno.nunique() == 1:
            out.append((row, g.permno.iat[0], "exact", 1))
            continue
        for sub in (g[g._cls_ok & g.common], g[g.common]):
            if sub.permno.nunique() == 1:
                out.append((row, sub.permno.iat[0], "common", g.permno.nunique()))
                break
        else:
            out.append((row, np.nan, "ambiguous", g.permno.nunique()))
    # Fallback for unmatched rows: Massive often files history under the CURRENT ticker.
    # Accept the unique PERMNO that adopted this ticker after the date and already existed on it.
    if later_ticker:
        done = {r for r, *_ in out}
        u = q[~q._row.isin(done)]
        lm = u.merge(sn, left_on="_base", right_on="ticker", how="inner")
        lm = lm[(lm.namedt > lm._date) & ((lm._cls == "") | (lm.shrcls == lm._cls))]
        alive = sn.groupby("permno").agg(first=("namedt", "min"), last=("nameenddt", "max"))
        lm = lm.join(alive, on="permno")
        lm = lm[(lm["first"] <= lm._date) & (lm["last"] >= lm._date)]
        for row, g in lm.groupby("_row", sort=False):
            if g.permno.nunique() == 1:
                out.append((row, g.permno.iat[0], "later_ticker", 1))

    res = pd.DataFrame(out, columns=["_row", "permno", "match_type", "n_candidates"]).set_index("_row")
    res = res.reindex(np.arange(len(q)))
    res["match_type"] = res.match_type.fillna("none")
    res["n_candidates"] = res.n_candidates.fillna(0).astype(int)
    res.index = df.index
    return df.join(res)
