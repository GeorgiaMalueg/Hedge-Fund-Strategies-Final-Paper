"""Match Massive dividends to CRSP PERMNOs and cross-check against crsp.msedist.

Outputs data/massive/dividends_matched.parquet and prints a validation report.
"""
import pandas as pd

from massive_client import ROOT
from ticker_match import load_names, match

MAS = ROOT / "data" / "massive"
CRSP = ROOT / "data" / "crsp"
CRSP_END = pd.Timestamp("2024-12-31")

names = load_names()
dv = pd.read_parquet(MAS / "dividends.parquet")
dv = dv[dv.currency.fillna("USD") == "USD"].reset_index(drop=True)
dv = match(dv, "ticker", "ex_dividend_date", names)
dv.to_parquet(MAS / "dividends_matched.parquet", index=False)

ins = dv[dv.ex_dividend_date <= CRSP_END]
print(f"Massive USD dividends: {len(dv):,}; with ex-date <= {CRSP_END.date()}: {len(ins):,}")
print("\n1) Ticker match (ex-date <= 2024):")
print(ins.match_type.value_counts(normalize=True).mul(100).round(1).to_string())

# CRSP cash dividends (distcd 1xxx)
md = pd.read_parquet(CRSP / "msedist.parquet")
for c in ["exdt", "paydt", "dclrdt", "rcrddt"]:
    md[c] = pd.to_datetime(md[c])
cash = md[(md.distcd // 1000 == 1) & (md.exdt >= "2003-01-01") & (md.exdt <= CRSP_END)].copy()

# Keep CRSP dividends of common shares (as of ex-date) for the reverse check
cn = names[names.common][["permno", "namedt", "nameenddt"]]
cc = cash.merge(cn, on="permno")
cc = cc[(cc.exdt >= cc.namedt) & (cc.exdt <= cc.nameenddt)].drop_duplicates(["permno", "exdt", "distcd", "divamt"])

m = ins.dropna(subset=["permno"]).copy()
m["permno"] = m.permno.astype(int)
j = m.merge(cash[["permno", "exdt", "divamt", "paydt", "dclrdt", "distcd"]],
            left_on=["permno", "ex_dividend_date"], right_on=["permno", "exdt"], how="left")
j["amt_ok"] = (j.cash_amount - j.divamt).abs() <= 0.01 * j.divamt.abs() + 1e-4
j = j.sort_values("amt_ok", ascending=False).drop_duplicates("id")

print("\n2) Matched Massive dividends found in CRSP (same PERMNO and ex-date):")
print(f"   found: {j.exdt.notna().mean():.1%}   amount within 1%: {j.amt_ok.mean():.1%}")
print(j.groupby("match_type")[["amt_ok"]].agg(["mean", "size"]).round(3).to_string())
f = j[j.exdt.notna()]
print(f"   pay date agrees: {(f.pay_date == f.paydt).mean():.1%} (of those with both: "
      f"{(f.pay_date == f.paydt)[f.pay_date.notna() & f.paydt.notna()].mean():.1%})")
both = f.declaration_date.notna() & f.dclrdt.notna()
print(f"   declaration date agrees (where both exist): {(f.declaration_date == f.dclrdt)[both].mean():.1%}")

print("\n3) Reverse: CRSP common-stock cash dividends 2003-2024 that Massive has:")
key = set(zip(m.permno, m.ex_dividend_date))
cc["in_massive"] = [(p, d) in key for p, d in zip(cc.permno, cc.exdt)]
print(f"   overall: {cc.in_massive.mean():.1%} of {len(cc):,}")
print(cc.groupby(cc.exdt.dt.year).in_massive.mean().mul(100).round(1).to_string())

print("\n4) Declaration-date coverage by year:")
cov = pd.DataFrame({
    "massive": ins.groupby(ins.ex_dividend_date.dt.year).declaration_date.apply(lambda s: s.notna().mean()),
    "crsp": cash.groupby(cash.exdt.dt.year).dclrdt.apply(lambda s: s.notna().mean()),
}).mul(100).round(1)
print(cov.to_string())

print("\n5) Massive frequency field (matched, ex-date <= 2024):")
print(m.frequency.value_counts(normalize=True).mul(100).round(1).head(8).to_string())
