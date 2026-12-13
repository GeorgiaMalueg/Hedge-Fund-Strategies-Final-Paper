"""Generate and execute notebooks/extensions.ipynb.

Heavy computation lives in scripts/ (results saved under data/); the notebook loads results,
shows tables and figures, and carries a markdown discussion under each test.
Discussion text is kept in scripts/notebook_discussion.py so it can be edited separately.
"""
import sys

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from massive_client import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from notebook_discussion import DISC, WRITEUP  # noqa: E402

NB = ROOT / "notebooks" / "extensions.ipynb"
NB.parent.mkdir(exist_ok=True)
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


def disc(key):
    md("**Discussion.** " + DISC.get(key, "*(to be written after results)*"))


# =====================================================================
md("""
# Return seasonalities: extension tests

FIN 572 / ECO 472 final project. Paper: Keloharju, Linnainmaa & Nyberg (2021),
"Are Return Seasonalities Due to Risk or Mispricing?", *JFE* 139.

This notebook shows results only. The computation is in `scripts/` and writes to `data/`:

| Section | Script(s) |
|---|---|
| 0. Data setup and replication checks | `probe_endpoints.py`, `validate_dividends.py`, `quote_sample.py`, `build_factors.py`, `compustat_bm.py` |
| 1. Dividend price pressure | `ext1_monthly.py`, `ext1_daily.py`, `ext1_reversal.py` |
| 2. Trading costs | `wrds_pull_hl.py`, `wrds_pull_ba.py`, `ext2_effective.py`, `ext2_costs.py` |
| 3. Publication effect | `wrds_pull_v2.py`, `ext3_publication.py` |
| 4. Earnings-announcement months | `compustat_rdq.py`, `ext4_earnings.py` |
| 5. Perfect reversal | `ext5_sim.py`, `ext5_run.py` |
| 6. Limits to arbitrage with measured spreads | `wrds_pull_ext6.py`, `ext6_limits.py` |
| 7. Mood and sentiment | `ext7_mood.py` |
| 8. Follow-ups | `fu_quiet.py`, `fu_largecap.py`, `fu_ident.py` |
| 9. Follow-ups, round 2 | `fu_more.py` |
| 10. Could it be risk? | `fu_risk.py`, `fu_seasonal_beta.py` |
| 11. Sentiment and the short leg | `fu_sentiment.py` |
| 12. Seasonal business patterns | `compustat_sales.py`, `fu_sales_season.py` |

Fama-MacBeth slopes are multiplied by 100, as in the paper; t-statistics in parentheses.
The write-up below summarizes the findings; each section after it has the tables, charts and a detailed discussion.
""")
md(WRITEUP)

code("""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
D = ROOT / "data"
R1 = D / "results" / "ext1"
pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 2)

# Chart style: thin marks, recessive axes, fixed categorical order
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "grey": "#8a8984"}
plt.rcParams.update({
    "figure.dpi": 110, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ae",
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "legend.frameon": False,
})


def ct(t, rows=("same", "other"), digits=2):
    \"\"\"Format a stacked FM table (variable x {coef,t}) as 'coef (t)' strings.\"\"\"
    out = {}
    for v in rows:
        if (v, "coef") in t.index:
            out[v] = [f"{c:.{digits}f} ({s:.2f})" if pd.notna(c) else "" for c, s in
                      zip(t.loc[(v, "coef")], t.loc[(v, "t")])]
    out["avg N"] = [f"{x:,.0f}" for x in t.loc[("avg N", "coef")]]
    return pd.DataFrame(out, index=t.columns).T
""")

# =====================================================================
md("""
## 0. Data setup and replication checks

### 0.1 Massive API: what the data actually contain

Three claims were checked against live (historical) API responses:
1. "Adjusted" prices adjust only for splits.
2. Dividend dates and frequency are available from 2003.
3. Tick-level quotes are available from September 2003.
""")

code("""
P = D / "massive_probe"
a = json.load(open(P / "aggs_adjusted.json"))["results"]
u = json.load(open(P / "aggs_unadjusted.json"))["results"]
px = pd.DataFrame({"date": pd.to_datetime([b["t"] for b in a], unit="ms").date,
                   "adjusted close": [b["c"] for b in a], "unadjusted close": [b["c"] for b in u]})
px["unadjusted / adjusted"] = px["unadjusted close"] / px["adjusted close"]
print("AAPL: ex-dividend 2020-08-07 ($0.82), 4-for-1 split 2020-08-31")
px[px.date.astype(str).isin(["2020-08-06", "2020-08-07", "2020-08-10", "2020-08-28", "2020-08-31", "2020-09-01"])]
""")

code("""
rows = []
for name in ["aggs_2003", "ticker_overview_2003", "tickers_delisted", "dividends_v1_KO", "dividends_v3_KO",
             "splits_v1_AAPL", "quotes_2003-09-09", "quotes_2003-09-10", "trades_2003-09-10",
             "income_statements", "earnings_benzinga"]:
    js = json.load(open(P / f"{name}.json"))
    res = js.get("results") if isinstance(js, dict) else None
    n = len(res) if isinstance(res, list) else (1 if res else 0)
    rows.append({"request": name, "records returned": n,
                 "note": (js.get("message") or js.get("error") or "") if isinstance(js, dict) else ""})
q = json.load(open(P / "quotes_2003-09-10.json"))["results"][0]
print("First AAPL quote:", pd.to_datetime(q["sip_timestamp"]).tz_localize("UTC").tz_convert("America/New_York"),
      "bid", q["bid_price"], "ask", q["ask_price"])
pd.DataFrame(rows)
""")
disc("0.1")

# ---------------------------------------------------------------------
md("""
### 0.2 Dividends: Massive vs CRSP

Massive dividends were matched to CRSP PERMNOs by ticker and date (`scripts/ticker_match.py`) and
compared with CRSP's distributions file (`msedist`) on PERMNO and ex-date.
""")

code("""
dv = pd.read_parquet(D / "massive" / "dividends_matched.parquet")
dv = dv[dv.ex_dividend_date <= "2024-12-31"]
md_ = pd.read_parquet(D / "crsp" / "msedist.parquet", columns=["permno", "distcd", "divamt", "exdt", "dclrdt"])
md_["exdt"], md_["dclrdt"] = pd.to_datetime(md_.exdt), pd.to_datetime(md_.dclrdt)
cash = md_[(md_.distcd // 1000 == 1) & md_.exdt.between("2003-01-01", "2024-12-31")]
names = pd.read_parquet(D / "crsp" / "stocknames.parquet", columns=["permno", "namedt", "nameenddt", "shrcd", "exchcd"])
names[["namedt", "nameenddt"]] = names[["namedt", "nameenddt"]].apply(pd.to_datetime)
names.loc[names.nameenddt >= names.nameenddt.max(), "nameenddt"] = pd.Timestamp("2099-12-31")
cn = names[names.shrcd.isin([10, 11]) & names.exchcd.isin([1, 2, 3])]
cc = cash.merge(cn, on="permno")
cc = cc[(cc.exdt >= cc.namedt) & (cc.exdt <= cc.nameenddt)].drop_duplicates(["permno", "exdt", "divamt"])

m = dv.dropna(subset=["permno"]).astype({"permno": int})
key = set(zip(m.permno, m.ex_dividend_date))
cc["in_massive"] = [(p, e) in key for p, e in zip(cc.permno, cc.exdt)]
j = m.merge(cash[["permno", "exdt", "divamt"]], left_on=["permno", "ex_dividend_date"], right_on=["permno", "exdt"])
j["amt_ok"] = (j.cash_amount - j.divamt).abs() <= 0.01 * j.divamt.abs() + 1e-4
j = j.sort_values("amt_ok", ascending=False).drop_duplicates("id")

summary = pd.Series({
    "Massive USD dividends, ex-date <= 2024": f"{len(dv):,}",
    "matched to a PERMNO": f"{dv.permno.notna().mean():.1%}",
    "  of which via a later ticker (Massive files history under the current ticker)": f"{(dv.match_type == 'later_ticker').sum():,}",
    "matched dividends found in CRSP (same PERMNO, ex-date)": f"{len(j) / len(m):.1%}",
    "  amount agrees within 1%": f"{j.amt_ok.mean():.1%}",
    "CRSP common-stock cash dividends 2003-2024 found in Massive": f"{cc.in_massive.mean():.1%}",
}, name="value")
summary.to_frame()
""")

code("""
cov = pd.DataFrame({
    "Massive has the CRSP dividend": cc.groupby(cc.exdt.dt.year).in_massive.mean(),
    "Declaration date present: Massive": dv.groupby(dv.ex_dividend_date.dt.year).declaration_date.apply(lambda s: s.notna().mean()),
    "Declaration date present: CRSP": cash.groupby(cash.exdt.dt.year).dclrdt.apply(lambda s: s.notna().mean()),
}).loc[2004:2024] * 100

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(cov.index, cov.iloc[:, 0], color=C["blue"])
ax[0].set(title="Share of CRSP dividends that Massive has (%)", ylim=(80, 100))
for a in ax:
    a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
for col, c in zip(cov.columns[1:], [C["blue"], C["orange"]]):
    ax[1].plot(cov.index, cov[col], color=c, label=col.split(": ")[1])
    ax[1].annotate(col.split(": ")[1], (cov.index[-1], cov[col].iloc[-1]), xytext=(4, 0),
                   textcoords="offset points", va="center", color="#52514e")
ax[1].set(title="Dividends with a declaration date (%)", ylim=(0, 105))
ax[1].legend(loc="lower right")
plt.tight_layout(); plt.show()
cov.round(1).T
""")
disc("0.2")

# ---------------------------------------------------------------------
md("""
### 0.3 Bid-ask spreads: Massive quotes vs CRSP closing bid/ask

Pilot: on six December month-ends, 10 random stocks per NYSE size quintile (300 stock-dates).
Massive spread = last NBBO quote before 16:00 ET. CRSP spread = closing bid and ask in the daily file.
Relative spread = (ask - bid) / midpoint.
""")

code("""
qs = pd.read_parquet(D / "massive" / "quote_sample.parquet")
msf_ex = pd.read_parquet(D / "crsp" / "msf.parquet", columns=["permno", "date", "exchcd"])
msf_ex["ym"] = pd.to_datetime(msf_ex.date).dt.to_period("M")
qs["ym"] = qs.date.dt.to_period("M")
qs = qs.merge(msf_ex[["permno", "ym", "exchcd"]], on=["permno", "ym"], how="left")
qs["exchange"] = qs.exchcd.map({1: "NYSE", 2: "AMEX", 3: "Nasdaq"})
b = qs.dropna(subset=["m_spread_last", "c_spread"]).copy()
b["ratio"] = b.m_spread_last / b.c_spread
print(f"Quotes found for {(qs.n_quotes > 0).mean():.0%} of {len(qs)} stock-dates; "
      f"correlation of the two spreads {b.m_spread_last.corr(b.c_spread):.2f}")

tab = b.groupby([b.date.dt.year, "q"])[["m_spread_last", "c_spread"]].median().mul(100).unstack("q").round(2)
tab.columns = [f"{'Massive' if s == 'm_spread_last' else 'CRSP'} Q{q}" for s, q in tab.columns]
display(tab)
b.groupby([b.date.dt.year, "exchange"]).ratio.median().unstack().round(2).rename_axis(
    "median Massive / CRSP spread", axis=1)
""")

code("""
fig, ax = plt.subplots(figsize=(5, 4.2))
for ex, c in [("NYSE", C["blue"]), ("Nasdaq", C["orange"]), ("AMEX", C["aqua"])]:
    s = b[b.exchange == ex]
    ax.scatter(s.c_spread * 100, s.m_spread_last * 100, s=14, color=c, alpha=0.75, label=ex,
               edgecolor="#fcfcfb", linewidth=0.6)
lim = [0.005, 20]
ax.plot(lim, lim, color=C["grey"], lw=1, ls="--")
ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="CRSP closing spread (%)",
       ylabel="Massive closing NBBO spread (%)", title="Closing quoted spreads, 300 stock-dates")
ax.legend(); plt.tight_layout(); plt.show()
""")
disc("0.3")

# ---------------------------------------------------------------------
md("""
### 0.4 Replicating the factors (Table 7)

2x3 sorts on size (NYSE median) and the signal (NYSE 30th/70th percentiles), value-weighted,
monthly rebalancing. Stocks need at least five years of same-month history.
""")

code("""
fac = pd.read_parquet(D / "factors" / "factors_min5.parquet")
s = fac.loc["1963-01":"2016-12", ["ANN", "NANN", "AMN"]] * 100
ours = pd.DataFrame({"mean (%)": s.mean(), "sd (%)": s.std(), "t": s.mean() / s.std() * np.sqrt(len(s))})
paper = pd.DataFrame({"mean (%)": [0.61, 0.45, 0.67], "t": [8.37, 4.89, 9.93]}, index=["ANN", "NANN", "AMN"])
pd.concat({"Ours, 1963-2016": ours, "Paper, Table 7": paper}, axis=1).round(2)
""")

code("""
f = fac.loc["1963":, ["ANN", "NANN", "AMN"]]
cum = np.log1p(f).cumsum()
fig, ax = plt.subplots(figsize=(9, 3.6))
for k, c in zip(cum.columns, [C["blue"], C["orange"], C["aqua"]]):
    ax.plot(cum.index, cum[k], color=c, label=k)
    ax.annotate(k, (cum.index[-1], cum[k].iloc[-1]), xytext=(4, 0), textcoords="offset points",
                va="center", color="#52514e")
ax.axvline(pd.Timestamp("2016-12-31"), color=C["grey"], lw=1, ls="--")
ax.text(pd.Timestamp("2017-03-31"), ax.get_ylim()[0] + 0.2, "end of paper's sample", color="#52514e", fontsize=9)
ax.set(title="Cumulative log return of the seasonality factors, 1963-2025", ylabel="log(1 + r), summed")
ax.legend(loc="upper left"); plt.tight_layout(); plt.show()

for lab, a, b in [("2017-2024", "2017", "2024"), ("2025", "2025", "2025"), ("2017-2025", "2017", "2025")]:
    post = f.loc[a:b] * 100
    print(f"{lab} mean (% per month) and t:",
          {k: f"{post[k].mean():.2f} (t {post[k].mean() / post[k].std() * np.sqrt(len(post)):.2f})" for k in post})
""")

md("""
### 0.5 Replicating Table 1 (Fama-MacBeth)

Monthly cross-sectional regressions of returns on log(ME), log(BE/ME), r1 (last month's return),
r12,2 (momentum) and the two seasonality signals. Stocks need at least five years of same-month history.
""")

code("""
t1 = pd.read_parquet(R1 / "t1_baseline_1963_2016.parquet")
vars_ = ["logme", "log_bm", "r1", "r12_2", "same", "other"]
ours = ct(t1, vars_)
paper = pd.DataFrame({"Paper (2)": ["-0.07 (-2.01)", "0.20 (4.33)", "-5.58 (-15.82)", "0.44 (2.92)",
                                    "4.67 (8.17)", "-18.51 (-6.57)", ""],
                      "Paper (5)": ["-0.07 (-2.41)", "0.12 (2.45)", "-3.52 (-8.56)", "0.41 (2.16)",
                                    "6.14 (8.10)", "-12.84 (-4.50)", ""]}, index=vars_ + ["avg N"])
ours.columns = ["Ours: all stocks", "Ours: all-but-microcaps"]
pd.concat([ours.iloc[:, [0]], paper.iloc[:, [0]], ours.iloc[:, [1]], paper.iloc[:, [1]]], axis=1)
""")
disc("0.4")

# =====================================================================
md("""
## 1. Dividend price pressure

**Hypothesis.** Dividends arrive on a predictable calendar. If investors buy dividend payers before
the ex-date (to capture the dividend) and reinvest the cash after the pay date, these flows could push
prices up in the same calendar months every year and then reverse. That would produce both
seasonality (high same-month returns) and seasonal reversal (low other-month returns).

**The key question:** why should predictable dividend flows create price pressure beyond the
mechanical ex-dividend drop? We address it in two ways:
- All returns are CRSP *total* returns, which add the dividend back, so the mechanical ex-day price
  drop is already offset. Any remaining effect is beyond the mechanical adjustment.
- We test the *timing* the flow story predicts (before the ex-date, after the pay date, then reversal),
  and check whether the seasonality signals survive once dividends are taken out of them.

**Data.** Regular cash dividends from CRSP's distributions file (codes 12xx with a regular frequency;
specials excluded). Definitions for month t:
- *payer*: went ex-dividend at least once in months t-12 to t-1;
- *expected dividend month*: went ex-dividend in t-3, t-6, t-9 or t-12 (Hartzmark & Solomon, 2013);
- *dividend yield (DY)*: dividends over the past 12 months as a share of price (sum of RET - RETX).

**If the hypothesis is right, we expect:** seasonality and reversal concentrated among payers, in expected
dividend months, and in high-yield stocks; weaker signals once dividends are removed; returns clustered
before ex-dates and after pay dates; and reversal afterwards.
""")

md("""
### 1.1 Payers vs non-payers, and dividend months vs other months
""")
code("""
for per in ["1963_2016", "1963_2024", "2004_2024"]:
    t = pd.read_parquet(R1 / f"t2_payers_{per}.parquet")
    t = t[[c for c in t.columns if "(all)" in c]]
    t.columns = [c.replace(" (all)", "") for c in t.columns]
    print(f"\\n{per.replace('_', '-')}  (all stocks; slopes on the seasonality signals, x100)")
    display(ct(t))
""")
disc("1.1")

md("""
### 1.2 Are the signals just dividends? Rebuilding them without dividends

Three versions of the same- and other-month signals:
- **Total-return signals**: as in the paper.
- **Price-return signals**: built from RETX, so the dividend itself is removed from past returns.
- **Dividend months dropped**: past months in which the stock went ex-dividend are left out of the averages.

The last column also uses price returns as the dependent variable.
""")
code("""
for per in ["1963_2016", "2004_2024"]:
    t = pd.read_parquet(R1 / f"t3_signals_{per}.parquet")
    out = {}
    for c in t.columns:
        for s, o in [("same", "other"), ("same_x", "oth_x"), ("same_nd", "oth_nd")]:
            if pd.notna(t.loc[(s, "coef"), c]):
                out[c] = {"same-month": f"{t.loc[(s, 'coef'), c]:.2f} ({t.loc[(s, 't'), c]:.2f})",
                          "other-month": f"{t.loc[(o, 'coef'), c]:.2f} ({t.loc[(o, 't'), c]:.2f})",
                          "avg N": f"{t.loc[('avg N', 'coef'), c]:,.0f}"}
    print(f"\\n{per.replace('_', '-')}")
    display(pd.DataFrame(out))
""")
disc("1.2")

md("""
### 1.3 Interactions with dividend yield and expected dividend months

Full sample of stocks, adding DY (in %) or the expected-dividend-month dummy, interacted with each signal.
If dividend flows drive the effects, the same-month interaction should be positive and the other-month
interaction negative (stronger reversal).
""")
code("""
rows = ["same", "other", "dy", "same_x_dy", "other_x_dy", "exp_div", "same_x_exp", "other_x_exp"]
for per in ["1963_2016", "2004_2024"]:
    t = pd.read_parquet(R1 / f"t4_interactions_{per}.parquet")
    print(f"\\n{per.replace('_', '-')}")
    display(ct(t, rows).replace("", "-"))
""")
disc("1.3")

md("""
### 1.4 Monthly event time: returns around quarterly dividend months

Average cross-sectionally demeaned monthly return in event months -6 to +6 around each regular quarterly
ex-dividend month (month 0), 1963-2024. Months ±3 and ±6 are usually the stock's other dividend months.
t-statistics: average within each calendar month, then time-series t.
""")
code("""
ev = pd.read_parquet(R1 / "event_monthly.parquet")
ev = ev[ev.year.between(1963, 2024)]
g = ev.groupby(["k", "month"]).ar.mean().groupby("k")
em = pd.DataFrame({"mean (%)": g.mean() * 100, "t": g.mean() / g.std() * np.sqrt(g.count())})

fig, ax = plt.subplots(figsize=(9, 3.4))
div_k = em.index.isin([-6, -3, 0, 3, 6])
ax.bar(em.index, em["mean (%)"], width=0.6, color=np.where(div_k, C["blue"], C["grey"]),
       edgecolor="#fcfcfb", linewidth=2)
se = em["mean (%)"] / em["t"]
ax.errorbar(em.index, em["mean (%)"], yerr=1.96 * se.abs(), fmt="none", ecolor="#52514e", lw=1, capsize=2)
ax.axhline(0, color="#52514e", lw=0.8)
ax.set(xticks=em.index, xlabel="months relative to ex-dividend month",
       ylabel="demeaned return (%)", title="Monthly returns around quarterly dividends (blue = dividend months)")
plt.tight_layout(); plt.show()
em.round(3).T
""")
disc("1.4")

md("""
### 1.5 Daily timing: before the ex-date, after the pay date, and afterwards (2003-2024)

121k regular quarterly dividends of common stocks. Event day 0 = ex-date; the median pay date is 12 trading
days later.

**Benchmark.** Daily abnormal return = total return minus the equal-weighted return, that same day, of
dividend payers in the same dividend-yield tercile and size half (formed monthly). Two simpler benchmarks
were tried and rejected:
- *Market-adjusted* (minus the value-weighted market): low-yield payers beat the market throughout 2003-2024,
  so their CAR drifts up for the whole window regardless of dividends.
- *Mean-adjusted* (minus the stock's own average over the prior year): low yield often means the price has
  just risen, so subtracting a high past average manufactures a "reversal" for low-yield stocks.

The matched benchmark removes group-level drifts without looking back at the stock's own history.
Only stocks in the Fama-MacBeth universe (at least five years of history) have a benchmark cell.
Groups: the stock's dividend-yield tercile among payers in the event month.
""")
code("""
car = pd.read_parquet(R1 / "car_ex.parquet")
carp = pd.read_parquet(R1 / "car_pay.parquet")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for (gname, c) in [("All", C["blue"]), ("DY Low", C["orange"]), ("DY Mid", C["aqua"]), ("DY High", C["yellow"])]:
    for a, df, lab in [(ax[0], car, "ex-date"), (ax[1], carp, "pay date")]:
        s = df[df.group == gname]
        a.plot(s.k, s.car * 100, color=c, label=gname, lw=2.4 if gname == "All" else 1.6)
        a.annotate(gname, (s.k.iloc[-1], s.car.iloc[-1] * 100), xytext=(4, 0), textcoords="offset points",
                   va="center", color="#52514e", fontsize=9)
for a, lab in [(ax[0], "ex-date"), (ax[1], "pay date")]:
    a.axvline(0, color="#52514e", lw=0.8); a.axhline(0, color="#52514e", lw=0.8)
    a.set(xlabel=f"trading days relative to {lab}", title=f"Cumulative abnormal return around the {lab}")
ax[0].axvline(12, color=C["grey"], ls="--", lw=1)
ax[0].text(13, ax[0].get_ylim()[0] * 0.9 if ax[0].get_ylim()[0] < 0 else 0.02, "median pay date", fontsize=9, color="#52514e")
ax[0].set_ylabel("CAR (%)"); ax[0].legend(loc="upper left")
plt.tight_layout(); plt.show()
""")
code("""
e = pd.read_parquet(R1 / "events_daily.parquet")
e["month"] = e.exdt.dt.to_period("M")
e["decl_gap"] = (e.exdt - e.dclrdt).dt.days
W = ["pre_ex", "ex_day", "ex_to_pay", "post_pay", "later"]
labels = {"pre_ex": "[-5,-1] before ex", "ex_day": "ex-day", "ex_to_pay": "ex+1 to pay-1",
          "post_pay": "pay to pay+5", "later": "pay+6 to ex+60"}


def wtab(df):
    out = {}
    for grp, g in [("All", df)] + [(f"DY {t}", df[df.dy_tercile == t]) for t in ["Low", "Mid", "High"]]:
        bym = g.groupby("month")[W].mean()
        out[grp] = [f"{bym[w].mean() * 100:.3f} ({bym[w].mean() / bym[w].std() * np.sqrt(bym[w].count()):.2f})" for w in W]
    return pd.DataFrame(out, index=[labels[w] for w in W])


print("Mean abnormal return in each window, % (t). All events:")
display(wtab(e))
print(f"Declared at least 14 calendar days before the ex-date ({(e.decl_gap >= 14).mean():.0%} of events), "
      "so the announcement falls outside the pre-ex window:")
display(wtab(e[e.decl_gap >= 14]))
""")
disc("1.5")

md("""
### 1.7 Do flow-window returns reverse in the stock's *other* months?

Section 1.5 shows a run-up in the flow windows and a partial reversal within the quarter. The seasonal-reversal
story needs more: returns earned in the flow windows should be given back in the stock's **non-dividend months**
(this is how dividend flows could create NANN). We test that directly (`scripts/ext1_reversal.py`):

- **flow** = abnormal return [-5, -1] before the ex-date + [pay, pay+5] (dividend-seeking + reinvestment buying);
- **placebo** = same-length windows away from the flows: [-25, -21] and [pay+16, pay+20]. Any short-window return
  tends to reverse a little, so the flow coefficient is compared with the placebo coefficient;
- **outcome** = the stock's average demeaned return over its non-dividend months, starting the month after the
  last window day (so the windows can't overlap the outcome) through month t+12; also the first such month;
- Fama-MacBeth across 251 event months (2003-2023), controlling for the whole ex-month return and size.
  Returns are in decimals on the right and % on the left: a coefficient of 1 means a 1% window return moves
  the later monthly return by 0.01 percentage points.

Dividend-driven seasonal reversal predicts **flow < 0 and flow < placebo**.
""")
code("""
fr = pd.read_parquet(R1 / "flow_reversal.parquet")
fr = fr.reset_index()
def fmt(sub):
    return {v: (f"{c:.2f} ({t:.2f})" if v not in ("months", "avg N") else f"{c:,.0f}")
            for v, c, t in zip(sub["var"], sub["coef"], sub["t"])}
tab = {}
for (o, g, s), sub in fr.groupby(["outcome", "group", "spec"], sort=False):
    tab[(o, g, s)] = fmt(sub)
tab = pd.DataFrame(tab)
order = ["flow", "placebo", "flow - placebo", "pre_ex", "post_pay", "placebo_pre", "placebo_post", "div_mret", "logme", "months", "avg N"]
tab.reindex(order).fillna("")
""")
disc("1.7")

md("### 1.8 Summary of Extension 1")
disc("1.8")

# =====================================================================
md("""
## 2. Trading costs

**Question.** Are the seasonality factors still profitable after paying to trade them? The factors
rebalance every month, so their trading costs could be large.

**Method** (`scripts/ext2_costs.py`):
- **Turnover.** Between rebalances, positions drift with returns. At each month-end, the strategy trades from
  drifted weights back to the new target weights. Turnover = sum of |trades| per $1 long and $1 short,
  so the maximum is 4 (both sides fully replaced).
- **Cost** = sum over stocks of |trade| × half-spread, with spreads measured at the rebalancing date.
  Half-spread measures:
  - **Main measure.** 2003-2024: *measured* effective spreads = CRSP closing bid/ask × the effective/quoted
    ratio from Massive trades that year (2.1). 1963-2002: Hasbrouck's (2009) Gibbs estimates of effective
    cost, the standard published source for historical US trading costs (annual, per stock).
  - **Why not something else before 2003?** Massive's quote history starts on 2003-09-10. CRSP's closing
    quotes exist from 1983 (Nasdaq) and about 1993 (NYSE/AMEX), but before 2003 the NYSE closing quotes
    include wide quotes posted after the close (median 3/8 of a dollar for large stocks in 1996), overstating
    trading-hours spreads 2-3x.
  - **Corwin-Schultz (CS)**, for reference: estimates the spread from daily highs and lows (the high-low range
    reflects both volatility and the bid-ask bounce; comparing one-day with two-day ranges separates them).
  - All estimators built from daily prices (Gibbs, CS) overstate spreads of liquid stocks, because they can't
    fully separate volatility from the bounce. **Pre-2003 costs are therefore conservative**, especially for
    large caps.
- **Net return** = gross return - cost. Alphas are on the Fama-French five factors plus momentum.
- **Break-even half-spread** = mean gross return / mean turnover: the average half-spread at which the
  strategy just breaks even.

Results are shown separately for **2003-2024 (measured costs)** and **1963-2002 (estimated, conservative)**.
**Break-even half-spreads** don't depend on which spread estimate is right: they say how large spreads would
have to be to wipe out the returns, and can be compared with any spread figure.

**What's left out.** Only the spread is counted. Price impact (large trades moving the price) and short-selling
fees are excluded, so these net returns are an upper bound for a large investor.
""")

code("""
import statsmodels.api as sm_
R2 = D / "results" / "ext2"
mon = pd.read_parquet(R2 / "monthly.parquet")
mon[["factor", "variant"]] = mon.strategy.str.split("|", expand=True)
mon["month"] = pd.to_datetime(mon.month).dt.to_period("M")
ff = pd.read_parquet(D / "french" / "ff_monthly.parquet")
ff.index = ff.index.to_period("M")
FF6 = ["MKTRF", "SMB", "HML", "RMW", "CMA", "UMD"]


def alpha(y):
    X = ff.loc[ff.index.intersection(y.index), FF6].dropna()
    r = sm_.OLS(y.loc[X.index], sm_.add_constant(X)).fit()
    return r.params["const"] * 100, r.tvalues["const"]


def summarize(df, measure, start, end):
    s = df.set_index("month").loc[start:end]
    c = s["cost_" + measure]
    s, c = s[c.notna()], c[c.notna()]
    g, n = s.gross, s.gross - c
    ga, gt = alpha(g)
    na, nt = alpha(n)
    tstat = lambda x: x.mean() / x.std() * np.sqrt(len(x))
    return {"gross %": g.mean() * 100, "t(gross)": tstat(g), "cost %": c.mean() * 100,
            "net %": n.mean() * 100, "t(net)": tstat(n),
            "gross alpha %": ga, "t(g-alpha)": gt, "net alpha %": na, "t(n-alpha)": nt,
            "turnover": s.turnover.mean(), "avg half-spread %": c.mean() / s.turnover.mean() * 100,
            "break-even half-spread %": g.mean() / s.turnover.mean() * 100,
            "Sharpe gross": g.mean() / g.std() * np.sqrt(12), "Sharpe net": n.mean() / n.std() * np.sqrt(12),
            "months": len(s)}


def table(variants, specs, factors=("ANN", "NANN", "AMN")):
    rows = {}
    for f in factors:
        for v in variants:
            df = mon[(mon.factor == f) & (mon.variant == v)]
            for lab, (meas, a, b) in specs.items():
                rows[(f, v, lab)] = summarize(df, meas, a, b)
    return pd.DataFrame(rows).T.round(2)
""")

md("""
### 2.1 How large are the spreads? Comparing the measures

Median half-spreads by NYSE size quintile and exchange, in two periods where several measures overlap.
""")
code("""
ss = pd.read_parquet(R2 / "stock_spreads.parquet")
ss["year"] = ss.month.dt.year
ss["size quintile"] = ss.size_dec // 2 + 1
ss["exchange"] = np.where(ss.exch_lag == 3, "Nasdaq", "NYSE/AMEX")
lab = {"hs_main": "main (measured effective)", "hs_quoted": "CRSP closing quote", "hs_gibbs": "Gibbs", "hs_cs": "raw CS"}
for per, a, b, cols in [("2003-2009", 2003, 2009, ["hs_main", "hs_quoted", "hs_gibbs", "hs_cs"]),
                        ("1993-2002", 1993, 2002, ["hs_quoted", "hs_gibbs", "hs_cs"])]:
    x = ss[ss.year.between(a, b) & ~ss.hs_quoted_filled & ~ss.hs_gibbs_filled]
    v = x.groupby(["exchange", "size quintile"])[cols].median().mul(100).rename(columns=lab)
    print(f"{per}: median half-spread (%), NYSE size quintile 1 = small")
    display(v.unstack("exchange").round(3).T)
er = pd.read_parquet(R2 / "eff_ratio.parquet").loc[2003:]
print("Effective / quoted ratio by year (from Massive trades; interpolated between sample years):")
display(er.T.round(2))
""")
code("""
anb = mon[(mon.factor == "ANN") & (mon.variant == "base")].set_index("month").loc["1963":]
names = {"main": "main", "quoted": "CRSP closing quote", "gibbs": "Gibbs", "cs": "raw CS"}
hs = pd.DataFrame({m: anb["cost_" + m] / anb.turnover * 100 for m in names})
hs = hs.rolling(12, min_periods=6).mean()
hs.index = hs.index.to_timestamp()
fig, ax = plt.subplots(figsize=(9, 3.6))
for m, c in [("cs", C["grey"]), ("quoted", C["aqua"]), ("gibbs", C["orange"]), ("main", C["blue"])]:
    s = hs[m].dropna()
    if m == "quoted":
        s = s.loc["1993":]
    ax.plot(s.index, s, color=c, label=names[m], lw=2.6 if m == "main" else 1.4)
    ax.annotate(names[m], (s.index[-1], s.iloc[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                color="#52514e", fontsize=9)
ax.axvline(pd.Timestamp("2003-01-01"), color=C["grey"], ls="--", lw=1)
ax.text(pd.Timestamp("2003-06-01"), 0.012, "measured spreads from 2003", fontsize=8, color="#52514e")
ax.set(yscale="log", ylabel="half-spread (%)", ylim=(0.01, 3),
       title="Average half-spread paid on ANN trades (weighted by trade size, 12-month average)")
ax.legend(loc="lower left"); plt.tight_layout(); plt.show()
""")
disc("2.1")

md("""
### 2.2 Turnover, net returns and break-even costs: the paper's factors
""")
code("""
specs = {"2003-2024 (measured)": ("main", "2003-01", "2024-12"),
         "1963-2002 (Gibbs)": ("main", "1963-01", "2002-12"),
         "1963-2016 (paper's sample)": ("main", "1963-01", "2016-12"),
         "1963-2024 (all)": ("main", "1963-01", "2024-12")}
t22 = table(["base"], specs)
t22.droplevel(1)[["gross %", "t(gross)", "cost %", "net %", "t(net)", "gross alpha %", "net alpha %", "t(n-alpha)",
                  "turnover", "avg half-spread %", "break-even half-spread %"]]
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for a, f in zip(ax, ["ANN", "NANN", "AMN"]):
    s = mon[(mon.factor == f) & (mon.variant == "base")].set_index("month").loc["1963":"2024"]
    x = s.index.to_timestamp()
    a.plot(x, np.log1p(s.gross).cumsum(), color=C["blue"], label="gross")
    a.plot(x, np.log1p(s.gross - s.cost_main).cumsum(), color=C["orange"], label="net of costs")
    a.axvline(pd.Timestamp("2003-01-01"), color=C["grey"], ls="--", lw=1)
    a.axhline(0, color="#52514e", lw=0.8)
    a.set(title=f)
ax[0].set_ylabel("cumulative log return"); ax[0].legend(loc="upper left")
plt.suptitle("Gross vs net of trading costs, 1963-2024 (Gibbs before 2003, measured after)", fontweight="bold", y=1.02)
plt.tight_layout(); plt.show()
""")
code("""
# Slide figure (slide 12, trading costs 2003-2024): same data as above, drawn for the presentation and saved to slide_figures/
_f = ROOT / "scripts" / "fig_costs_bars.py"
with plt.rc_context():
    exec(open(_f).read(), {"__file__": str(_f), "__name__": "__main__"})
    plt.show()
""")
code("""
# Slide figure (appendix, trading costs 1963-2024): same data as above, drawn for the presentation and saved to slide_figures/
_f = ROOT / "scripts" / "fig_costs_pct.py"
with plt.rc_context():
    exec(open(_f).read(), {"__file__": str(_f), "__name__": "__main__"})
    plt.show()
""")
disc("2.2")

md("""
### 2.3 Can turnover be reduced?

- **Buffer:** a stock enters the long (short) side above the 70th (below the 30th) percentile, but is kept
  until it falls below the 60th (rises above the 40th). This avoids selling stocks that barely cross a cutoff.
- **Big:** large caps only (above the NYSE median): $1 in big-high, $1 short big-low. These are cheaper to trade.
- **Blend:** 50/50 with our own momentum (UMD) or value (HML) factor, built the same way. When the two
  strategies trade the same stock in opposite directions, the trades net out.
""")
code("""
variants = ["base", "buffer", "big", "big+buffer", "blend UMD", "blend HML"]
cols = ["gross %", "cost %", "net %", "t(net)", "net alpha %", "t(n-alpha)", "turnover", "break-even half-spread %", "Sharpe net"]
for lab, spec in [("2003-2024, measured costs", {"x": ("main", "2003-01", "2024-12")}),
                  ("1963-2002, Gibbs-estimated costs (conservative)", {"x": ("main", "1963-01", "2002-12")})]:
    print(lab)
    display(table(variants, spec).droplevel(2)[cols])
ref = {}
for f in ["UMD", "HML"]:
    df = mon[(mon.factor == f) & (mon.variant == "base")]
    ref[f] = summarize(df, "main", "2003-01", "2024-12")
print("Reference: our UMD and HML standalone, 2003-2024 (measured costs)")
pd.DataFrame(ref).T[["gross %", "cost %", "net %", "t(net)", "turnover"]].round(2)
""")
disc("2.3")

md("### 2.4 Summary of Extension 2")
disc("2.4")
md("""
## 3. Publication effect

**Question.** Did the factors earn less after the anomalies were published? McLean and Pontiff (2016) find
that anomaly returns fall by about a third after publication, and more in stocks that are cheap to trade.
This is consistent with investors learning about the mispricing and trading it away.

**Method** (`scripts/ext3_publication.py`). Monthly factor returns (%) regressed on period dummies:

r_t = a + b1 × PostSample_t + b2 × PostPublication_t + e_t

- *a* is the in-sample mean; *b1* and *b2* are the changes after the original sample ends and after publication.
- t-statistics use Newey-West standard errors (12 lags).
- **Two discoveries, two sets of dates:**
  - **HS2008:** Heston & Sadka (2008) documented seasonality (ANN) using data through 2002-12; published 2008-02.
  - **KLN:** Keloharju, Linnainmaa & Nyberg documented the seasonal reversal (NANN, AMN) using data through
    2016-12; online July 2020. Because the paper circulated earlier, **KLN-submitted** repeats the test with
    the journal submission date (11 April 2019) as the publication date.
- Sample: 1963-2025. 2025 comes from CRSP's v2 file, so the post-publication window for KLN is 66 months.
- **Benchmarks:** French's momentum (UMD) and value (HML) factors over the same windows. If they fell just as
  much, the decline may reflect a general weakening of anomalies, not this publication.
- Each factor is also split into its **large-cap leg** (big-high minus big-low) and **small-cap leg**. If
  arbitrage drove the decline, it should be larger in large caps, which are cheaper to trade (Section 2).
""")
code("""
R3 = D / "results" / "ext3"
mp = pd.read_parquet(R3 / "mp_regressions.parquet")
cols = ["in-sample", "t(in)", "post-sample chg", "t(b1)", "post-pub chg", "t(b2)", "post-pub level", "N post-sample", "N post-pub"]
pairs = [("HS2008", "ANN"), ("HS2008", "AMN"), ("KLN", "ANN"), ("KLN", "NANN"), ("KLN", "AMN"),
         ("KLN-submitted", "ANN"), ("KLN-submitted", "NANN"), ("KLN-submitted", "AMN"),
         ("HS2008", "UMD"), ("HS2008", "HML"), ("KLN", "UMD"), ("KLN", "HML")]
for ctrl, lab in [("none", "Raw returns (%)"), ("FF5+UMD", "Alphas with Fama-French five factors + momentum")]:
    x = mp[mp.controls == ctrl].set_index(["scheme", "factor"])
    print(lab)
    display(x.loc[[p for p in pairs if p in x.index], cols].round(2))
""")
code("""
legs = mp[(mp.controls == "none")].set_index(["scheme", "factor"])
rows = [(s, f"{k} {leg}") for s, ks in [("HS2008", ["ANN", "AMN"]), ("KLN", ["ANN", "NANN", "AMN"])] for k in ks
        for leg in ["large", "small"]]
print("Large-cap vs small-cap legs (raw returns, %)")
legs.loc[rows, ["in-sample", "post-sample chg", "t(b1)", "post-pub chg", "t(b2)", "post-pub level"]].round(2)
""")
code("""
pm = pd.read_parquet(R3 / "period_means.parquet")
keep = ["ANN", "NANN", "AMN", "ANN large", "NANN large", "AMN large", "UMD", "HML"]
order = ["1963-2002", "2003-2008/01", "2008/02-2016", "2017-2020/06", "2020/07-2025"]
g = pm[pm.factor.isin(keep)].pivot(index="factor", columns="period", values="mean %")[order].loc[keep]
n = pm[pm.factor.isin(keep)].pivot(index="factor", columns="period", values="net mean %")[order].loc[keep[:6]]
print("Mean monthly return (%) by period. Gross:")
display(g.round(2))
print("Net of trading costs (Section 2 main measure; costs run to 2024-12, so the last column covers 2020/07-2024):")
display(n.round(2))
""")
code("""
r = pd.read_parquet(R3 / "returns.parquet")
roll = r.rolling(60, min_periods=48).mean()
roll.index = roll.index.to_timestamp()
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
events = [("2002-12-31", "HS sample ends"), ("2008-02-01", "HS published"), ("2016-12-31", "KLN sample ends"),
          ("2020-07-01", "KLN online")]
for a, k in zip(ax, ["ANN", "NANN", "AMN"]):
    a.plot(roll.index, roll["UMD"], color=C["grey"], lw=1.2, label="UMD (benchmark)")
    a.plot(roll.index, roll[k], color=C["blue"], lw=2, label=k)
    a.axhline(0, color="#52514e", lw=0.8)
    for d, txt in events:
        a.axvline(pd.Timestamp(d), color=C["orange"], lw=1, ls="--")
    a.set(title=k, xlim=(pd.Timestamp("1967-01-01"), pd.Timestamp("2026-06-30")))
for d, txt in events:
    ax[0].text(pd.Timestamp(d), ax[0].get_ylim()[1] * 0.97, " " + txt, rotation=90, va="top", fontsize=7, color="#52514e")
ax[0].set_ylabel("60-month rolling mean (%)"); ax[0].legend(loc="lower left", fontsize=8)
plt.suptitle("Factor returns over time, with discovery and publication dates", fontweight="bold", y=1.02)
plt.tight_layout(); plt.show()
""")
code("""
# Slide figure (slide 14, decay): same data as above, drawn for the presentation and saved to slide_figures/
_f = ROOT / "scripts" / "fig_decay_bars.py"
with plt.rc_context():
    exec(open(_f).read(), {"__file__": str(_f), "__name__": "__main__"})
    plt.show()
""")
disc("3.1")
md("### 3.2 Summary of Extension 3")
disc("3.2")
md("""
## 4. Earnings-announcement months: is the "contrived" risk story realistic?

**Question.** The paper dismisses a risk story in which stocks earn their premia in different calendar months
as "contrived" (p. 140). But real events do sort firms by calendar month, and earnings announcements are the
obvious one: firms announce in roughly the same months every year, and announcement months earn a premium
often read as compensation for risk. If seasonality and seasonal reversal are concentrated in announcement
months, that event-based risk story becomes a real competitor to mispricing.

**Method** (`scripts/compustat_rdq.py`, `scripts/ext4_earnings.py`). Announcement dates come from Compustat
quarterly `RDQ`; Massive's earnings endpoint is not in our subscription. Coverage is good from the early
1970s, so the sample is 1975-2024. Same design as Extension 1:
- *expected announcement month*: the firm announced in t-3, t-6, t-9 or t-12 (known in advance);
- Table 1 regressions split by expected announcement months; signals rebuilt with past announcement months
  dropped; announcement-month interactions;
- **Figure 5 timing check**: the other-month signal split into its 11 calendar-month components.
  A quarterly event schedule predicts *positive* coefficients at months +3, +6 and +9.
""")
code("""
R4 = D / "results" / "ext4"
for per in ["1975_2016", "1975_2024"]:
    t = pd.read_parquet(R4 / f"t1_split_{per}.parquet")
    print(f"\\n{per.replace('_', '-')}: predicted month is an expected announcement month or not")
    display(ct(t))
""")
disc("4.1")
code("""
for per in ["1975_2016", "1975_2024"]:
    t = pd.read_parquet(R4 / f"t2_dropped_{per}.parquet")
    out = {}
    for c in t.columns:
        s, o = ("same", "other") if pd.notna(t.loc[("same", "coef"), c]) else ("same_na", "oth_na")
        out[c] = {"same-month": f"{t.loc[(s, 'coef'), c]:.2f} ({t.loc[(s, 't'), c]:.2f})",
                  "other-month": f"{t.loc[(o, 'coef'), c]:.2f} ({t.loc[(o, 't'), c]:.2f})",
                  "avg N": f"{t.loc[('avg N', 'coef'), c]:,.0f}"}
    print(f"\\n{per.replace('_', '-')}: signals with the stock's past announcement months dropped")
    display(pd.DataFrame(out))
    t = pd.read_parquet(R4 / f"t3_interactions_{per}.parquet")
    print("Interactions with the expected-announcement-month dummy:")
    display(ct(t, ["same", "other", "exp_ea", "same_x_exp", "other_x_exp"]).replace("", "-"))
""")
disc("4.2")
code("""
def f5(file):
    t = pd.read_parquet(R4 / file)
    out = {}
    for c in t.columns:
        sfx = "_na" if "dropped" in c else ""
        names = [f"same{sfx}"] + [f"m{k}{sfx}" for k in range(1, 12)]
        out[c] = [t.loc[(n, "t"), c] for n in names]
    return pd.DataFrame(out, index=["Same"] + [f"+{k}" for k in range(1, 12)])

a, b = f5("fig5_1963_2016.parquet"), f5("fig5_1975_2016.parquet")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
x = np.arange(12)
for axi, (title, cols_) in zip(ax, [("All stocks", ["All stocks", "All stocks, announcement months dropped"]),
                                    ("All-but-microcaps", ["All-but-microcaps", "All-but-microcaps, announcement months dropped"])]):
    axi.bar(x - 0.21, a[cols_[0]], width=0.4, color=C["blue"], label="1963-2016 (paper's sample)",
            edgecolor="#fcfcfb", linewidth=1)
    axi.bar(x + 0.21, b[cols_[1]], width=0.4, color=C["orange"], label="1975-2016, announcement months dropped",
            edgecolor="#fcfcfb", linewidth=1)
    for k in (3, 6, 9):
        axi.axvspan(k - 0.5, k + 0.5, color=C["grey"], alpha=0.12, lw=0)
    axi.axhline(0, color="#52514e", lw=0.8)
    for y in (-1.96, 1.96):
        axi.axhline(y, color=C["grey"], lw=0.8, ls="--")
    axi.set(xticks=x, xticklabels=a.index, title=title, xlabel="calendar month relative to the predicted month")
ax[0].set_ylabel("t-value"); ax[0].legend(loc="upper right", fontsize=8)
plt.suptitle("Figure 5 replication: which past calendar months predict returns? (grey = +3, +6, +9)",
             fontweight="bold", y=1.02)
plt.tight_layout(); plt.show()
print("t-values:"); display(pd.concat({"1963-2016": a, "1975-2016": b}, axis=1).T.round(2))
""")
disc("4.3")
code("""
ev4 = pd.read_parquet(R4 / "event_monthly.parquet")
g = ev4.groupby(["k", "month"]).ar.mean().groupby("k")
em4 = pd.DataFrame({"mean (%)": g.mean() * 100, "t": g.mean() / g.std() * np.sqrt(g.count())})
em4.round(2).T
""")
md("### 4.4 Summary of Extension 4")
disc("4.4")
md("""
## 5. Testing the "perfect reversal" claim

**Question.** The paper says it "cannot reject" that seasonalities reverse perfectly: a stock's unusually high
expected return in one calendar month is fully offset by lower expected returns in its other months (pp. 139,
160). The evidence is a calibrated simulation (Section 2, Figs. 2-3) in which perfect reversal is *imposed*,
not estimated, followed by the check that the imposed model reproduces the Eq. (13) slope (-0.057 in the paper).
We ask whether that check can actually tell perfect reversal from partial reversal, and we estimate the fraction.

**Model** (`scripts/ext5_sim.py`, `scripts/ext5_run.py`), the paper's Eqs. (9)-(12) with one change:
- returns = seasonal expected return + noise; the noise has long-term reversals (lags 13-120), with strength
  set by two parameters (dbar, gamma);
- 12 calendar-month expected returns per stock are drawn, then **a fraction φ of their annual mean is subtracted**.
  φ = 1 is the paper's model (seasonalities fully reverse within the year); φ = 0 means no reversal.

**Calibration** (simulated method of moments, as in the paper): four parameters (size of seasonality σμ, noise
σξ, long-term reversal dbar and gamma) are chosen to match the paper's 20 moments: the cross-sectional return
variance, Fama-MacBeth slopes at annual lags 12-120, and slopes on the non-annual average returns of years 2-10.
The data moments use all 23,895 stocks in 1963-2016. Simulated panels use a fixed random third of the stocks
(7,965), each with its actual months alive. Common random numbers are used within each calibration.

- **5a:** for φ = 0, 0.25, 0.5, 0.75 and 1, calibrate on the 20 moments with identity weights (as in the paper), then
  compute the Eq. (13) slope the calibrated model implies (average of 10 fresh simulations). Also the most literal
  version: hold the φ = 1 parameters fixed and change only φ.
- **5b:** add Eq. (13) as a 21st moment. Weight each moment by 1/((1 + N/NS) × SE²) (data standard errors, inflated
  for simulation noise), re-calibrate the other four parameters at each φ on a grid, and report J(φ).
  95% confidence set = {φ : J(φ) - min J ≤ 3.84}.
""")
code("""
R5 = D / "results" / "ext5"
dmom = pd.read_parquet(R5 / "data_moments.parquet")
print("Data moments, 1963-2016 (all stocks). Eq. (13) standard error from a block bootstrap over years (200 draws).")
display(dmom.T.round(4))
runs = pd.read_parquet(R5 / "runs.parquet").sort_values(["kind", "phi"])
fixed = pd.read_parquet(R5 / "fixed_params.parquet")
a = runs[runs.kind == "5a"].set_index("phi")
tab5a = pd.DataFrame({
    "J (20 moments)": a.J.map(lambda v: f"{v:.5f}"),
    "sigma_mu": a.sigma_mu.round(4), "sigma_xi": a.sigma_xi.round(3), "dbar": a.dbar.round(4),
    "gamma": a.gamma.round(6),
    "Eq. 13, re-calibrated": [f"{m:.4f} ({s:.4f})" for m, s in zip(a.eq13_sim, a.eq13_sim_sd)],
    "Eq. 13, phi=1 parameters fixed": [f"{m:.4f} ({s:.4f})" for m, s in zip(fixed.set_index("phi").eq13_sim, fixed.set_index("phi").eq13_sim_sd)],
})
print(f"5a: model by phi (simulation standard deviation of Eq. 13 in parentheses). "
      f"Data Eq. 13 = {dmom.loc['eq13', 'data']:.4f} (SE {dmom.loc['eq13', 'se']:.4f}); paper -0.057.")
tab5a
""")
code("""
e13, se13 = dmom.loc["eq13", "data"], dmom.loc["eq13", "se"]
b = runs[runs.kind == "5b"].set_index("phi").sort_index()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].axhspan(e13 - 1.96 * se13, e13 + 1.96 * se13, color=C["grey"], alpha=0.18, lw=0)
ax[0].axhline(e13, color="#52514e", lw=1, ls="--")
ax[0].text(0.01, e13 + 1.96 * se13 + 0.001, "data ± 95% band", fontsize=8, color="#52514e")
for lab, s, c in [("re-calibrated at each phi", a.eq13_sim, C["blue"]),
                  ("phi = 1 parameters held fixed", fixed.set_index("phi").eq13_sim, C["orange"])]:
    ax[0].plot(s.index, s.values, marker="o", ms=6, color=c, label=lab)
ax[0].set(xlabel="phi (fraction of seasonality that reverses)", ylabel="Eq. (13) slope",
          title="5a: what Eq. (13) slope does each phi produce?")
ax[0].legend(loc="lower left", fontsize=8)
dJ = b.J - b.J.min()
ax[1].plot(dJ.index, dJ.values, marker="o", ms=6, color=C["blue"])
ax[1].axhline(3.84, color=C["orange"], ls="--", lw=1)
ax[1].text(0.02, 3.95, "95% cut-off (3.84)", fontsize=8, color="#52514e")
ax[1].set(xlabel="phi", ylabel="J(phi) - min J", ylim=(-0.2, 4.5),
          title="5b: profile of the model fit (21 moments)")
plt.tight_layout(); plt.show()
inside = dJ[dJ <= 3.84].index
print(f"5b: J minimized at phi = {dJ.idxmin():.2f}; J ranges from {b.J.min():.2f} to {b.J.max():.2f} across phi in [0, 1]. "
      f"95% confidence set: phi in [{inside.min():.2f}, {inside.max():.2f}] (the entire grid).")
display(b[["J", "sigma_mu", "sigma_xi", "dbar", "gamma", "eq13_sim"]].round(5))
""")
disc("5.1")
md("### 5.2 Summary of Extension 5")
disc("5.2")
md("""
## 6. Limits to arbitrage, re-tested with measured spreads

**Question.** If seasonalities are mispricing, they should be strongest where arbitrage is hardest. The paper's
Table 6 tests this with indirect proxies (size, idiosyncratic volatility, institutional ownership) and finds
interactions that mostly have the wrong sign or are insignificant. The authors blame weak proxies. We add the
most direct proxy available, **the bid-ask spread** from Section 2.

**Method** (`scripts/wrds_pull_ext6.py`, `scripts/ext6_limits.py`):
- **Idiosyncratic volatility:** standard deviation of residuals from a Fama-French three-factor regression on
  the stock's daily returns in the previous month.
- **Institutional ownership:** Thomson Reuters 13F holdings / shares outstanding, from the quarter-end two to
  four months earlier (to allow for the filing lag), size-adjusted as in Nagel (2005).
- **Spread:** Section 2's half-spread (measured effective spreads from 2003; Hasbrouck Gibbs estimates before).
- **Table 6 regressions:** as in the paper, all variables are converted into cross-sectional z-scores, and
  interactions are products of z-scores. Coefficients x100. Sample 1980-04 to 2016-12, as in the paper, and
  2003-2024. Specifications: (1) main effects; (2) with interactions (the paper's); (3) adding the spread and
  its interactions; (4) the spread alone (with size).
- **Table A5-style conditional sorts:** sort on the proxy first (size: microcaps / small / large; others:
  quintiles), then within each group into quintiles of (same-month - other-month), equal-weighted. The table
  shows the high-minus-low return in each group and the difference between the extreme groups.

**What limits to arbitrage predicts:** stronger seasonality (positive same-month interaction) and stronger
reversal (negative other-month interaction) for small, volatile, low-ownership and **high-spread** stocks.
""")
code("""
R6 = D / "results" / "ext6"
rows6 = ["same", "other", "logme x same", "logme x other", "ivol x same", "ivol x other",
         "io_adj x same", "io_adj x other", "spread", "spread x same", "spread x other", "avg N"]
def t6(per):
    t = pd.read_parquet(R6 / f"t6_{per}.parquet")
    out = {}
    for samp, spec in dict.fromkeys((a, b) for a, b, _ in t.columns):
        c, s = t[(samp, spec, "coef")], t[(samp, spec, "t")]
        out[(samp, spec)] = [("" if r not in c.index or pd.isna(c[r]) else
                              (f"{c[r]:,.0f}" if r == "avg N" else f"{c[r]:.2f} ({s[r]:.2f})")) for r in rows6]
    return pd.DataFrame(out, index=rows6)
print("1980-2016 (paper's sample). Paper's Regression (2): same 0.24 (7.30), other -0.15 (-3.60); "
      "size x same 0.06 (1.79), size x other 0.06 (1.92); ivol x same -0.03 (-1.08), ivol x other -0.04 (-1.40); "
      "IO x same 0.04 (2.10), IO x other -0.01 (-0.35)")
display(t6("1980_2016"))
print("2003-2024 (measured spreads)")
display(t6("2003_2024"))
""")
disc("6.1")
code("""
cs = pd.read_parquet(R6 / "cond_sorts.parquet").reset_index()
cs["cell"] = [f"{m:.2f} ({t:.2f})" for m, t in zip(cs["Q5-Q1 %"], cs["t"])]
names = {"logme": "size", "ivol": "idio. volatility", "io_adj": "inst. ownership", "spread": "bid-ask spread"}
cs["proxy"] = cs.proxy.map(names)
tab = cs.pivot_table(index=["proxy", "group"], columns="period", values="cell", aggfunc="first")
print("Equal-weighted high-minus-low (same - other) quintile spread within each proxy group, % per month (t). "
      "Paper (Table A5 text): microcaps 1.01 vs large 0.76 (difference t = 2.01); ivol Q1 0.73 vs Q5 1.11 (t = 1.56); "
      "IO low 1.01 vs high 1.12.")
display(tab)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for a, per in zip(ax, ["1980-2016", "2003-2024"]):
    s = pd.read_parquet(R6 / "cond_sorts.parquet").loc[(per, "spread")]
    s = s.loc[["1", "2", "3", "4", "5"]]
    a.bar(s.index, s["Q5-Q1 %"], color=C["blue"], edgecolor="#fcfcfb", linewidth=2, width=0.6)
    a.errorbar(s.index, s["Q5-Q1 %"], yerr=1.96 * s["Q5-Q1 %"] / s["t"], fmt="none", ecolor="#52514e", lw=1, capsize=2)
    a.set(title=per, xlabel="bid-ask spread quintile (1 = narrowest)")
ax[0].set_ylabel("seasonality spread (% / month)")
plt.suptitle("Seasonality return spread by bid-ask spread quintile", fontweight="bold", y=1.02)
plt.tight_layout(); plt.show()
""")
disc("6.2")
md("### 6.3 Summary of Extension 6")
disc("6.3")
md("""
## 7. Mood and sentiment

**Question.** Hirshleifer, Jiang and Meng (2020) argue that investor mood varies by calendar month: high in
January and March, low in September and October. Stocks that are sensitive to mood should do well in
high-mood months and badly in low-mood months, which could look like seasonality. The paper's Table 5
finds that seasonal reversals are about as strong outside these months as inside them. We
(i) replicate Table 5, (ii) extend it to 2024, and (iii) check whether the mood-month split looks different
for dividend payers or around earnings announcements (Extensions 1 and 4).

**Method** (`scripts/ext7_mood.py`). Same controls as Table 5: log ME, log BE/ME, r1, r12,2 and r60,13.
**Mood beta** follows the paper:
- at each year-end, a market beta against the equal-weighted market, estimated from up to ten years of data
  using only mood months (the four fixed ones plus each year's two best and two worst market months);
- the control is the average of the betas estimated 2 to 5 years earlier.

As a check on the betas, we replicate Hirshleifer et al.'s key test: in mood months, returns regressed on
the beta (high-mood) or minus the beta (low-mood).
""")
code("""
R7 = D / "results" / "ext7"
h = pd.read_parquet(R7 / "hjm_check.parquet")
print(f"Mood-beta check (mood months, 1963-2016): {h.loc[('signed_beta', 'coef')].iloc[0]:.2f} "
      f"(t = {h.loc[('signed_beta', 't')].iloc[0]:.2f}); paper's replication 1.63 (5.17); Hirshleifer et al. 1.47 (4.83)")
t = pd.read_parquet(R7 / "t5_1963_2016.parquet")
ours = ct(t, ["same", "other", "mood_beta"]).replace("", "-")
paper = pd.DataFrame({
    "All stocks: all months": ["4.93 (8.56)", "-16.05 (-5.71)", "-"],
    "All stocks: Jan, Mar, Sep, Oct": ["5.67 (5.62)", "-19.67 (-4.00)", "-"],
    "All stocks: other months": ["4.56 (6.50)", "-14.23 (-4.16)", "-"],
    "All stocks: with mood beta": ["6.60 (9.64)", "-14.03 (-3.98)", "0.15 (1.27)"],
    "All-but-microcaps: all months": ["6.56 (8.66)", "-12.84 (-3.46)", "-"],
    "All-but-microcaps: Jan, Mar, Sep, Oct": ["9.03 (6.32)", "-11.70 (-1.80)", "-"],
    "All-but-microcaps: other months": ["5.32 (6.06)", "-13.41 (-2.96)", "-"],
    "All-but-microcaps: with mood beta": ["7.55 (9.16)", "-14.32 (-3.72)", "0.12 (0.93)"]},
    index=["same", "other", "mood_beta"])
print("Table 5, Panel A, 1963-2016: ours vs the paper")
pd.concat({"Ours": ours.loc[["same", "other", "mood_beta"]], "Paper": paper}).T.swaplevel(axis=1).sort_index(axis=1, level=0)
""")
disc("7.1")
code("""
for per in ["1963_2024", "2003_2024"]:
    t = pd.read_parquet(R7 / f"t5_{per}.parquet")
    print(f"\\n{per.replace('_', '-')}")
    display(ct(t, ["same", "other", "mood_beta"]).replace("", "-").T)
""")
disc("7.2")
code("""
t = pd.read_parquet(R7 / "splits.parquet")
print("Mood months (Jan, Mar, Sep, Oct) vs other months, split by dividend payers (1963-2024) "
      "and by expected announcement months (1975-2024)")
ct(t).T
""")
disc("7.3")
md("### 7.4 Summary of Extension 7")
disc("7.4")

# =====================================================================
md("""
## 8. Follow-ups

Questions raised by the extensions, tested here:
- **8.1** (from Ext. 7) Are seasonality and reversal really absent in "quiet" months, those with no mood event and no
  expected announcement? (`scripts/fu_quiet.py`)
- **8.2** (from Ext. 2-3) Is large-cap ANN, the only version that survived spreads, a real, tradable strategy?
  (`scripts/fu_largecap.py`)
- **8.3** (from Ext. 5) Can any moment pin down the reversal fraction? (`scripts/fu_ident.py`)
""")
md("""
### 8.1 Quiet months

*quiet* = neither a mood month (Jan, Mar, Sep, Oct) nor an expected earnings-announcement month; *quiet2* also excludes
expected dividend months. About 28% of stock-months are quiet (21% for quiet2). The direct test is the interaction of each
signal with the quiet dummy in one regression (Table 1 controls plus r60_13; slopes x100).
""")
code("""
RF = D / "results" / "followups"
q = pd.read_parquet(RF / "quiet.parquet").reset_index()
keep = ["same", "other", "quiet", "same_x_quiet", "other_x_quiet", "quiet2", "same_x_quiet2", "other_x_quiet2", "avg N"]
q = q[q["var"].isin(keep)]
q["cell"] = [f"{c:.2f} ({t:.2f})" if pd.notna(t) else f"{c:,.0f}" for c, t in zip(q.coef, q.t)]
tab = q.pivot_table(index=["period", "sample", "spec"], columns="var", values="cell", aggfunc="first")
tab[[k for k in keep if k in tab.columns]].fillna("")
""")
disc("8.1")
md("""
### 8.2 Large-cap ANN

$1 long big-high and $1 short big-low (stocks above the NYSE median), value-weighted, monthly rebalancing. Three checks:
- **stability** across sub-periods;
- **industry seasonality:** an industry factor (IND) that ranks French's 48 industries on their average same-calendar-month
  return over the prior 20 years and goes long the top 10, short the bottom 10;
- **price impact:** the square-root law. Trading $Q in a stock costs Q × (half-spread + Y × daily volatility × √(Q / average
  daily dollar volume)), with Y = 0.5 (base) or 1 (conservative). The whole rebalance trades at the month-end close in one
  day, which overstates impact.
""")
code("""
p = pd.read_parquet(RF / "largecap_periods.parquet")
print("Gross and net (Section 2 spreads) returns, % per month")
display(p.round(2))
a = pd.read_parquet(RF / "largecap_alphas.parquet")
print("Alphas (% per month), Newey-West t-statistics")
display(a.round(3))
imp = pd.read_parquet(RF / "largecap_impact.parquet")
imp["fund size"] = imp["fund size $"].map(lambda v: f"${v/1e6:,.0f}M" if v < 1e9 else f"${v/1e9:,.0f}B")
imp["cell"] = [f"{n:.2f} ({t:.2f})" for n, t in zip(imp["net %"], imp["t(net)"])]
print("Net return after spreads and price impact, % per month (t), by fund size (dollars in each side)")
display(imp.pivot_table(index="fund size", columns=["period", "Y"], values="cell", aggfunc="first")
        .reindex(["$10M", "$100M", "$300M", "$1B", "$3B", "$10B"]))
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for (per, Y), c, ls in [(("2003-2024", 0.5), C["blue"], "-"), (("2003-2024", 1.0), C["blue"], "--"),
                        (("2017-2024", 0.5), C["orange"], "-"), (("2017-2024", 1.0), C["orange"], "--")]:
    s = imp[(imp.period == per) & (imp.Y == Y)].sort_values("fund size $")
    ax.plot(s["fund size $"], s["net %"], color=c, ls=ls, marker="o", ms=5, label=f"{per}, Y = {Y}")
ax.axhline(0, color="#52514e", lw=0.8)
ax.set(xscale="log", xlabel="fund size ($ in each side)", ylabel="net return (% per month)",
       title="Large-cap ANN after spreads and price impact")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
""")
code("""
# Slide figure (slide 13, capacity): same data as above, drawn for the presentation and saved to slide_figures/
_f = ROOT / "scripts" / "fig_capacity.py"
with plt.rc_context():
    exec(open(_f).read(), {"__file__": str(_f), "__name__": "__main__"})
    plt.show()
""")
disc("8.2")
md("""
### 8.3 Can the reversal fraction be identified with longer horizons?

In the paper's model, long-term reversal works only at lags 13-120, but seasonal reversal is a permanent feature of
each stock's expected returns, so it should depress other-month slopes at *every* horizon. The paper's 20 moments
stop at 10 years, exactly where the two overlap. We extend the moments to 20 years (41 moments: return variance,
annual slopes for years 1-20, other-month slopes for years 2-20, and Eq. 13), weight them by precision, and profile
J(φ) as in 5b. **Variant A** is the paper's model. **Variant B** lets long-term reversal extend to lag 240, to check
whether identification depends on the 10-year cut-off.
""")
code("""
dI = pd.read_parquet(RF / "ident_data_moments.parquet")
rI = pd.read_parquet(RF / "ident_runs.parquet").sort_values(["variant", "phi"])
yrs = np.arange(2, 21)
na = [f"nonannual_{j}" for j in range(1, 20)]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].errorbar(yrs, dI.loc[na, "data"], yerr=1.96 * dI.loc[na, "se"], fmt="o", color="#52514e", ms=4, lw=1,
               capsize=2, label="data (±95%)")
for phi, c in [(0.0, C["orange"]), (0.5, C["aqua"]), (1.0, C["blue"])]:
    row = rI[(rI.variant == "A") & (rI.phi == phi)].iloc[0]
    ax[0].plot(yrs, [row[f"m_{n}"] for n in na], color=c, lw=2, label=f"model, phi = {phi}")
ax[0].axhline(0, color="#52514e", lw=0.8)
ax[0].axvspan(10.5, 20.5, color=C["grey"], alpha=0.12, lw=0)
ax[0].text(11, ax[0].get_ylim()[0] * 0.92, "beyond the paper's moments", fontsize=8, color="#52514e")
ax[0].set(xlabel="year of the other-month average", ylabel="Fama-MacBeth slope",
          title="Other-month slopes by horizon (variant A)", xticks=[2, 5, 10, 15, 20])
ax[0].legend(fontsize=8, loc="lower right")
for v, c in [("A", C["blue"]), ("B", C["orange"])]:
    s = rI[rI.variant == v].set_index("phi").J
    ax[1].plot(s.index, s - s.min(), marker="o", color=c, label=f"variant {v}")
ax[1].axhline(3.84, color=C["grey"], ls="--", lw=1)
ax[1].text(0.02, 3.95, "95% cut-off (3.84)", fontsize=8, color="#52514e")
ax[1].set(xlabel="phi (fraction of seasonality that reverses)", ylabel="J(phi) - min J", ylim=(-0.2, 4.5),
          title="Profile of the fit with 41 moments")
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
t = rI[["variant", "phi", "J", "sigma_mu", "dbar", "gamma", "sigma_xi"]].copy()
t["J - min J"] = t.J - t.groupby("variant").J.transform("min")
t["sim other-month slope, yrs 11-20"] = [np.mean([r[f"m_nonannual_{j}"] for j in range(10, 20)]) for _, r in rI.iterrows()]
print(f"Data: other-month slope averaged over years 11-20 = {dI.loc[na[9:], 'data'].mean():.4f}")
t.round(4)
""")
disc("8.3")
md("### 8.4 Summary of the follow-ups")
disc("8.4")

# =====================================================================
md("""
## 9. Follow-ups, round 2 (`scripts/fu_more.py`)

- **9.1** (from 8.2) Large-cap seasonality strengthened after 2017, after publication. Does that come from index-event
  months (June Russell reconstitution, quarter-end rebalances), i.e. predictable passive flows? And was the 2025 loss
  broad or concentrated?
- **9.2** (from Ext. 6) Why do the spread sorts show seasonality twice as strong in high-spread stocks when the
  Fama-MacBeth interactions don't?
- **9.3** (from Ext. 4) Are the negative other-month coefficients in Fig. 5 an earnings-announcement premium reversing?
""")
md("""
### 9.1 Large-cap seasonality by calendar month, and 2025

Large-cap ANN gross returns (% per month) by calendar month, the joint test that all 12 calendar-month means are equal,
and dummies for June and the other quarter-end months. Then the Fama-MacBeth same-month slope (x100) among stocks above
the NYSE median, by calendar month.
""")
code("""
a1 = pd.read_parquet(RF / "more_A1_calendar.parquet")
print("Large-cap ANN by calendar month: tests")
display(pd.read_parquet(RF / "more_A1_tests.parquet").round(2).set_index("period"))
a2 = pd.read_parquet(RF / "more_A2_fm_calendar.parquet")
a2["cell"] = [f"{c:.2f} ({t:.2f})" for c, t in zip(a2["same slope"], a2.t)]
order = [str(c) for c in range(1, 13)] + ["all", "ex Mar/Jun/Sep/Dec"]
print("Same-month Fama-MacBeth slope (x100, t), stocks above the NYSE median, by calendar month")
display(a2.pivot(index="cal", columns="period", values="cell").reindex(order))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
mn = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
for i, (per, c) in enumerate([("1963-2002", C["grey"]), ("2003-2016", C["aqua"]), ("2017-2024", C["blue"])]):
    s = a1[a1.period == per].sort_values("cal")
    ax[0].bar(np.arange(12) + (i - 1) * 0.27, s["mean %"], width=0.27, color=c, label=per)
    s2 = a2[(a2.period == per) & a2.cal.isin([str(k) for k in range(1, 13)])].assign(k=lambda d: d.cal.astype(int)).sort_values("k")
    ax[1].bar(np.arange(12) + (i - 1) * 0.27, s2["same slope"], width=0.27, color=c, label=per)
for a_, t_ in zip(ax, ["Large-cap ANN gross return (% per month)", "Same-month FM slope, large stocks (x100)"]):
    a_.axhline(0, color="#52514e", lw=0.8); a_.set_xticks(range(12), mn); a_.set_title(t_)
    for q in (2, 5, 8, 11):
        a_.axvspan(q - 0.45, q + 0.45, color=C["orange"], alpha=0.08, lw=0)
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
print("Shaded: quarter-end months (Mar, Jun, Sep, Dec)")
""")
code("""
s25 = pd.read_parquet(RF / "more_A3_2025_summary.parquet")
print("2025 large-cap ANN loss")
display(s25.round(3))
m25 = pd.read_parquet(RF / "more_A3_2025_months.parquet")
display(m25.T.round(2))
print("Contribution by sector (% of the long-short return; BH = long side, BL = short side)")
display(pd.read_parquet(RF / "more_A3_2025_sectors.parquet").round(2))
print("Ten worst stock contributions")
display(pd.read_parquet(RF / "more_A3_2025_stocks.parquet").head(10).round(2))
""")
disc("9.1")
md("""
### 9.2 Spread sorts vs Fama-MacBeth slopes

Within each spread quintile: the spread in the signal (same - other) between its top and bottom quintile, the Q5-Q1
return (equal- and value-weighted), and Fama-MacBeth slopes of returns on the signal: raw, with Table 1 controls, and
per one standard deviation of the signal within the quintile. Q5-Q1 return ≈ slope × signal spread.
""")
code("""
b = pd.read_parquet(RF / "more_B_spread_puzzle.parquet")
display(b.round(2).set_index(["period", "spread quintile"]))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for per, c in [("1980-2016", C["grey"]), ("2003-2024", C["blue"])]:
    s = b[(b.period == per) & (b["spread quintile"] != "5 - 1")]
    x = s["spread quintile"].astype(int)
    ax[0].plot(x, s["signal Q5-Q1 (pp)"], marker="o", color=c, label=per)
    ax[1].plot(x, s["slope raw signal"], marker="o", color=c, label=per)
    ax[2].plot(x, s["EW Q5-Q1 %"], marker="o", color=c, label=per)
for a_, t_ in zip(ax, ["Signal spread, Q5-Q1 (pp)", "Slope per unit of signal (x100)", "Q5-Q1 return (% per month, EW)"]):
    a_.set(title=t_, xlabel="spread quintile (1 = tightest)", xticks=range(1, 6))
ax[0].legend(fontsize=8); plt.tight_layout(); plt.show()
""")
disc("9.2")
md("""
### 9.3 Fig. 5 and earnings announcements

If announcement-month premiums reverse in later months, two things should show up. (1) In expected announcement months,
the calendar months 3, 6 and 9 months away (the stock's other announcement months) should carry especially negative
coefficients. (2) The other-month signal built only from the stock's past announcement months should predict more
strongly than the one built from its other months.
""")
code("""
c1 = pd.read_parquet(RF / "more_C1_quarterly.parquet")
print("Fig. 5 coefficients (x100): average of +3/+6/+9 vs the other eight lags")
display(c1.round(2).set_index(["predicted month", "sample"]))
c2 = pd.read_parquet(RF / "more_C2_other_split.parquet")
print("Other-month signal split into past announcement months and past non-announcement months (slopes x100)")
display(c2.round(2))
""")
disc("9.3")
md("### 9.4 Summary of round 2")
disc("9.4")

# =====================================================================
md("""
## 10. Could it be risk? (`scripts/fu_risk.py`)

The extensions so far rule out risk stories tied to firm calendar events. Two broader risk channels remain:
- **10.1 Bad times.** A risk premium should be earned in good times and lost when investors are hurt most:
  recessions, market crashes, high-volatility periods.
- **10.2 Common seasonal risk.** If some priced risk is seasonal at the industry or factor level, the common part
  of seasonality should add to average returns rather than reverse. We split each stock's signals into an industry
  component (its Fama-French 48 industry's return relative to the market) and a stock-specific component, and run
  the paper's tests on the 48 industry portfolios and on the Fama-French factors themselves.
- **10.3 Calendar-month betas.** The paper's "contrived" case: a stock's market risk differs by calendar month.
  We estimate seasonal betas from daily returns and add them to Table 1 (`scripts/fu_seasonal_beta.py`).

External data: NBER recession dates and the VIX from FRED; Ken French's SIC-to-industry mapping.
""")
md("""
### 10.1 Do the factors lose money in bad times?

Mean factor returns (% per month) in each state vs other months, with Newey-West t-statistics on the difference;
then CAPM alphas and separate betas in up and down markets.
""")
code("""
r1 = pd.read_parquet(RF / "risk_R1_states.parquet")
r1["cell"] = [f"{a:.2f} vs {b:.2f} (t {t:.2f})" for a, b, t in zip(r1["mean in state %"], r1["mean otherwise %"], r1["t diff"])]
print("Mean return in state vs otherwise, % per month (t-statistic of the difference)")
display(r1.pivot(index="state", columns="factor", values="cell")[["ANN", "NANN", "AMN", "large-cap ANN", "MKT"]])
print("CAPM alphas and up/down-market betas, 1963-2025")
display(pd.read_parquet(RF / "risk_R2_betas.parquet").round(2).set_index("factor"))
y = pd.read_parquet(RF / "risk_R4_years.parquet")
print("Calendar-year returns (sum of monthly %), the eight worst market years plus 2025")
display(y.loc[list(y.MKT.nsmallest(8).index) + [2025]].round(1))
from scipy import stats
yy = y.loc[1963:2024]
worst = yy.MKT.nsmallest(8).index
rows = {}
for k in ["ANN", "NANN", "AMN", "large-cap ANN"]:
    w_, o_ = yy.loc[worst, k], yy.drop(worst)[k]
    tt = stats.ttest_ind(w_, o_, equal_var=False)
    rb = sm.OLS(yy[k], sm.add_constant(yy.MKT)).fit()
    rows[k] = {"8 worst market years %": w_.mean(), "other years %": o_.mean(), "Welch t": tt.statistic,
               "p": tt.pvalue, "annual market beta": rb.params["MKT"], "t beta": rb.tvalues["MKT"],
               "annual alpha %": rb.params["const"]}
print("Annual horizon, 1963-2024 (2025 excluded): worst 8 market years vs the rest, and annual market betas")
display(pd.DataFrame(rows).T.round(2))
fig, ax = plt.subplots(figsize=(9, 3.4))
st = ["recession", "market down", "worst 10% market months", "high VIX (top 20%, 1990-2025)"]
for i, (k, c) in enumerate(zip(["ANN", "NANN", "AMN", "large-cap ANN"], [C["blue"], C["orange"], C["aqua"], C["grey"]])):
    s = r1[r1.factor == k].set_index("state").reindex(st)
    ax.bar(np.arange(4) + (i - 1.5) * 0.2, s["difference"], width=0.2, color=c, label=k)
ax.axhline(0, color="#52514e", lw=0.8)
ax.set_xticks(range(4), ["recession", "market down", "worst 10%\\nmarket months", "high VIX"])
ax.set(ylabel="state minus other months (%)", title="Factor returns in bad times relative to other months")
ax.legend(fontsize=8, ncol=4); plt.tight_layout(); plt.show()
""")
disc("10.1")
md("""
### 10.2 Industry vs stock-specific seasonality

Each stock's demeaned return is split into its industry's return relative to the cross-sectional mean (industry
component) and the remainder (stock-specific). Same- and other-month averages of each are built over the stock's own
months, so the two parts add up to the paper's signals. Slopes x100; "effect of 1 sd" is the slope times the
cross-sectional standard deviation of the signal, in basis points per month, so the components can be compared.
Then the paper's Table 1 on the 48 industry portfolios, and a pooled test on the Fama-French factors.
""")
code("""
i1 = pd.read_parquet(RF / "risk_I1_decomposition.parquet").reset_index()
i1 = i1[i1["var"].isin(["same", "other", "same_ind", "same_adj", "other_ind", "other_adj"])]
i1["cell"] = [f"{c:.2f} ({t:.2f}) [{e:.0f}bp]" for c, t, e in zip(i1.coef, i1.t, i1["effect of 1 sd (bp/month)"])]
print("Fama-MacBeth slopes x100 (t) [effect of a 1-sd signal, bp/month]")
display(i1.pivot_table(index=["period", "sample"], columns="var", values="cell", aggfunc="first")
        [["same", "other", "same_ind", "same_adj", "other_ind", "other_adj"]].fillna(""))
i2 = pd.read_parquet(RF / "risk_I2_industries.parquet").reset_index()
i2 = i2[i2["var"].isin(["same", "other"])]
i2["cell"] = [f"{c:.2f} ({t:.2f})" for c, t in zip(i2.coef, i2.t)]
print("Table 1 on the 48 industry portfolios (slopes x100, t)")
display(i2.pivot_table(index=["period", "spec"], columns="var", values="cell", aggfunc="first")[["same", "other"]])
print("Fama-French factors (MKTRF, SMB, HML, RMW, CMA, UMD): own same- and other-month averages, pooled with factor fixed effects")
display(pd.read_parquet(RF / "risk_I3_ff_factors.parquet").round(3).set_index("period"))
d = pd.read_parquet(RF / "risk_I1_decomposition.parquet").reset_index()
d = d[(d.period == "1963-2016") & (d.spec == "industry + stock-specific")]
fig, ax = plt.subplots(figsize=(7.5, 3.3))
for i, (smp, c) in enumerate([("all stocks", C["blue"]), ("all-but-microcaps", C["aqua"])]):
    s = d[d["sample"] == smp].set_index("var").reindex(["same_ind", "same_adj", "other_ind", "other_adj"])
    ax.bar(np.arange(4) + (i - 0.5) * 0.35, s["effect of 1 sd (bp/month)"], width=0.35, color=c, label=smp)
ax.axhline(0, color="#52514e", lw=0.8)
ax.set_xticks(range(4), ["same: industry", "same: stock-specific", "other: industry", "other: stock-specific"])
ax.set(ylabel="bp per month per 1 sd", title="Seasonality and reversal by component, 1963-2016")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
""")
disc("10.2")
md("""
### 10.3 Calendar-month betas: the "contrived" risk story, tested directly

If a stock's market beta is higher in some calendar months, it should earn more in those months, which would look
like seasonality. For each stock we estimate its market beta from daily returns on days in the same calendar month
(lags 12, 24, ..., 240; at least 5 such months) and in the other months (lags 13-240), using a Dimson regression with
one lagged market return. Daily returns start in 1980, so the tests run from 1985. **Step 1:** do seasonal betas
persist? **Step 2:** do they absorb the seasonality signals in Table 1, alone or multiplied by each calendar month's
historical market premium? **Step 3:** how much return could they explain at most?
""")
code("""
s1 = pd.read_parquet(RF / "sbeta_step1.parquet")
print("Step 1: Fama-MacBeth of realized monthly beta, and of the same-month return signal, on the seasonal betas")
with pd.option_context("display.float_format", "{:.3f}".format):
    display(s1)
s2 = pd.read_parquet(RF / "sbeta_step2.parquet").reset_index()
s2 = s2[s2["var"].isin(["same", "other", "beta_same", "beta_other", "prem_same", "prem_other"])]
s2["cell"] = [f"{c:.2f} ({t:.2f})" for c, t in zip(s2.coef, s2.t)]
print("Step 2: Table 1 with seasonal betas (slopes x100, t); same sample in every column")
display(s2.pivot_table(index=["period", "sample", "spec"], columns="var", values="cell", aggfunc="first")
        [["same", "other", "beta_same", "beta_other", "prem_same", "prem_other"]].fillna(""))
print("Step 3: the most seasonal market betas could explain")
display(pd.read_parquet(RF / "sbeta_step3.parquet").round(3))
""")
disc("10.3")
md("### 10.4 Summary: what remains of the risk explanation")
disc("10.4")

# =====================================================================
md("""
## 11. Does mispricing's own prediction hold? Sentiment and the short leg (`scripts/fu_sentiment.py`)

Section 10's tests all reject risk explanations, which supports mispricing only by elimination. Stambaugh, Yu and
Yuan (2012) give mispricing a prediction of its own: anomaly profits should be **larger after high investor
sentiment**, and the extra profit should come from the **short leg**, because overpricing is harder to correct than
underpricing when shorting is costly. A risk premium has no reason to depend on lagged sentiment.

Sentiment is the Baker-Wurgler index at the end of the previous month (orthogonalized to macro conditions; the raw
index as a robustness check), 1965-2025. Long and short legs come from the 2x3 portfolios (excess of the T-bill).
High-sentiment months are those where lagged sentiment is above its sample median. FF3 alphas control for the
market, size and value, so the market's own lower returns after high sentiment don't contaminate the legs.
""")
code("""
h = pd.read_parquet(RF / "sent_S1_highlow.parquet")
h["raw"] = [f"{a:.2f} vs {b:.2f} (t {t:.2f})" for a, b, t in zip(h["high sentiment %"], h["low sentiment %"], h.t)]
h["FF3 alpha"] = [f"{a:.2f} vs {b:.2f} (t {t:.2f})" for a, b, t in zip(h["FF3 alpha high"], h["FF3 alpha low"], h["t alpha"])]
order = ["ANN", "NANN", "AMN", "large-cap ANN"]
for per in ["1965-2016", "1965-2025"]:
    print(f"{per}: high- vs low-sentiment months, % per month (t of the difference)")
    t_ = h[h.period == per].set_index(["factor", "leg"])[["raw", "FF3 alpha"]]
    display(t_.reindex(pd.MultiIndex.from_product([order, ["long", "short", "long-short"]])))
sl = pd.read_parquet(RF / "sent_S2_slopes.parquet")
sl["raw"] = [f"{b:.3f} ({t:.2f})" for b, t in zip(sl.b, sl["t b"])]
sl["FF3 controls"] = [f"{b:.3f} ({t:.2f})" for b, t in zip(sl["b (FF3 controls)"], sl["t b (FF3)"])]
print("Slope on lagged sentiment (% per month per unit of sentiment), Newey-West t")
display(sl.pivot_table(index=["factor", "leg"], columns=["period", "index"], values=["raw", "FF3 controls"], aggfunc="first")
        .reindex(pd.MultiIndex.from_product([order, ["long", "short", "long-short"]])))
fig, ax = plt.subplots(figsize=(8.5, 3.4))
x = h[h.period == "1965-2025"].set_index(["factor", "leg"])
for i, (leg, c) in enumerate([("long", C["blue"]), ("short", C["orange"]), ("long-short", C["grey"])]):
    ax.bar(np.arange(4) + (i - 1) * 0.27, [x.loc[(k, leg), "alpha high - low"] for k in order], width=0.27, color=c, label=leg)
ax.axhline(0, color="#52514e", lw=0.8)
ax.set_xticks(range(4), order)
ax.set(ylabel="FF3 alpha, high minus low sentiment (%)", title="Mispricing predicts: long-short up, short leg down (1965-2025)")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
""")
disc("11")

# =====================================================================
md("""
## 12. Do seasonal business patterns drive it? (`scripts/compustat_sales.py`, `scripts/fu_sales_season.py`)

A candidate source of the two-sided error is investors misreading a firm's predictable seasonal sales pattern every
year (Chang, Hartzmark, Solomon and Soltes 2017 find that firms earn higher returns when they announce a historically
large quarter). If that drives return seasonality, seasonality should be **stronger in firms with more seasonal sales**,
and a stock's strong months should line up with its **high-sales season** or the month its **high-sales quarter is
announced**.

From Compustat quarterly sales, each fiscal quarter's share of annual sales, averaged over up to the past 20 known
fiscal years (at least 3). *Strength* is the standard deviation of the four shares (median 0.017; the top third has
about 0.035). *In season* = the three months of the firm's highest-share quarter (25% of stock-months). *High-quarter
announcement* = the month that quarter is announced (8%). Everything is known by the end of the previous month.
Fama-MacBeth with Table 1 controls, 1975-2024, slopes x100.
""")
code("""
def ct2(T, keep, idx):
    T = T.reset_index()
    T = T[T["var"].isin(keep)]
    T["cell"] = [f"{c:.2f} ({t:.2f})" for c, t in zip(T.coef, T.t)]
    return T.pivot_table(index=idx, columns="var", values="cell", aggfunc="first")[[k for k in keep if k in set(T["var"])]].fillna("")
t1 = pd.read_parquet(RF / "sales_T1.parquet")
print("T1: seasonality x sales seasonality (strength z-scored each month)")
display(ct2(t1, ["same", "other", "strength_z", "same_x_str", "other_x_str"], ["period", "sample", "spec"]))
print("Conditional sort: same - other Q5-Q1 (% per month, EW) within terciles of sales seasonality")
display(pd.read_parquet(RF / "sales_sorts.parquet").round(3).set_index(["period", "sales seasonality tercile"]))
print("T2: is the past same-month return (the signal, % per month) higher in these months?")
display(ct2(pd.read_parquet(RF / "sales_T2.parquet"), ["in_season", "ann_high", "exp_ea"], ["period", "sample"]))
print("T3: level effects, and whether they absorb the seasonality signals")
display(ct2(pd.read_parquet(RF / "sales_T3.parquet"), ["in_season", "ann_high", "exp_ea", "same", "other"], ["period", "sample", "spec"]))
print("T4: are the signals stronger in high-sales months or high-quarter announcement months?")
display(ct2(pd.read_parquet(RF / "sales_T4.parquet"), ["same", "other", "same_x_in_season", "other_x_in_season",
                                                       "same_x_ann_high", "other_x_ann_high"], ["period", "sample"]))
""")
disc("12")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB.parent)}})
nbf.write(nb, NB)
print(f"wrote and executed {NB}")
