"""Markdown discussion text for notebooks/extensions.ipynb, keyed by section.

Written after looking at the executed results; update when results change.
"""
DISC = {}

DISC["0.1"] = """
All three claims hold, with one caveat.
- **Adjusted prices are split-only.** Unadjusted / adjusted is exactly 4.0 before AAPL's 4-for-1 split
  and 1.0 after, with no step at the 2020-08-07 ex-dividend date. Total returns therefore need dividends
  added back. We use CRSP's RET for returns anyway; Massive prices are not used in the analysis.
- **Tick-level quotes start on 2003-09-10, to the day.** Nothing on 09-09; the first AAPL quote is a 05:00 ET
  pre-market quote on 09-10. Daily bars also start on 2003-09-10.
- **Dividends** come with ex, record and pay dates, amount and frequency from mid-2003, but declaration
  dates are missing before 2012 (see 0.2).
- Everything we need is in the subscription except Benzinga earnings (403), which no extension uses.
"""

DISC["0.2"] = """
- **When the two sources overlap, they agree.** 99% of matched Massive dividends appear in CRSP with the
  same PERMNO and ex-date, and 98% have the same amount.
- **Massive is less complete in the early years.** It has 88-92% of CRSP's common-stock dividends in
  2004-2012, rising to 99% by 2023.
- **Declaration dates are missing in Massive before 2012**; CRSP has them for 83-100% of dividends in every year.
- **A practical quirk:** Massive files a company's past dividends under its *current* ticker
  (e.g. Energy West's 2006-2008 dividends sit under EGAS). The matcher handles this.
- About a quarter of Massive's dividend records have no CRSP match. These are mostly securities outside
  CRSP's universe: OTC foreign shares, preferreds and funds.

**Decision:** CRSP's distributions file is the dividend source for Extension 1; Massive serves as an
independent check.
"""

DISC["0.3"] = """
- **Nasdaq:** Massive's closing NBBO spread equals CRSP's closing spread exactly in every year
  (median ratio 1.00; the orange points sit on the 45-degree line).
- **NYSE and AMEX:** most points are also on the line, but there is scatter in both directions. The
  median ratio is 1.00 in 2012, 2016 and 2024, but 1.20 in 2004, 0.65 in 2008 and 1.27 in 2020.
  CRSP's NYSE closing quote likely comes from the primary exchange rather than the consolidated NBBO,
  and Massive's NYSE quote data is thin in 2004. Each cell holds only 10-20 stocks, so the
  year-by-year ratios are noisy.
- **Spreads have the expected structure:** they fall sharply with size (bottom NYSE quintile 0.3-1.4%,
  top quintile 0.02-0.15%), spike in December 2008, and are lowest in 2024.

**Decision for Extension 2:** CRSP closing spreads are the main cost measure. They cover every stock
and every day from 2003 to 2024 at no API cost, and track Massive with a correlation of 0.99. Massive
is better used for what CRSP lacks: effective spreads from trades and quotes on a subsample.
"""

DISC["0.4"] = """
**Both replications match the paper closely.**
- **Factors (Table 7):** our ANN, NANN and AMN earn 0.61%, 0.44% and 0.67% a month over 1963-2016,
  against 0.61%, 0.45% and 0.67% in the paper, with t-values within 0.05 of theirs. Matching required
  at least five years of same-month history; with only one year, ANN falls to 0.54%.
- **Fama-MacBeth (Table 1):** every slope is within about one standard error of the paper's. The same-month
  slope is 4.43 (t = 7.77) vs 4.67 (8.17), and the other-month slope is -18.10 (-6.63) vs -18.51 (-6.57).
  The largest gap is the other-month slope for all-but-microcaps (-15.21 vs -12.84). The paper also
  includes the Davis, Fama & French (2000) book data before Compustat, which we don't have.

**After the paper's sample, the factors weaken.** Over 2017-2024, ANN earns 0.38% a month (t = 1.81) and
AMN 0.21% (t = 1.17), and NANN is *negative* at -0.37% (t = -1.26). The cumulative-return chart shows
NANN falling from about 2017. 2025 was a bad year for all three (ANN -1.00%, NANN -0.71%, AMN -0.96% a month),
so including it lowers the 2017-2025 averages to 0.23%, -0.41% and 0.08%. Eight or nine years is a short window,
but this is what Extension 3 (publication effect) will test formally.
"""

DISC["1.1"] = """
**Seasonality is stronger among dividend payers, but not in their dividend months.**
- Over 1963-2016 the same-month slope is 7.47 (t = 10.17) for payers and 3.91 (t = 4.84) for non-payers.
  This is the direction the dividend hypothesis predicts.
- But *within* payers, seasonality is weaker in expected dividend months (6.04) than in other months (8.31).
  If dividend flows were the source of seasonality, it should be concentrated in the months when the
  dividends arrive. It isn't.
- A likely reason payers show stronger slopes regardless: payers are larger, older and less volatile, so
  their past average returns are less noisy estimates of their seasonal expected returns. Less noise in a
  regressor means less attenuation of its slope.

**Seasonal reversal does not depend on paying dividends, at least before 2004.**
- Non-payers show as much reversal as payers over 1963-2016 (-18.93 vs -15.84), so dividends cannot be
  the main source of the reversal.
- Within payers, reversal is somewhat stronger in expected dividend months (-18.21 vs -14.17).
- **2004-2024 looks different.** Reversal among non-payers has disappeared (-2.19, t = -0.58), and what remains
  is concentrated in payers' expected dividend months (-18.51, t = -2.61, vs -5.24, t = -0.77 in their
  other months). In the recent period, the surviving seasonal reversal is mostly a dividend-month phenomenon.
  This is a small subsample (531 stocks a month, 21 years), so it is suggestive rather than conclusive.
"""

DISC["1.2"] = """
**Seasonality is not a mechanical dividend effect.** Removing the dividend from past returns barely
changes the same-month slope: 4.43 with total returns, 4.30 with price returns, and 4.01 with dividend
months dropped (all t > 7.5). For payers alone it goes from 7.47 to 6.97 to 6.29. Using price returns
as the dependent variable as well even raises it (4.99). A stock that paid in March every year does
not look seasonal merely because March returns include the dividend.

**Part of the seasonal reversal among payers is tied to dividends.** The other-month slope for payers
shrinks from -15.84 to -11.89 with price-return signals (25% smaller) and to -9.43 with dividend months
dropped (40% smaller). In the full sample the reductions are smaller (13-16%).

Two caveats on the "dropped" version:
- Removing months leaves fewer observations in each average, so the signal is noisier and its slope is
  attenuated mechanically. The price-return version doesn't drop any months, so its 25% reduction is the
  cleaner estimate.
- Both versions remain significant (t = -3.2 and -4.0), so dividends account for part of the payers'
  reversal, not all of it.

In 2004-2024 the other-month slopes are insignificant in every version, consistent with 1.1.
"""

DISC["1.3"] = """
**The dividend-yield interactions point in opposite directions for the two signals.**
- **same × DY = +0.83 (t = 3.44):** seasonality is stronger for high-yield stocks. A stock with a 4%
  yield has a same-month slope about 3.3 higher than a non-payer's. This supports the hypothesis.
- **other × DY = +2.56 (t = 2.34):** the other-month slope is *less negative* for high-yield stocks, so
  seasonal reversal is *weaker* where dividend flows are largest. This contradicts a story in which
  dividend-driven price pressure produces the reversal.

**Expected dividend months add a level effect, not stronger signals.** The dummy itself earns
0.23% a month (t = 4.41). That is Hartzmark and Solomon's (2013) dividend-month premium, replicated.
But its interactions with the signals are insignificant (1.48, t = 1.57; 4.25, t = 1.12): seasonality
and reversal are not stronger in dividend months.

In 2004-2024 none of the interactions are significant at 5%. The other-month × expected-dividend
interaction is -13.33 (t = -1.78), in line with the recent dividend-month concentration of the reversal in 1.1.
"""

DISC["1.4"] = """
**Dividend months earn a premium, and it is not reversed in the following months.**
- Every dividend month in the window earns a significant premium: +0.47% (t = 4.75) in month 0 and
  +0.33% to +0.45% in months -6, -3, +3 and +6 (t = 3.4-4.7).
- The months in between are indistinguishable from zero. Month +1 is -0.06% (t = -0.63), and no
  non-dividend month has |t| above 1.5.

So at the monthly horizon, the dividend-month premium is **not paid back** in the next one or two months.
That is a problem for the simplest version of the price-pressure story, in which dividend months should be
followed by low returns.

The premium also explains part of the seasonality: quarterly payers' dividends recur in the same
calendar months each year, so a same-month signal partly picks up the premium. But 1.2 shows seasonality
survives when dividend months are removed, so the premium is only a small part of it.
"""

DISC["1.5"] = """
**This is the test of whether dividend flows matter beyond the mechanical ex-dividend drop.** Because these are *total* returns, the mechanical
ex-day price drop is already offset by the dividend. Anything left is beyond the mechanical adjustment.
The daily data show a small, temporary price-pressure cycle, strongest where dividend flows are largest:

- **Before the ex-date (dividend-seeking buying).** High-yield stocks earn +0.24% in the five days
  before the ex-date (t = 9.3); low- and mid-yield stocks earn about zero. The run-up survives removing
  events with a dividend announcement in the window (+0.21%, t = 7.0), so it is not announcement news.
  Concentration in high-yield stocks is what dividend-capture demand predicts.
- **On the ex-date.** Total returns are +0.10% (t = 11.0): prices fall by *less* than the dividend.
  This is the well-known ex-day anomaly (tax-motivated trading and price discreteness). It is largest
  for mid- and high-yield stocks.
- **Around the pay date (reinvestment).** High-yield stocks earn +0.08% in the pay-date window
  (t = 2.2), and the pay-date chart peaks on the pay date itself. This one is fragile: it falls to
  +0.02% (t = 0.4) in the announcement-free sample.
- **Afterwards (reversal).** High-yield stocks lose -0.10% between ex-date and pay date (t = -2.75) and
  -0.15% from a week after payment to day 60 (t = -2.29). Across all events, the CAR peaks around +0.3%
  near the pay date and falls back to about +0.05% by day 45, so the gain is almost fully reversed
  within the quarter.

**Caveats.**
- Magnitudes are small: the high-yield cycle is about +0.5% up and -0.3% to -0.4% back per event.
  That is well below round-trip trading costs for most stocks, so it isn't an easy arbitrage.
- The ex-day return is measured at the close and partly reflects bid-ask bounce and tick size.
- In the announcement-free sample, the late reversal for high-yield stocks disappears (-0.004%), and only the
  ex-to-pay reversal remains (-0.13%, t = -2.6). The reversal is real but concentrated in the weeks
  right after the ex-date.
- The benchmark only covers stocks with at least five years of history; younger payers are excluded.

**Reconciling with 1.4:** the daily run-up and reversal mostly happen *within* the dividend month (the
ex-date and pay date are a median 12 trading days apart). At monthly frequency, the cycle shows up as part
of the dividend-month premium, not as low returns in the following months.
"""

DISC["1.8"] = """
**Dividends produce a real but small price-pressure cycle. They explain little of the paper's seasonalities.**

Evidence *for* dividend price pressure:
- Daily total returns rise before ex-dates in high-yield stocks (+0.24%) and largely reverse within weeks.
  This is non-fundamental and temporary, as the flow story predicts, and goes beyond the mechanical
  ex-day adjustment (1.5).
- Payers show stronger seasonality, and seasonality rises with dividend yield (1.1, 1.3).
- Dividends account for about a quarter of the seasonal reversal among payers (1.2). In 2004-2024 the
  remaining reversal is concentrated in payers' dividend months (1.1).

Evidence *against* dividends as the main source:
- Seasonality survives removing dividends from the signals almost unchanged (1.2), and within payers it is
  weaker in dividend months, not stronger (1.1).
- Before 2004, non-payers show as much seasonal reversal as payers (1.1).
- Reversal is weaker, not stronger, for high-yield stocks (1.3).
- At the monthly horizon, the dividend-month premium is not reversed in the following months (1.4).
- Flow-window returns are **not** given back in the stock's other months (1.7). They reverse less than
  ordinary returns of the same length. The price-pressure cycle is completed within the dividend month,
  so it cannot be what produces the seasonal reversal.

**For the risk-vs-mispricing question:** the dividend cycle is a mispricing-type mechanism (predictable,
temporary, non-fundamental), but it is too small and too narrowly located to be the main driver of
seasonalities. Dividends are one contributor, especially to the reversal among payers in recent years.
The bulk of the paper's effects come from elsewhere.
"""

DISC["2.1"] = """
**Spreads were measured directly from 2003 and had to be estimated before.**
- **2003-2024 (measured).** CRSP closing quotes and the Massive-adjusted effective spreads agree closely, and
  they are small: a median half-spread of about 0.03% for the largest stocks and about 0.4% for the smallest.
  Effective spreads have fallen relative to quoted ones, from roughly 1.0 in 2004 to 0.63 in 2024. More
  trades now execute inside the quote.
- **Daily-price estimators are far too high for liquid stocks.** In 2003-2009, Gibbs puts the largest NYSE
  stocks at 0.18% and raw CS at 0.27%, 6-9 times the measured 0.03%. Both read normal daily volatility as
  part of the spread.
- **Before 2003, every option is imperfect.** CRSP's NYSE closing quotes are the widest of all (2.1% for the
  smallest quintile, 0.39% for the largest), because they include wide after-close quotes. Gibbs sits in
  between and is the standard published source, so it is our main pre-2003 measure. It probably still
  overstates large-cap spreads, so **pre-2003 costs are conservative**.

**What ANN actually pays.** The chart shows the average half-spread on ANN's trades, weighted by trade size.
It is 0.3-0.7% before 2003 and drops sharply with decimal pricing (2001) to about 0.04% by the 2010s,
apart from a spike in 2008-2009.
"""

DISC["2.2"] = """
**Turnover is very high for ANN and AMN.** ANN trades about 3.0 per month, out of a maximum of 4, so roughly
75% of each side is replaced every month. That is built into the signal: each month the strategy ranks stocks
on their history in a *different* calendar month, so the portfolio reshuffles almost entirely. NANN is
much slower (1.15), because the other-month average changes little from one month to the next.

**Break-even half-spreads** (the cost at which net returns are zero), over the paper's 1963-2016 sample:
- ANN 0.20% and AMN 0.22%: a round trip costing more than about 0.4% erases the premium.
- NANN 0.38%, higher thanks to its lower turnover.
- Over 2003-2024, with measured spreads, break-even is lower because the premium shrank: ANN 0.12%, AMN 0.11%.
  The half-spreads actually paid were only 0.07% and 0.06%, which is why a little is left after costs.

**1963-2002 (Gibbs costs): not exploitable.** ANN's trades cost 1.46% a month against a 0.70% gross return,
for a net of -0.76% (t = -8.6). AMN is similar. Even if Gibbs overstates costs twofold, net returns would be
around zero. NANN is close to break-even (net -0.07%, t = -0.6).

**2003-2024 (measured costs): cheap to trade, but the premium had shrunk.** Costs fell to about 0.2% a month
for ANN and AMN. But gross returns also halved (ANN 0.36% vs 0.70% before 2003), so net returns are positive
but insignificant: ANN +0.17% (t = 1.59), AMN +0.12% (t = 1.22). NANN earns nothing before or after costs
in this period.

**Net alphas** (five Fama-French factors plus momentum) tell the same story: significantly negative before
2003, small and insignificant afterwards.

**Interpretation.** The seasonality premium was large when trading was expensive and shrank once trading
became cheap. That pattern fits a limits-to-arbitrage story: arbitrageurs could not profit from the anomaly
until costs fell, and when they could, it weakened. Extension 3 (publication effect) and Extension 6 (limits
to arbitrage) test this more directly.

**Caveats.** Only spreads are counted. Price impact and short-selling fees would lower net returns further,
especially for a large fund. The effective/quoted ratios come from a 300-stock sample.
"""

DISC["2.3"] = """
**Restricting to large caps is the only change that helps much.**
- **Large caps only** roughly halves costs (ANN: 0.08% vs 0.19% a month after 2003; 0.87% vs 1.46% before)
  while keeping the gross premium (ANN 0.42% after 2003). Large-cap ANN is the **only strategy with
  significantly positive net returns**: +0.34% a month (t = 2.35) and a net alpha of 0.29% (t = 2.16) in
  2003-2024. Before 2003 it is about break-even (-0.12%, t = -0.9; with a buffer, -0.06%).
- **Buffers barely help ANN.** Turnover falls only from 2.99 to 2.65, because the signal reshuffles every month
  whatever the cutoff rule. For NANN, whose signal is persistent, a buffer cuts turnover by 37% (1.16 to 0.73)
  and moves pre-2003 net returns from -0.07% to +0.04%. The best NANN version is large caps plus a buffer
  (+0.12% a month before 2003, t = 0.92), but it is not significant.
- **Blending with momentum or value** cuts turnover by 20-30% through netting, and before 2003 it raises the
  break-even half-spread (ANN + UMD: 0.40% vs 0.23%). It doesn't turn net returns positive, though, and after
  2003 it dilutes the premium, because our UMD and HML earned roughly zero then. Blend alphas are strongly
  negative only because the alpha regression controls for UMD and HML themselves; they aren't meaningful.

**Bottom line.** The cheapest way to harvest seasonality is to trade it in large caps only. Smarter rebalancing
rules don't overcome ANN's high turnover, which is built into how the signal works.
"""

DISC["2.4"] = """
**Is the anomaly economically exploitable?** Mostly no.

- **Break-even costs are low.** Over the paper's sample, ANN and AMN break even at a half-spread of about 0.20%
  (a round trip of about 0.4%), NANN at about 0.38%. Over 2003-2024 the break-even falls to 0.12% for ANN and
  0.11% for AMN, against about 0.07% actually paid. ANN's very high turnover (75% of each side replaced every month) is built into
  the signal and can't be avoided.
- **Before 2003, costs exceeded the premium.** Typical half-spreads of about 0.5% on the stocks traded put net
  returns well below zero, even allowing for Gibbs overstating costs. Only large-cap versions get close to
  break-even.
- **After 2003, trading became cheap but the premium shrank.** Measured costs are about 0.2% a month, but the
  gross premium halved, leaving net returns that are positive but insignificant. Large-cap ANN is the exception
  (+0.34% a month net, t = 2.35).
- **This pattern fits limits to arbitrage.** The anomaly was large when it was too expensive to exploit, and
  weakened once costs fell. That is consistent with mispricing that persists because it can't be arbitraged
  away. Extensions 3 and 6 test this directly.
"""

DISC["3.1"] = """
**The factors have weakened a lot, but most of the decline came *before* publication and coincided with a
general decline in anomalies.**

**Seasonality (ANN) and Heston & Sadka (2008).**
- ANN earned 0.70% a month over their sample period (1963-2002 in our data).
- It fell sharply in the next five years, *before* their paper was published: -0.58% (t = -3.90), to
  0.12% a month over 2003 to January 2008.
- After publication it partly recovered: the post-publication change is -0.34% (t = -2.03), leaving
  0.36% a month, about half the in-sample premium.
- The large-cap leg shows the same pattern even more strongly: -0.91% in the post-sample years (t = -4.43),
  then only a modest further change after publication (-0.24%, t = -1.03).

**Seasonal reversal (NANN, AMN) and this paper.**
- NANN collapsed in 2017 to mid-2020, after the paper's sample ended but before it appeared online:
  -0.84% a month, a change of -1.28% (t = -3.65). Since publication it has stayed slightly negative
  (-0.13% a month).
- AMN's post-publication change is -0.69% (t = -2.56), leaving essentially nothing (-0.02%).
- ANN is also near zero since July 2020 (0.02%, change -0.59%, t = -1.89).
- Controlling for the Fama-French five factors and momentum gives similar answers. NANN's post-publication
  alpha change is -0.51% (t = -2.35).

**Benchmarks fell just as much.** Momentum (UMD) dropped about 0.9% a month in the same post-2002 windows
(t = -1.89 and -2.39). Value (HML) fell -1.87% in 2017 to mid-2020 (t = -3.51), the "value winter". The
rolling chart shows ANN, AMN and UMD falling together from 2003. **The seasonality decline looks like part
of a broad decline in anomaly returns, not a reaction to these particular publications.**

**Large vs small caps.** McLean and Pontiff predict larger declines where arbitrage is cheap (large caps).
- Around Heston & Sadka this holds: ANN and AMN's large-cap legs fell about 0.85-0.9% in the post-sample
  years, three times the small-cap legs.
- Around this paper it reverses: the post-publication declines are larger and more significant in the
  small-cap legs (ANN small -0.76%, t = -3.02; large -0.42%, t = -0.84).
- Large-cap ANN is the one version still clearly positive (0.20% a month gross since July 2020, and
  0.42% net of costs through 2024), matching Section 2's finding that it is the most tradable version.

**The publication date doesn't matter.** Using the journal submission date (April 2019) instead of the online
date gives the same picture. NANN's collapse still comes mostly in the post-sample window (-1.09%, t = -3.58),
and AMN's post-publication change is -0.65% (t = -2.87), leaving about zero.

**Statistical power is low for the recent window.** The KLN post-publication window has only 66 months.
The standard error on the post-publication change for ANN is about 0.31%, so a decline would need to be
about 0.9% a month to be detected reliably (5% test, 80% power). That is larger than ANN's whole in-sample
premium. These data can't distinguish "fell by half" from "disappeared".
"""

DISC["3.2"] = """
- **The factors have weakened substantially since the early 2000s.** ANN earns roughly half its pre-2003 premium.
  NANN and AMN have earned about nothing since this paper's sample ended in 2016, and 2025 was a bad year for
  all three.
- **The timing doesn't point clearly to publication.** The big drops came after the original samples ended but
  *before* the papers appeared (2003-2008 for ANN; 2017-2020 for NANN), and momentum and value declined at the
  same times.
- **The evidence fits arbitrage becoming cheaper rather than investors reading the papers.** Section 2 showed
  trading costs collapsing with decimalization (2001) and the premium shrinking in the same years. The
  large-cap decline around 2003-2008 is consistent with this; the small-cap-led decline after 2020 is not.
- **The recent window is too short to say much:** 66 months after publication can't separate partial from
  complete decay.
"""

DISC["4.1"] = """
**Seasonality is just as strong outside announcement months.** Over 1975-2016 the same-month slope is
3.91 (t = 5.87) when the predicted month is an expected announcement month and 4.18 (t = 5.34) when it is
not. The pattern is similar for all-but-microcaps (6.33 vs 5.20) and when the sample is extended to 2024.

The seasonal reversal is somewhat stronger in announcement months for all stocks (-16.41 vs -12.74), but
not for all-but-microcaps (-14.48 vs -16.44). So there is no consistent concentration there either.
"""

DISC["4.2"] = """
**Both effects survive without any announcement months.**
- Rebuilding the signals without the stock's past announcement months and predicting only
  *non*-announcement months (1975-2016) still gives a same-month slope of 4.01 (t = 5.16) and an
  other-month slope of -10.05 (t = -4.39). A calendar cycle of announcements cannot produce these.
- Dropping announcement months does shrink the other-month slope by about a third (-16.32 to -10.96).
  But removing about a third of the months from each average also makes the signal noisier, which
  attenuates the slope mechanically, so part of that drop is not economic.
- In the longer 1975-2024 sample the dropped-months version for non-announcement months is weaker
  (other-month -5.38, t = -1.40), consistent with the overall post-2003 weakening (Section 3).

**The interactions confirm it.** Announcement months earn a premium of 0.14-0.22% a month (t = 3.1-4.4),
replicating the known announcement premium. But the signals are no stronger in those months:
same × announcement = -0.27 (t = -0.31) and other × announcement = -3.48 (t = -1.04).
"""

DISC["4.3"] = """
**Our Figure 5 matches the paper, and it rules out a quarterly event schedule.**
- **Replication (1963-2016):** the same-month average is the strongest positive predictor (t = 8.55; 9.51
  for all-but-microcaps). The months furthest away are the most negative (t = -4 to -5.5 for months
  +4 to +8). For all-but-microcaps the nearest month, +1, is positive (t = 2.27), as in the paper. For
  all stocks, months +1 and +11 are about zero rather than positive.
- **Quarterly check:** a quarterly event cycle (announcements, quarterly dividends) predicts *positive*
  coefficients at months +3, +6 and +9 (shaded). All three are **negative**: t = -2.34, -3.91 and -2.89
  for all stocks. Month +6 is among the most negative, as the paper reports.
- **With announcement months dropped (1975-2016),** the same shape remains: strongly positive Same
  (t = 5.53), negative months +4 to +10, and nothing positive at +3, +6 or +9.

The last table shows monthly returns around announcement months. The announcement month earns +0.31%
(t = 5.3), and the following two months show no reversal (-0.03% and +0.07%).
"""

DISC["4.4"] = """
**Earnings announcements are not a credible alternative explanation.**
- Seasonality is no stronger in expected announcement months than in other months, and neither signal
  interacts with the announcement dummy.
- Both seasonality and seasonal reversal remain significant when announcement months are removed
  completely, from both the signals and the predicted months.
- Figure 5's timing is the opposite of a quarterly schedule: months +3, +6 and +9 predict *negatively*.
- Announcement months do earn the known premium (about 0.2% a month), but it is separate from the
  seasonality signals.

Together with Extension 1 (dividends), this indicates that the two obvious calendar-event schedules
explain little of the paper's effects. That supports the authors' view that a risk story built on
firm-specific calendar months is not realistic.
"""

DISC["1.7"] = """
**No: flow-window returns are not reversed in the stock's other months.**
- **Over the following non-dividend months (to t+12):** the flow coefficient is +0.52 (t = 1.70), slightly
  *positive*, and no different from the placebo (+0.35; difference +0.17, t = 0.35). High-yield payers show
  the same (flow - placebo = -0.30, t = -0.37). Split by window, only the pre-ex window is significant, and
  it is positive (+1.07, t = 2.51): continuation, not reversal.
- **In the first non-dividend month:** ordinary (placebo) returns show the usual short-term reversal
  (-1.86, t = -2.40), driven by the late placebo window (-4.38, t = -3.85). Flow-window returns don't
  reverse (+0.81). The flow-minus-placebo difference is **+2.67 (t = 2.60)**: flow gains are given back
  *less* than ordinary returns.
- **Magnitudes are negligible either way:** a 1% flow-window return moves later monthly returns by about
  0.005-0.03 percentage points.

**Interpretation.** Section 1.5's partial reversal happens within a few weeks of the pay date, inside the
dividend month. Nothing carries over into the stock's other calendar months. Dividend flows create a
small, self-contained price-pressure cycle, but they are not a channel for the paper's seasonal reversal,
which is about returns in the *other* eleven months.

**Caveat.** Our outcome starts after the windows end, so a reversal within the same or the next month is
picked up by Section 1.5, not here. The sample is 2003-2023, when the seasonal reversal itself was weak
(Section 3).
"""

DISC["7.1"] = """
**The replication matches the paper closely in six of the eight regressions.**
- The mood-month split looks as in the paper. All stocks: same-month 5.52 in mood months vs 4.35 in other
  months; other-month -18.85 vs -14.63. All-but-microcaps: 8.63 vs 5.65; -10.03 vs -12.80. Every
  coefficient is within about one standard error of the paper's.
- **Our mood betas work:** the Hirshleifer et al. test gives 1.36 (t = 4.93), against 1.63 (5.17) in the
  paper's replication and 1.47 (4.83) in the original.
- **One gap, in Regression 4.** The paper's same-month slope rises to 6.60 when mood betas are added; ours
  stays at 4.32. Our other-month slope is more negative (-18.03 vs -14.03). The likely cause is a
  different mood-beta sample (the paper's exact filters aren't fully described).
- The substance is the same either way: the mood beta itself is insignificant (0.18, t = 1.67; paper 0.15,
  t = 1.27), and both seasonality signals remain highly significant with it in the regression.

**Mood months are not where the effects come from.** Seasonality and seasonal reversal are significant both
inside and outside the four mood months, as the paper concludes.
"""

DISC["7.2"] = """
**Extending the sample changes the picture.**
- **1963-2024:** the conclusions hold. Reversal is -16.08 (t = -3.51) in mood months and -11.58
  (t = -3.65) in other months for all stocks.
- **2003-2024:** for all stocks, the seasonal reversal outside mood months is *gone* (0.12, t = 0.02),
  while in mood months it is -9.99 (t = -1.50). That is suggestive but not significant, with only
  88 mood months. Seasonality is still present in both (3.70 and 2.43, both significant). For
  all-but-microcaps, little is significant in either set of months.
- With mood betas included, the all-but-microcaps reversal over 2003-2024 is significant (-10.58,
  t = -2.67), and the mood beta itself is near zero.

In recent data, what remains of the seasonal reversal leans toward mood months. But the mood-month estimates
are imprecise, and Section 3 shows the reversal weakened overall after 2016.
"""

DISC["7.3"] = """
**Neither dividends nor announcements explain what mood doesn't.**
- **Dividend payers (1963-2024):** seasonality is stronger for payers in both mood months (7.93) and other
  months (6.52) than for non-payers (3.78, 3.66), consistent with Section 1.1. The reversal is similar
  everywhere (-10 to -14). The mood split looks the same for payers and non-payers, so dividends don't
  change how mood interacts with seasonality.
- **Announcement months (1975-2024):** the most interesting split.
  - Effects are clearly present in mood months, with or without an expected announcement (same-month 5.06
    and 7.15; other-month -15.18 and -11.97).
  - They are also present in announcement months outside the mood months (2.69, t = 3.37; -11.39, t = -3.04).
  - But in months that are **neither** mood months **nor** expected announcement months, both are weak and
    insignificant: same-month 1.72 (t = 1.14), other-month -5.07 (t = -1.10).

  So in 1975-2024, seasonality and reversal are hard to detect in "quiet" months with no fixed mood or
  announcement event. Two caveats: this cell has only about 1,170 stocks a month, and Extension 4 showed
  seasonality *does* survive in non-announcement months when the signals are also built without
  announcement months (same-month 4.01, t = 5.16, 1975-2016). This is a lead worth noting, not a firm result.
"""

DISC["7.4"] = """
- **Replication:** our Table 5 matches the paper, except that adding mood betas doesn't raise our
  same-month slope as it does theirs. Mood betas are insignificant in both.
- **Through 2024:** the paper's conclusion holds. Seasonality and reversal appear both inside and outside
  mood months, so mood can't be the whole story.
- **Recent years:** since 2003, the reversal outside mood months has disappeared, and what remains is in mood
  months, though too imprecise to be significant.
- **Event months:** splitting by dividend payers changes nothing. Splitting by announcement months suggests
  that, since 1975, effects are weakest in months with neither a mood nor an announcement event. Combined
  with Extension 4, the evidence points to calendar events and mood each contributing a little, with no
  single mechanism explaining the pattern.
"""

DISC["6.1"] = """
**Replication.** Our Table 6 matches the paper closely. Regression (2) for all stocks gives same-month 0.24
(t = 7.34) and other-month -0.13 (t = -3.31), against the paper's 0.24 and -0.15. Every interaction is within
about 0.02 of the paper's. For all-but-microcaps: size × same 0.09 (4.19) vs 0.08 (4.16), and ivol × same -0.05
(-2.69) vs -0.05 (-2.45). As in the paper, the proxies give a mixed picture:
- *seasonality* is **stronger in large, low-volatility stocks** (size × same > 0, ivol × same < 0), the
  opposite of what limits to arbitrage predicts;
- *seasonal reversal* is somewhat **stronger in small, volatile stocks** (size × other = +0.06, t = 2.06;
  ivol × other = -0.05, t = -1.74), as predicted;
- institutional ownership doesn't matter.

**Adding the spread doesn't resolve the conflict.** The spread itself strongly predicts lower returns (-0.94,
t = -12.2). Used alone with size (specification 4), its interactions split the same way as the other proxies:
- spread × other = **-0.10 (t = -2.81)**: the reversal is stronger in wide-spread stocks, as predicted;
- spread × same = **-0.05 (t = -2.20)**: seasonality is *weaker* there.

With all proxies together (specification 3), the spread interactions are insignificant, so the spread carries
little information beyond size and volatility.

**2003-2024:** nearly all interactions are insignificant, except institutional ownership. Seasonality and
reversal are both *weaker* in high-ownership stocks (IO × same -0.08, t = -2.71; IO × other -0.14, t = -4.56).
The first is as predicted; the second goes the other way.
"""

DISC["6.2"] = """
**The portfolio sorts tell a clearer limits-to-arbitrage story than the regressions.**
- **Spread (our new proxy).** The seasonality return spread rises from 0.68% a month in the
  narrowest-spread quintile to **1.26%** in the widest over 1980-2016 (difference 0.58, t = **3.28**). Over
  2003-2024 it rises from 0.38% to 1.15% (difference 0.77, t = 2.69). This is the strongest
  limits-to-arbitrage evidence among the proxies.
- **Idiosyncratic volatility** gives a similar result: 0.66% to 1.22% (t = 3.06) over 1980-2016. This is more
  significant than in the paper (t = 1.56).
- **Size** replicates the paper: 1.05% for microcaps vs 0.75% for large stocks (difference -0.30, t = -2.24;
  paper 1.01 vs 0.76, t = 2.01). The gap is larger after 2003 (0.88% vs 0.34%).
- **Institutional ownership:** no pattern, as in the paper.

**Why the sorts and regressions differ.** The sorts measure the *return spread* between extreme signal
quintiles. That spread grows both when the signal predicts more strongly and when the signal is more spread
out across stocks. High-spread, high-volatility stocks have noisier returns, so their past averages differ more,
and a given slope produces a larger quintile spread. The z-scored regressions remove that dispersion and ask
whether the slope itself is stronger. So the evidence says the *dollar profits* from seasonality are larger in
expensive-to-trade stocks, while the predictive *slope per unit of signal* is not.
"""

DISC["6.3"] = """
- **Replication:** our Table 6 and the size and volatility sorts match the paper.
- **The spread, the most direct limits-to-arbitrage proxy, says the seasonality premium is concentrated where
  trading is expensive.** The widest-spread quintile earns about twice the return spread of the narrowest,
  significant in both 1980-2016 and 2003-2024.
- **But the slope itself is not stronger there.** In regressions, seasonality is if anything weaker in
  wide-spread and small stocks; only the reversal is stronger.
- **Link to Section 2:** the profits are largest exactly where costs are highest, which is why the strategy
  doesn't survive trading costs outside large caps. This is consistent with the paper's p. 160 explanation:
  mispricing that persists because it is expensive to arbitrage.
"""

DISC["5.1"] = """
**The data moments match the paper.** Our Eq. (13) slope is -0.054 (paper: -0.057). The annual-lag slopes are
just under 0.01, which the paper reads as "just under 1% of return variance is expected-return variation".
Our year-block bootstrap gives a standard error of 0.0073, about four times the paper's implied 0.0017
(t = -33.1). Resampling whole years keeps each year's months together and captures more uncertainty than the
paper's calendar-month blocks.

**5a: the Eq. (13) check cannot tell partial from perfect reversal.**
- *Re-calibrated at each φ:* every model fits the paper's 20 moments about equally well (J from 0.00044 to
  0.00047; φ = 0 fits slightly *best*). Every model produces an Eq. (13) slope inside the data's 95% band: -0.046
  with no reversal, -0.052 at 25%, -0.056 at 50%, -0.058 at 75% and -0.059 at full reversal. The paper's φ = 1 gives
  -0.059, close to its own -0.061.
- **Why even φ = 0 matches.** With no seasonal reversal, the calibration makes the long-term reversal in returns
  stronger to fit the non-annual troughs (dbar = -0.0076 vs -0.0053 at φ = 1). Long-term reversals also make a
  stock's average return in one month negatively related to its other months' averages. So Eq. (13) does not
  isolate the adding-up constraint: long-term reversals produce the same moment.
- *Holding the φ = 1 parameters fixed* (the most literal version of the paper's Fig. 3 exercise), φ matters more:
  -0.029 at φ = 0, -0.040 at 0.25, -0.050 at 0.5, -0.057 at 0.75 and -0.059 at 1. Here the data's -0.054 lands
  closest to φ ≈ 0.65, and its 95% band (-0.068 to -0.040) is consistent with anything from about 25% upward.
  This version stacks the deck: the long-term reversal parameters were tuned under perfect reversal.

**5b: estimating φ.** Adding Eq. (13) as a 21st moment and re-calibrating at each φ, the fit changes very little:
J = 4.95 at φ = 0 and 5.25 at φ = 1, a difference of 0.30 against a 95% cut-off of 3.84. The point estimate sits at
the boundary (φ = 0), but **the 95% confidence set is the whole range from 0 to 1**. A J of about 5 with 21
moments and 4 free parameters also shows the model fits well at every φ, so no value is rejected on fit grounds.

**Caveats.** The simulated panels use a random third of the stocks (the weights account for the extra
simulation noise); Nelder-Mead finds local optima (all runs converge to similar σμ and σξ); we only consider φ
in [0, 1]; and the model, like the paper's, ignores short-term reversal and momentum.
"""

DISC["5.2"] = """
- **The paper is right that perfect reversal can't be rejected, but neither can no reversal.** Once the model's
  long-term reversals are re-calibrated, every φ from 0 to 1 reproduces the Eq. (13) slope and the 20 calibration
  moments, and the 95% confidence interval for the reversal fraction is the entire unit interval.
- **The Eq. (13) moment isn't specific to seasonal reversal.** Long-term reversals in returns produce the same
  negative correlation between a stock's average return in one month and its other months, and the paper's
  calibration doesn't separate the two.
- **With the paper's own calibrated parameters held fixed**, the data point to a reversal fraction of about two
  thirds, with an interval reaching from about a quarter to full reversal.
- **Implication for the paper's argument:** "seasonalities perfectly cancel out" is consistent with the data but
  not established by it. The evidence for seasonal *reversal* must come from the direct tests (Table 1's
  other-month slope, the NANN factor, Fig. 5), not from the adding-up simulation.
"""

DISC["8.1"] = """
**The quiet-month lead from Ext. 7 does not hold up.**
- **The direct test is insignificant everywhere.** Over 1975-2024: same × quiet = -1.12 (t = -0.85) and
  other × quiet = +3.80 (t = 1.29). With the broader quiet2 definition: -1.60 (t = -0.96) and +5.32 (t = 1.78). No
  period or sample gives a significant difference between quiet and event months.
- **It's a post-2000 effect, not a quiet-month effect.** In 1975-1999, seasonality in quiet months (4.27, t = 3.13; 7.06
  for all-but-microcaps) is as strong as in event months (3.92; 7.67). Only in 2000-2024 does it disappear in quiet months
  (-0.84), the period when both effects weakened overall (Section 3). Quiet-month regressions also use only about 1,200
  stocks a month, so they are noisy.
- **What is robust:** quiet months earn lower returns in general (the quiet dummy is -0.07 to -0.24% a month, t up to
  -5.8). That is the flip side of the announcement- and dividend-month premiums, unrelated to the seasonality signals.

So calendar events don't carry the seasonality effects, consistent with Ext. 1 and 4.
"""

DISC["8.2"] = """
**Large-cap ANN is real but small, and recently fragile.**
- **Over time:** net of spreads it earned -0.10% a month in 2003-2008, +0.30% in 2009-2016 and **+0.71% in 2017-2024
  (t = 2.42)**, so it strengthened after 2008. But it **lost 0.96% a month in 2025** (gross, t = -0.94), the same bad year as
  the other factors.
- **It's not just industry seasonality.** The industry factor loads strongly (beta 0.35-0.52, t = 7-11). Before 2003 it
  explains about 40% of the gross alpha (0.96% to 0.56%). After 2003 it barely matters: net alpha goes from 0.29% (t = 2.01)
  to 0.25% (t = 1.86), and the industry factor earns nothing then (0.10%, t = 0.68). So the post-2003 premium is mostly
  stock-specific, though only marginally significant.
- **Capacity is small.** With the base impact assumption (Y = 0.5), the 2003-2024 net return is +0.29% a month for a
  $10 million fund (t = 1.99), +0.17% at $100 million, about zero at $300 million and negative from $1 billion. Over
  2017-2024, when liquidity was higher and the premium larger, it stays positive up to about $1 billion but is
  significant only up to about $100 million. With the conservative assumption (Y = 1), break-even is about $100 million
  (2003-2024) to $500 million (2017-2024). The median trade at $1 billion is 2.5% of a stock's daily volume.

**Bottom line:** a small fund could have earned the large-cap seasonality premium after costs, especially after 2016,
but the strategy can't absorb institutional-size money, and 2025 was a loss. This is consistent with mispricing that
persists because its capacity is too small to attract the capital that would arbitrage it away.
"""

DISC["8.3"] = """
**Longer horizons move the estimate toward partial-to-full reversal, but still can't reject the extremes.**
- **The data:** other-month slopes are strongly negative in years 2-9 (about -0.02 to -0.06), then fade toward zero in
  years 11-20, averaging -0.0067 (individually insignificant). The models predict about +0.001 with no reversal
  (φ = 0), -0.0065 at half reversal and -0.009 at full reversal. The data sit right at φ = 0.5.
- **Profile of the fit (variant A, the paper's model):** J is lowest at φ = 0.5. Full reversal is nearly as good
  (ΔJ = 0.15), and no reversal is now the worst fit (ΔJ = 2.23, p ≈ 0.14), but still inside the 95% cut-off of 3.84.
  The confidence set remains the whole interval [0, 1], although the evidence now clearly leans away from no reversal.
- **Variant B** (long-term reversal allowed to last 20 years) gives the same answer for φ ≥ 0.5. At φ = 0 the longer
  long-term reversal partly substitutes for seasonal reversal (ΔJ falls to 1.41). So part of the identification comes
  from the paper's assumption that long-term reversal ends at 10 years.
- **Fit:** J is about 15 with 41 moments and 4 parameters (36 degrees of freedom), so the model fits the longer-horizon
  data well at every φ.

**Why it is still not identified:** the seasonal-reversal signal at long horizons is about -0.009 per year, while each
long-horizon slope has a standard error of about 0.009. Even averaging ten of them leaves the gap between φ = 0 and
φ = 1 at only about 3 standard errors before accounting for simulation noise. Pinning φ down would need either longer
samples or more powerful moments (for example, using daily data or industry portfolios, which have less noise).
"""

DISC["8.4"] = """
- **Quiet months (8.1):** the lead from Ext. 7 doesn't survive a direct test. Seasonality is not significantly weaker
  outside mood and announcement months; the apparent gap is the post-2000 weakening.
- **Large-cap ANN (8.2):** a genuine, mostly stock-specific premium after 2003 (net alpha about 0.25-0.29% a month,
  marginally significant), strongest in 2017-2024, but a loss in 2025. Capacity is small: profitable after price impact
  for funds up to about $100-300 million, unprofitable from about $1 billion.
- **Reversal fraction (8.3):** using 20 years of moments, the best estimate is about half to full reversal, and the
  long-horizon slopes match φ ≈ 0.5. But no reversal still can't be rejected at 5%, so the paper's "perfect reversal"
  remains consistent with the data but unproven.
"""

DISC["9.1"] = """
**Index-event flows don't explain the post-2017 strength. If anything, quarter-ends are where large-cap seasonality
fails.**
- **No calendar-month concentration overall.** The joint test that all 12 calendar-month means are equal is far from
  rejected in every period (p = 0.23, 0.76, 0.82). June, the Russell reconstitution month, is never special (t between
  -0.14 and 0.35).
- **2017-2024 runs the opposite way to the flow story.** The other quarter-end months (Mar, Sep, Dec) earned 1.45% a
  month *less* (t = -2.26), with September the worst (-1.09%). Excluding all four quarter-end months, large-cap ANN earned
  **1.11% a month (t = 2.98)**. The Fama-MacBeth slope among large stocks agrees: 1.81 in all months, 5.05 excluding
  quarter-ends (September alone is -13.0). If passive rebalancing flows created the seasonality, they should help in
  those months, not hurt.
- **Caveat:** each calendar-month cell has only eight observations in 2017-2024, and with twelve months one weak month
  can appear by chance. The robust conclusion is the negative one: index-event months don't *produce* the pattern.

**2025 was a concentrated loss, not a broad breakdown.**
- The 12 monthly returns sum to -11.5%. About 5% of calendar years from 1963 to 2024 were as bad or worse (2022 was worse,
  at -28%), so 2025 is a bad but not unprecedented year.
- November alone lost 9.8%. The ten worst stocks account for -16.7%; **without them, 2025 would have been +5.1%**.
- The losses came almost entirely from the **short side**: mega-caps with historically weak same-month returns that
  rallied anyway (GOOG -3.4%, LLY -2.7%, AMD -2.5%, JPM -1.7%, GE, XOM, CVX, WMT). Software on the long side earned +6.9%.
- This is the concentration risk of a value-weighted large-cap strategy, where a handful of mega-caps carry large weights.
  It says little about whether the premium has decayed; a single year has too much noise to tell.
"""

DISC["9.2"] = """
**The puzzle is resolved: high-spread stocks have bigger seasonal swings, but the seasonal pattern is not more
reliable.**
- **Q5-Q1 return ≈ slope × signal spread.** Illiquid stocks are more volatile (monthly return SD of 21-23% in the top
  spread quintile vs 8-9% in the bottom), so their past same-minus-other returns are far more spread out: the gap between
  signal Q5 and Q1 roughly doubles, from 8-9 to 17-18 percentage points.
- **Per unit of past return, predictability is not higher in high-spread stocks.** In 1980-2016 the slope falls from 7.4
  (tightest spreads) to 5.3 (widest); the 5-1 difference is -2.1 (t = -1.75), or -2.7 (t = -2.29) with controls. In
  2003-2024 it is flat (5-1 = 0.06). This is what the Table 6 interaction measures, so Table 6 and the sorts agree once
  the scale is accounted for.
- **Per one standard deviation of the signal**, the slope does rise with the spread (0.23 to 0.40 in 1980-2016,
  t = 2.84; 0.13 to 0.29 after 2003, t = 1.63). That is the sort result restated.
- **Not a weighting artefact:** value-weighted sorts give the same pattern as equal-weighted ones (VW 5-1 = 0.73%,
  t = 2.54; 1.30%, t = 3.78 after 2003).

**What this means for limits to arbitrage:** the *size* of the seasonality bet is largest where trading is most
expensive, which fits the limits-to-arbitrage story in a loose sense. But the top quintile's 1.15-1.26% Q5-Q1 return
compares with a median half-spread of 0.95-2.43% per trade, so that seasonality cannot be harvested. The mechanism the
paper looked for, a past seasonal return that repeats more faithfully in hard-to-arbitrage stocks, is not there.
"""

DISC["9.3"] = """
**No: the reversal is not an announcement premium unwinding.**
- **No quarterly pattern (C1).** Across 1975-2024, the average Fig. 5 coefficient at +3/+6/+9 is no more negative than at
  the other eight lags, in expected announcement months (difference +0.53, t = 1.56, i.e. if anything *less* negative) or
  in other months (-0.12, t = -0.30). The strongest negatives are at +4, +5, +7 and +10, which a quarterly announcement
  schedule doesn't predict. (In the paper's sample the same holds: the largest negatives are around +5 to +7.)
- **Announcement-month returns reverse less, not more (C2).** With the other-month signal split in two, past
  *non*-announcement months predict reversal strongly (slope about -10, t = -4.6), and past announcement months much more
  weakly (-2.5, t = -2.9). The difference is significant (7.1, t = 4.3), and the pattern holds in expected announcement
  months, other months and all-but-microcaps.
- **Caveat:** the announcement-month signal averages fewer months, so it is noisier and its slope is attenuated toward
  zero. That makes C2 a test that announcement returns don't reverse *more*, not proof they don't reverse at all.

This settles the Fig. 5 question raised in Ext. 4. The paper's reading holds: the reversal is spread across the other
calendar months rather than tied to the quarterly event schedule.
"""

DISC["9.4"] = """
- **Index flows (9.1):** the post-2017 strength of large-cap seasonality does not come from June or quarter-end
  rebalancing months. In 2017-2024 those months were where it did worst. The 2025 loss came from a few mega-caps on the
  short side; without the ten worst stocks the year was positive.
- **Spreads (9.2):** sorts and regressions agree once scale is accounted for. High-spread stocks have bigger seasonal
  return swings, but the past pattern doesn't repeat more reliably there, and their trading costs exceed the premium.
- **Announcements (9.3):** the other-month reversal is not an announcement premium unwinding. It is not concentrated at
  quarterly lags, and returns from past announcement months reverse less than returns from other months.

None of the three changes the main story: event schedules (dividends, announcements, index rebalancing) don't generate
the seasonality, and where the effect is largest it can't be traded.
"""

WRITEUP = """
## Write-up

### The question

Keloharju, Linnainmaa and Nyberg (2021) show that a stock's average return in a given calendar month predicts its
return in that month in later years (**seasonality**), and that its average return in the *other* eleven months
predicts the opposite (**seasonal reversal**). They argue the two cancel out, which suggests mispricing rather than
risk: a stock that is temporarily overpriced in some months is underpriced in others, while its total expected
return is unchanged.

Our extensions ask four things:
1. **Do calendar events create the pattern?** Dividends, earnings announcements, investor mood and index
   rebalancing all recur in the same months every year, and so do firms' business seasons, so any of them could
   produce seasonality mechanically. (Sections 1, 4, 7, 8.1, 9.1, 9.3, 12)
2. **Can the anomaly be traded after costs, and how much capital can it absorb?** (Sections 2, 6, 8.2, 9.2)
3. **Has it decayed since it was published?** (Section 3)
4. **Do seasonalities really reverse perfectly?** The paper says it "cannot reject" this, but its test imposes
   the reversal rather than estimating it. (Sections 5, 8.3)
5. **Could the effects be compensation for broader risk?** Are the factors bad-times bets, does the seasonality
   common to industries and factors behave like a risk premium, and do stocks have higher market risk in their
   high-return calendar months? (Section 10)
6. **Does mispricing's own prediction hold?** Are profits larger after high investor sentiment, through the short
   leg, as Stambaugh, Yu and Yuan (2012) predict for mispricing? (Section 11)

### Data and replication

We use CRSP monthly and daily files (1926-2025, with delisting returns), Compustat for book equity and earnings
announcement dates, 13F institutional holdings, Ken French's factors and industry portfolios, and Massive (formerly
Polygon) trade and quote data to measure effective spreads from 2003. We built the paper's factors ourselves, and they
match: ANN, NANN and AMN earn 0.61%, 0.44% and 0.67% a month over 1963-2016, against 0.61%, 0.45% and 0.67% in the paper.
The Table 1 Fama-MacBeth slopes are within about one standard error of the paper's (same-month 4.43 vs 4.67;
other-month -18.10 vs -18.51), and we also reproduce Fig. 5 and Tables 5 and 6 (Section 0).

### Finding 1: calendar events do not generate the seasonalities

We tested every recurring event and business cycle we could measure, and none of them carries the effect.

- **Dividends (Section 1).** Dividends do create a real price-pressure cycle. In daily total returns, which already
  offset the mechanical ex-dividend drop, high-yield stocks rise 0.24% in the five days before the ex-date (t = 9.3),
  and most of that is given back within about six weeks. But the cycle finishes inside the dividend month. Returns in
  these flow windows are *not* reversed in the stock's other months; they reverse less than ordinary returns
  (difference +2.67, t = 2.60). Seasonality survives removing dividends from the signals almost unchanged (4.43 to
  4.30), and among payers it is weaker in dividend months, not stronger. Dividends account for about a quarter of the
  seasonal reversal among payers, but before 2004 non-payers show just as much reversal.
- **Earnings announcements (Sections 4, 9.3).** Seasonality is equally strong in expected announcement months and
  other months (3.91 vs 4.18), and both effects survive when announcement months are removed from the signals and
  from the predicted months (same-month 4.01, t = 5.16; other-month -10.05, t = -4.39). The reversal is not an
  announcement premium unwinding either. The Fig. 5 coefficients at +3, +6 and +9 months are no more negative than at
  other lags, and returns from past announcement months reverse *less* than returns from other months
  (difference t = 4.3).
- **Investor mood (Sections 7, 8.1).** We replicate Table 5: both effects appear inside and outside the high- and
  low-mood months. Months with no mood event and no expected announcement looked weak at first, but a direct
  interaction test is insignificant. The apparent gap is just the general weakening after 2000.
- **Seasonal business patterns (Section 12).** Seasonality is no stronger in firms with highly seasonal sales. Firms
  do earn 0.41% a month more when they announce their historically largest quarter (a known separate anomaly), but
  controlling for it shrinks the same-month slope by only 3-7%. A hint that the *reversal* is stronger in firms with
  seasonal sales is concentrated in small stocks and doesn't hold consistently for all-but-microcaps.
- **Index rebalancing (Section 9.1).** Large-cap seasonality strengthened in 2017-2024, which could reflect predictable
  passive-fund flows. It doesn't. No calendar month stands out (equal-means test p = 0.82), June is never special, and
  in 2017-2024 the quarter-end rebalancing months were where the strategy did *worst*. Outside them it earned 1.11%
  a month (t = 2.98).

So a risk story built on firm-specific calendar events, which the paper calls "contrived", gets little support
from the events that actually sort firms by month.

### Finding 2: the anomaly is mostly too costly to trade, and its capacity is small

- **Turnover is built into the signal (Section 2).** Each month ANN ranks stocks on a *different* calendar month, so
  about 75% of each side is replaced monthly (turnover 3.0). Its break-even half-spread is only about 0.20% over the paper's sample, and 0.12%
  over 2003-2024 (against about 0.07% actually paid).
- **Before 2003, costs exceeded the premium.** ANN earned 0.70% a month gross but -0.76% net (t = -8.6).
- **After 2003, trading became cheap but the premium halved.** Net returns are positive but insignificant
  (ANN +0.17%, t = 1.59). The exception is **large-cap ANN**: +0.34% a month net (t = 2.35), mostly stock-specific
  rather than industry seasonality (net alpha 0.25%, t = 1.86, controlling for an industry seasonality factor).
- **Capacity is small (Section 8.2).** With square-root price impact, large-cap ANN stays profitable only up to
  roughly $100-300 million per side and loses money from about $1 billion. In 2025 it lost 11.5%, though that loss came
  from a handful of mega-caps on the short side (Section 9.1).
- **Seasonality is biggest where it is costliest (Sections 6, 9.2).** The widest-spread stocks show about twice the
  seasonality return spread of the narrowest (1.26% vs 0.68% a month). That is because their returns are more
  volatile, not because their seasonal pattern repeats more reliably: per unit of past return, the slope is no
  higher, and the 1.2% premium compares with median half-spreads of 1-2.4% per trade. Once scale is accounted for,
  this reconciles the sorts with the paper's Table 6 regressions.

### Finding 3: the premium has decayed, but not clearly because of publication

All three factors are weaker after the paper's sample: over 2017-2024 ANN earns 0.38% a month, AMN 0.21% and NANN
-0.37%. Following McLean and Pontiff (2016), the large drops came after each sample ended but *before* publication
(ANN in 2003-2008, before Heston and Sadka 2008; NANN in 2017-mid 2020, before this paper), at the same times as
momentum and value declined. The timing fits cheaper arbitrage after decimalization, and a general decline in anomaly
returns, better than investors reacting to the papers. With only 66 post-publication months, the data can't
distinguish "fell by half" from "disappeared" (Section 3).

### Finding 4: perfect reversal is consistent with the data, but so is much less

We rebuilt the paper's simulation and let the fraction of seasonality that reverses (φ) vary from 0 to 1 (Section 5).
Once the model's long-term reversal parameters are re-calibrated, **every φ reproduces the paper's Eq. (13) slope**
(-0.046 to -0.059 against the data's -0.054), because long-term reversals produce the same moment. Estimating φ by
simulated method of moments gives a 95% confidence set covering all of [0, 1]. Adding moments out to 20 years, where
long-term reversal has stopped but seasonal reversal should still show, moves the best estimate to about half
reversal, and makes no reversal the worst fit (Section 8.3). But no reversal still can't be rejected (p ≈ 0.14), and
part of that sharpening depends on the paper's assumption that long-term reversal ends after 10 years.

### Finding 5: the broader risk channels don't fit either

- **Bad times (Section 10.1).** The factors are mostly not bad-times bets, with one exception. None loses money in
  recessions or high-volatility periods. NANN hedges crashes (2.8% a month in the worst 10% of market months) and
  still has a CAPM alpha of 0.48% (t = 5.22), which is inconsistent with market risk as the explanation. The
  exception: at the annual horizon ANN, and especially large-cap ANN, does poorly in the worst market years
  (large-cap ANN -3.4% vs +9.2% in other years, t ≈ -2), so the tradable version carries some bad-times exposure,
  though not enough to explain its CAPM alpha. The 2025 loss came in a strong market year, not a stress year.
- **Common seasonal risk (Section 10.2).** Splitting each stock's signals into an industry part and a stock-specific
  part, both show seasonality *and* reversal of similar size (per standard deviation, about 15 vs 18 bp a month for
  seasonality and -13 vs -20 bp for reversal). The 48 industry portfolios and the Fama-French factors show the same
  pattern on their own. Seasonality common to industries and factors reverses rather than adding to average returns,
  which is not how a seasonal risk premium would behave.
- **Calendar-month betas (Section 10.3).** The paper's "contrived" case, a stock whose market risk is higher in
  some calendar months, can be tested directly with daily returns (1985-2024). Seasonal betas barely persist (a
  month's realized beta loads 0.11 on the past same-month beta, 0.56 on the other-month beta). Adding them to Table 1
  leaves the same-month slope almost unchanged (3.59 to 3.44), and the betas earn nothing, even when the market premium
  is allowed to differ by calendar month. The persistent part of seasonal beta could explain only 2-3 bp a month,
  against about 19 bp per standard deviation for seasonality.

### Finding 6: mispricing's sentiment prediction finds no support

If seasonality were the usual kind of sentiment-driven overpricing, its profits should rise after high investor
sentiment, mainly through the short leg (Stambaugh, Yu and Yuan 2012). We find no support for this (Section 11). Most
differences are insignificant, and the point estimates lean the other way: ANN and AMN profits are slightly lower
after high sentiment, and after adjusting for the market, size and value the short legs do slightly better, not worse.
NANN's raw pattern has the predicted sign but comes from its negative market beta. The tests have enough power to rule
out sentiment effects of about 0.4% a month or more. The null is also less surprising than it may seem: sentiment
moves slowly, while seasonal mispricing flips within the year. So the case for mispricing rests on eliminating risk
explanations, not on confirming a distinctive mispricing prediction.

### What this means for risk vs mispricing

**Our results reject the specific risk explanations we could test, which leaves mispricing as the more plausible
reading. But the support for mispricing is mainly by elimination: the standard sentiment-based mispricing mechanism
finds no support, and we do not exclude risk-based explanations in general.**
- **Against risk:** no recurring calendar event (dividends, earnings announcements, mood months, index rebalancing)
  explains the effects. The factors are mostly not bad-times bets, and NANN hedges crashes. Seasonality common to
  industries and factors reverses like the stock-specific part. Seasonal market betas are too small and too
  short-lived to matter, so the "contrived" story fails for market risk. The premium was largest when it was too expensive to
  arbitrage and shrank as costs fell, and it is concentrated in costly stocks with little capacity.
- **What doesn't fit the usual mispricing story:** profits don't rise after high sentiment and aren't driven by the
  short leg (Section 11), and the seasonal pattern isn't more reliable in hard-to-arbitrage stocks (Table 6,
  Section 9.2). If seasonality is mispricing, it is an unusual kind: not the slow, sentiment-driven overpricing that
  short-sale constraints sustain, but a recurring, two-sided pricing error that flips within the year, for example
  from trading at predictable times of year. The flows we could measure (dividend reinvestment, index rebalancing)
  don't account for it, so this would have to be flows we couldn't measure (see the strands below).
- **What remains open:**
  - *Perfect reversal is not established.* The paper's cleanest argument is that seasonalities cancel exactly, so a
    stock's total expected return is unchanged, which is hard to square with risk compensation. Our estimates of the
    reversal fraction are consistent with anything from no to full reversal (best estimate about half). With partial
    reversal, seasonality does change average returns, as a risk premium would.
  - *Risk that shifts across the calendar, beyond market risk.* A risk story could produce reversal if exposures move
    between months while netting to zero over the year. We tested this for market beta and it fails (Section 10.3),
    but seasonal exposures to other factors (size, value, liquidity) are not tested.
  - *The limits-to-arbitrage evidence is mixed.* Seasonality is not stronger *per unit of past return* in small,
    volatile or wide-spread stocks (Table 6, Section 9.2). Only the dollar profits are larger there.
  - *Large-cap ANN has some bad-times exposure.* It does poorly in the worst market years (t ≈ -2), and it is the
    one version that survives trading costs.
  - *Only market-based risk is tested.* Our bad-times and seasonal-beta tests use the market, recessions and the VIX.
    Consumption-based, intertemporal or other multifactor risk models are not tested.
  - *"Can't trade it" doesn't separate the stories by itself.* A small risk premium can also be unprofitable after
    costs, and the post-2003 decline coincided with declines in momentum and value.

### Strands for further exploration

The risk side is tested through four channels (calendar events, bad times, industry/factor seasonality, calendar-month
market betas), and the mispricing side through its sentiment prediction (Section 11) and the business calendar
(Section 12). What remains:
- **Seasonal exposure to other factors.** Extend Section 10.3 to calendar-month betas on size, value, profitability and
  liquidity factors, to close the "contrived" risk story beyond market risk.
- **Formal risk models.** Consumption-based tests (does the factor pay off badly when consumption growth is low?),
  conditional or intertemporal models, and intermediary-capital risk. These would test risk directly instead of
  through market-based proxies.
- **Other mispricing tests.** The sentiment prediction found no support (Section 11), so other positive mispricing
  predictions matter more:
  - *returns on earnings-announcement days and earnings surprises* (Engelberg, McLean and Pontiff 2018): if seasonality
    is mispricing, the long side should get pleasant surprises when news arrives;
  - *short-sale constraints* (short interest, lending fees): mispricing should be stronger where shorting is hard,
    although Section 11 found no sentiment effect in the short leg, which makes a shorting-cost channel less likely;
  - *a mispricing-factor horse race* (Stambaugh-Yuan, Daniel-Hirshleifer-Sun), with the caveat that a null result is
    ambiguous;
  - *predictable trading flows*: if seasonality is a symmetric, flow-driven error, look for recurring calendar-month
    flows (fund flows, tax-related trading, institutional rebalancing) at the stock level. Dividends, index
    rebalancing and seasonal sales patterns are already ruled out as the main source (Sections 1, 9.1, 12);
  - *the business-calendar part of the reversal*: Section 12 finds the reversal somewhat stronger in small firms with
    seasonal sales (not consistently in larger stocks). A follow-up could test whether that part reverses
    specifically after high-quarter announcements.
- **The reversal fraction.** Re-estimate φ with less noisy moments (industry portfolios, daily data) or longer and
  international samples. This is the paper's key claim and still our weakest conclusion.
- **Large-cap ANN's bad years.** Check whether its losses in the worst market years (2022 in particular) reflect
  funding-liquidity or crowding shocks, which would bear on whether its premium is compensation for that risk.

### Limitations

- Spreads before 2003 are estimated (Hasbrouck's Gibbs measure), which probably overstates costs for large stocks.
  Effective/quoted spread ratios come from a 300-stock Massive sample.
- Trading costs include spreads and, in Section 8.2, price impact, but not short-selling fees.
- The post-publication window (66 months) is short, and many recent-period splits have few observations per cell.
- The simulation uses a random third of stocks to keep run times manageable (weights account for the extra noise),
  and, like the paper's, it ignores short-term reversal and momentum.
- Our mood betas differ somewhat from the paper's (Table 5, regression 4), and we lack the pre-Compustat book equity
  data the paper uses.
- The risk tests (Section 10) cover bad-times exposure (recessions, crashes, VIX), industry/factor seasonality and
  calendar-month market betas. They do not test consumption-based or intertemporal risk models, or seasonal betas on
  factors other than the market. The seasonal-beta test covers 1985-2024 only, because our daily returns start in 1980.
"""

DISC["10.1"] = """
**The factors are mostly not bad-times bets, with one exception worth noting: large-cap ANN at the annual horizon.
NANN is the opposite of a bad-times bet.**
- **Recessions and high-volatility periods:** no factor does worse. In NBER recessions (85 months) ANN earns 0.70% vs
  0.53% otherwise, AMN 0.86% vs 0.54%, and large-cap ANN 0.59% vs 0.61% (all differences insignificant). In the
  highest-VIX fifth of months since 1990 every factor earns *more* (ANN 0.97% vs 0.49%).
- **NANN is a crash hedge.** It earns 2.82% a month in the worst 10% of market months vs 0.04% otherwise (t = 7.79),
  and gained in most of the worst market years (+27.6% in 2022). Much of this is its market beta of -0.27: it also
  loses on average in up markets (-0.47% a month). But it still earns a premium after adjusting for that beta
  (CAPM alpha 0.48%, t = 5.22), which is inconsistent with market risk as the explanation. Other risk models are not
  tested here.
- **AMN** is neutral in every state (worst-10% months 0.67% vs 0.57%; beta 0.00).
- **ANN has some crash exposure.** It earns -0.20% in the worst 10% of market months vs 0.64% otherwise (t = -3.14),
  and large-cap ANN -0.28% vs 0.71% (t = -2.63). Its upside beta (0.14) exceeds its downside beta (0.03), though not
  significantly (t = -1.61). That exposure is small: the market beta is 0.08, and the CAPM alpha is 0.50% a month
  (t = 6.75), almost the whole premium. Losing about 0.8% relative to normal in one month out of ten costs roughly
  0.08% a month on average, a small fraction of the 0.5% premium.
- **At the annual horizon the exposure is clearer, especially for large-cap ANN.** In the eight worst market years
  (1963-2024), ANN averaged +0.3% against +7.9% in other years (Welch t = -1.94, p = 0.09), and large-cap ANN -3.4%
  against +9.2% (t = -2.12, p = 0.07). Large-cap ANN's annual market beta is 0.19 (t = 2.22). ANN made money in some
  of the worst years (2008 +10.4%, 1974 +11.8%) but lost in 1973, 1981 and 2022 (-13.1%; large-cap ANN -28.1%, its
  worst year, when the market fell 20.9%). With only eight bad years, chosen after the fact, these tests are
  borderline. But they point toward risk, and they fall on the version that matters most: large-cap ANN is the only
  one that survives trading costs (Sections 2 and 8.2).
- **2025 was not a bad-times loss:** the market rose 12.7% that year.

**Bottom line:** NANN and AMN show no bad-times exposure, and no factor does worse in recessions or high-VIX periods.
ANN, and especially large-cap ANN, does poorly in the worst market years, so the tradable version carries some
bad-times exposure. It is not enough to explain the premium: large-cap ANN's annual alpha is still about 6.2% a year
after its annual market beta, against an average return of about 7.6%.
"""

DISC["10.2"] = """
**The common (industry and factor) part of seasonality reverses too, so it is not a seasonal premium that adds to
average returns.**
- **Both components work in the stock panel (1963-2016, all stocks).** Industry seasonality: same-month 12.88
  (t = 5.66), other-month -32.98 (t = -5.46). Stock-specific: 4.52 (t = 8.36) and -17.18 (t = -6.47). The per-unit
  slopes are larger for the industry part because it varies less across stocks. Scaled by one standard deviation,
  the two are similar: about 15 vs 18 bp a month for seasonality, -13 vs -20 bp for reversal. Results are the same for
  all-but-microcaps and through 2024. The two components add up to the paper's signals (correlation 0.994).
- **Industries themselves show both effects.** The paper's Table 1 on the 48 industry portfolios gives a same-month
  slope of 13.25 (t = 3.53) and an other-month slope of -59.42 (t = -4.53) over 1963-2016. Since 2003 industry
  seasonality has disappeared (-0.59), but the industry reversal remains (-51.44, t = -2.31).
- **So do the Fama-French factors.** In a pooled regression of each factor on its own same-calendar-month and
  other-month averages, the same-month slope is 0.31 (t = 3.85) and the other-month slope -1.19 (t = -3.45) over
  1963-2016. This confirms Keloharju, Linnainmaa and Nyberg (2016) and adds the reversal.

**What this means.** A seasonal risk premium at the industry or factor level would raise the average return of
exposed industries in their high months without lowering it in the others. The data show the opposite: the common
part reverses at least as strongly as the stock-specific part. So the risk channel the earlier extensions left most
open does not behave like a risk premium.

**Caveats.**
- A risk story could still produce reversal if an industry's risk *shifts* between months while its annual total
  stays fixed (for example, a sector whose cash flows are concentrated in one season). That is the "contrived"
  12-bin case the paper dismisses. At the industry level it is a little less contrived, but it would still need
  every industry's exposure to be exactly offsetting across the year.
- The industry regressions have only 48 portfolios a month, and the industry other-month signal partly overlaps
  industry long-term reversal, for which we don't control there.
- We did not re-estimate the reversal fraction φ on industries. The reversal evidence here is the direct
  regression, not the simulation.
- The Fama-French factor test clusters standard errors by month. That handles correlation across the six factors
  within a month, but not each factor's own autocorrelation over time, so its t-statistics may be somewhat
  overstated.
"""

DISC["10.4"] = """
- **Bad times (10.1):** none of the factors loses in recessions or high-volatility periods, and NANN is a crash hedge
  that still earns a premium. The exception is ANN, and especially large-cap ANN, the tradable version: it does
  poorly in the worst market years (t ≈ -2 with eight bad years). That is some bad-times exposure, but not enough to
  explain its CAPM alpha.
- **Common seasonal risk (10.2):** industry and factor seasonalities exist, but they reverse in the other months at
  least as strongly as the stock-specific part. They don't behave like a seasonal risk premium that adds to average
  returns.
- **Calendar-month betas (10.3):** seasonal market betas barely persist and leave the seasonality slopes almost
  unchanged; at most they could explain 2-3 bp a month. The paper's "contrived" story fails for market risk.

These are the three risk channels the event-based extensions left open. None supports risk as the main explanation,
although large-cap ANN's weak worst-year returns leave some room for it. A full risk explanation would now need
exposures to risks other than the market that shift across the calendar while netting to zero over the year,
consistently across stocks, industries and factors. That is possible in principle but hard to motivate. The direct
evidence of reversal is strong; only the *perfect* cancellation remains unproven (Sections 5 and 8.3).
"""

DISC["10.3"] = """
**Seasonal market risk does not explain seasonality. The paper's "contrived" story is rejected for market risk.**
- **Step 1: seasonal betas barely persist.** A stock's beta in month t loads 0.56 (t = 48.5) on its other-month beta
  but only 0.11 (t = 17.7) on its past same-calendar-month beta. Betas are mostly a stock-level constant, and the
  calendar-month deviation from it is small. Seasonal betas are only weakly related to the return signals: the
  correlation between beta_same - beta_other and same - other averages 0.04 a month.
- **Step 2: the horse race.** Adding the seasonal betas barely moves the seasonality slopes. Over 1985-2024 (all
  stocks) the same-month slope goes from 3.59 (t = 5.98) to 3.44 (t = 6.26), and the other-month slope from -10.58 to
  -11.02. For all-but-microcaps, same-month goes from 4.69 to 4.20 (about 10% smaller). The same-month beta itself
  earns nothing (0.02, t = 0.29; -0.06, t = -0.85 for all-but-microcaps). Letting the market premium differ by
  calendar month doesn't help: beta times the calendar-month premium is insignificant too (t = -0.96 and -0.01).
  1985-2016 gives the same answers. One result stands out in the table: for all-but-microcaps, the other-month beta
  times the calendar-month premium is significant (57.72, t = 2.07), and the plain other-month beta nearly so
  (t = 1.81). The other-month beta is essentially the stock's usual beta, so this says ordinary market beta is
  marginally priced in large stocks. The seasonal part is not, which is what matters for the seasonality story.
- **Step 3: it couldn't have worked anyway.** The estimated beta_same - beta_other varies a lot across stocks
  (SD 0.44), which naively could explain about 22 bp a month at a 0.5% market premium, comparable to the 19 bp per SD
  that seasonality earns. But most of that variation is estimation noise. The part that persists has an SD of about
  0.05, worth only 2-3 bp a month (2.5 bp at a 0.5% premium, 3.4 bp allowing calendar-month premiums), about
  one-seventh of the seasonality effect.

**Caveats.** Daily returns start in 1980, so this covers 1985-2024 rather than the paper's full sample (the
seasonality slopes in this window are close to the full-sample ones). We test market beta only; seasonal exposures to
SMB, HML or other factors are not tested. Betas from about 20 days a month are noisy, which weakens Step 2, but
Step 3 shows that even the true persistent part is too small to matter.
"""

DISC["11"] = """
**The sentiment prediction finds no support. Most differences are insignificant, and the point estimates lean the
other way.**
- **Long-short profits are not higher after high sentiment.** For ANN and AMN they are lower: ANN earns 0.47% a month
  after high sentiment vs 0.65% after low (1965-2025), and the predictive slope is negative (ANN -0.14, t = -1.86;
  large-cap ANN -0.23, t = -2.28). With FF3 controls the slopes stay negative (t = -1.3 to -1.8). The paper's sample
  (1965-2016) and the raw index give the same signs.
- **The short leg does not drive anything, and goes the wrong way.** Raw short-leg returns are lower after high
  sentiment, but so are long-leg returns, by more: the whole market earns less after high sentiment (Baker and Wurgler
  2006). After controlling for the market, size and value, short-leg alphas are slightly *higher* after high sentiment
  (large-cap ANN +0.12, t = 2.07; AMN +0.07, t = 1.99), the opposite of the prediction. The FF3 alpha difference
  between high- and low-sentiment months is small and insignificant for every leg (|t| ≤ 1.3).
- **NANN looks right only before adjustment.** Its long-short earns 0.51% after high sentiment vs 0.14% after low
  (t = 1.73), led by its short leg. But NANN has a market beta of -0.27 (Section 10.1), so it gains mechanically when the
  market does badly after high sentiment. After FF3 controls the difference is 0.03% (t = 0.29).
- **How strong is the null?** Only a few of roughly 50 combinations (factor, leg, index, period, adjustment) reach
  |t| ≈ 2, about what chance alone would produce, and the main ones are long-short differences with t ≈ -0.8 to -1.3.
  So the evidence is "no support, with estimates leaning the wrong way", not a significant reversal. The test does
  have power: the FF3 alpha differences have standard errors of about 0.14% a month, so a sentiment effect of about
  0.4% a month or more would very likely have shown up.

**What this means.** Seasonality does not behave like overpricing that builds up when sentiment is high and persists
because short selling is costly. This null is less surprising than it may look. Stambaugh, Yu and Yuan's mechanism is
about stocks that *stay* overpriced while sentiment is high, which moves slowly over months and years. Seasonal
mispricing flips within the year: a stock is overpriced in its weak calendar months and underpriced in its strong
ones. A slow-moving sentiment index is unlikely to drive that, so the result characterizes the anomaly as much as it
tests it. Combined with Section 9.2 (the seasonal pattern isn't more reliable in hard-to-arbitrage stocks), the
sentiment and limits-to-arbitrage version of mispricing gets little direct support. If seasonality is mispricing, it
is more likely a recurring, two-sided error, such as temporary price pressure from trading that happens at predictable
times of year. The specific flows we tested (dividend reinvestment in Section 1, index rebalancing in Section 9.1)
don't account for it, so these would have to be flows we couldn't measure.

**Caveats.** The high/low split uses the full-sample median (as in Stambaugh, Yu and Yuan), and sentiment is
persistent, so the effective number of independent observations is much smaller than 724 months. The legs here are the
2x3 value-weighted portfolios; Stambaugh, Yu and Yuan use extreme decile portfolios, where short-leg effects are
usually stronger.
"""

DISC["12"] = """
**Seasonal sales patterns have their own return effects, but they don't explain the seasonality signals.**
- **Seasonality is not stronger in firms with more seasonal sales (T1).** The interaction is -0.34 (t = -0.95) for all
  stocks and -0.09 (t = -0.16) for all-but-microcaps. In the sorts, the seasonality spread is 0.94% a month for the
  least seasonal third and 1.04% for the most seasonal (difference 0.09, t = 0.74; 0.19, t = 1.49 over 1975-2016).
- **The predictable-earnings effect is there (T3).** Firms earn **0.41% a month more (t = 5.92) in the month they
  announce their historically largest quarter**, on top of the general announcement premium (0.13%). This replicates
  Chang, Hartzmark, Solomon and Soltes (2017). Returns are *lower* during the high-sales months themselves (-0.13%,
  t = -3.08; -0.21% for all-but-microcaps).
- **These months partly overlap with the signal (T2).** A stock's past same-month return is higher in its high-quarter
  announcement month (+0.28%, t = 8.35). So part of what the same-month signal picks up is this announcement effect.
- **But controlling for it barely moves the seasonality slope (T3).** On the same stock-months, the same-month slope
  goes from 3.68 to 3.55 for all stocks and from 5.02 to 4.67 for all-but-microcaps (3-7% smaller); the other-month
  slope barely changes. The same-month signal is generally no stronger in high-sales or high-quarter announcement
  months (T4, all stocks: -0.52, t = -0.47 and -0.52, t = -0.32). One exception: for all-but-microcaps over 1975-2016,
  same x high-quarter announcement is +5.63 (t = 2.14), so in large stocks during the paper's sample seasonality was
  stronger in those months. It is a single cell and fades through 2024 (2.93, t = 1.08).
- **A weak hint for the reversal, concentrated in small stocks.** For all stocks, the other-month reversal is stronger
  in firms with more seasonal sales (other x strength = -4.12, t = -2.80), in high-sales months (other x in season =
  -7.53, t = -2.16) and in high-quarter announcement months (-16.50, t = -2.14). It doesn't hold consistently for
  all-but-microcaps: -2.62 (t = -1.44), +0.55 (t = 0.13), and -21.62 (t = -2.07) over 1975-2024 but -6.72 (t = -0.67)
  over 1975-2016. So part of the reversal among small stocks may come from misreading the business calendar, but
  this is suggestive at best.

**What this means.** The obvious industry channel, predictable seasonal business patterns, is a real and separate
anomaly: the market seems surprised every year when a firm reports its usual big quarter. But it accounts for only a
small part of return seasonality, and seasonality is just as strong in firms with flat sales. Together with Section
10.2 (the stock-specific part of seasonality is as large as the industry part), the source of the two-sided pricing
error is mostly not the business calendar.

**Caveats.** Fiscal quarters are mapped to calendar months through each firm's quarter-end month, so firms with
unusual fiscal years are handled correctly but firms that change fiscal year-ends are noisy. Sales seasonality is
measured with quarterly data, so it cannot capture within-quarter seasonality.
"""
