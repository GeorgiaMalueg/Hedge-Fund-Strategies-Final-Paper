Replication of Keloharju, Linnainmaa and Nyberg (2021), "Are Return Seasonalities Due to Risk or Mispricing? Evidence from Seasonal Reversals"
Figures and tables for the write-up. Prepared by Georgia Malueg.

DATA AND SAMPLE
CRSP monthly and daily stock files and Compustat annual (WRDS); Davis-Fama-French historical book equity; Ken French factors and 48 industry portfolios (archived May 2020 versions).
Common stocks (share codes 10, 11) on NYSE, Amex and Nasdaq, with CRSP delisting returns. Sample period January 1963 to December 2016, as in the paper.
All regression slopes are Fama-MacBeth averages multiplied by 100, with t-statistics in parentheses.

FIGURES (folder "figures")
Figure1A_replication_data_and_models.png   Paper's Figure 1 Panel A. Fama-MacBeth slope of this month's return on the return k months earlier, k = 1 to 120. Data panel is our replication; Model 1-3 panels are the paper's predictions (eqs. 3, 5, 8) scaled to our data.
Figure1A_risk_vs_mispricing_vs_data.png    Same content in three panels: risk prediction (Model 2), mispricing prediction (Model 3), our data.
Figure4_replication.png                    Paper's Figure 4. Panel A: average cross-sectional covariance between month t and t+k returns (x 10,000). Panel B: running sum.
Figure4_ours_vs_published.png              Our Figure 4 (black) over the published figure, digitized (red). Panel A correlation 0.996.
Figure4_PanelA_annotated.png, Figure4_PanelB_annotated.png   Slide versions of the two panels.

TABLES (folder "tables"; each shows ours next to the paper)
Table1_ours_vs_paper              Table 1: regressions with controls; all stocks (1)-(3), all-but-microcaps (4)-(6), 48 industries (7)-(9).
Table2_ours_vs_paper              Table 2: all, same-month, other-month and same-minus-other signals by horizon; three panels.
Table3_ours_vs_paper              Table 3: daily returns, same weekday vs other weekdays.
Table5A_ours_vs_paper             Table 5 Panel A: mood months (Jan, Mar, Sep, Oct) and mood betas.
Table7A_factor_returns_ours_vs_paper   Table 7 Panel A: monthly factor returns (mean, SD, t).
Table7B_correlations_ours_vs_paper     Table 7 Panel B: factor correlations, "ours / paper".
Figure1A_data, Figure4_data       The numbers behind the figures.
Other_results                     Adding-up slope (paper's eq. 13) and large-cap ANN.

HOW CLOSE THE REPLICATION IS (root-mean-square gap in slopes x 100)
Table 2: all stocks 0.11, all-but-microcaps 0.32, industries 0.04.
Table 1: all stocks 0.12, all-but-microcaps 0.20, industries 2.20.
Table 3: 0.53 (year-1 row matches in every cell).
Table 5A: 0.29.
Table 7: every Panel A number within 0.02; correlations within 0.01.
Figure 4: Panel A correlation 0.996 with the published figure; Panel B about 2 units lower.
Figure 1A: yearly spikes within about 0.1 of the published panel (read off the figure).
Adding-up slope: -0.054 vs the paper's -0.057.

KNOWN GAPS
Table 1 industry columns: our seasonal slopes are about 20% smaller than the paper's (same signs and significance). Not explained by data version, controls or history rules.
Figure 4 Panel B and the all-but-microcap panels differ slightly, consistent with CRSP revisions since the paper was written.

CHOICES THE PAPER DOES NOT STATE (each settled by matching the published numbers)
Table 2 windows require a return in every month of the window.
Table 1 and factor signals require at least 5 of 20 same-month returns.
Figure 4 restricts the later month to stocks with at least 5 years of same-month history; Figure 1 uses all stocks.
Table 3: the year-1 window ends 5 trading days before each day.
Table 5A mood beta: Jan, Mar, Sep, Oct plus each year's best and worst market month; at least 50% of observations; average of betas from years 2-5.
