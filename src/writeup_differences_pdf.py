"""Write output/writeup_package/Replication_differences_from_paper.pdf.

Run: .venv/bin/python src/writeup_differences_pdf.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "writeup_package" / "Replication_differences_from_paper.pdf"
F = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("Arial", F + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", F + "Arial Bold.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold")

BODY = ParagraphStyle("body", fontName="Arial", fontSize=10, leading=14, spaceAfter=6)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=9, leading=12, spaceAfter=0)
SMALLB = ParagraphStyle("smallb", parent=SMALL, fontName="Arial-Bold")
H1 = ParagraphStyle("h1", fontName="Arial-Bold", fontSize=16, leading=20, spaceAfter=4)
H2 = ParagraphStyle("h2", fontName="Arial-Bold", fontSize=12, leading=16, spaceBefore=12, spaceAfter=5)
SUB = ParagraphStyle("sub", parent=BODY, textColor=colors.HexColor("#595959"), spaceAfter=8)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=14, bulletIndent=2, spaceAfter=3)


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), SMALLB if (header and i == 0) else SMALL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D0D0")),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEEEEE")),
               ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#999999"))]
    t.setStyle(TableStyle(st))
    return t


def bullets(items):
    return [Paragraph(x, BUL, bulletText="•") for x in items]


def main():
    s = []
    s.append(Paragraph("Where our replication differs from the paper", H1))
    s.append(Paragraph("Keloharju, Linnainmaa and Nyberg (2021), “Are Return Seasonalities Due to Risk or "
                       "Mispricing? Evidence from Seasonal Reversals.” Replication by Georgia Malueg. All slopes "
                       "are Fama-MacBeth averages × 100; sample January 1963 to December 2016.", SUB))

    s.append(Paragraph("Summary", H2))
    s += bullets([
        "Every sign and significance level in the exhibits we rebuilt matches the paper, apart from one "
        "borderline industry cell in Table 2.",
        "The numbers are not identical. Most gaps are small and come from two sources: the data files have "
        "been revised since the paper was written, and the paper leaves several construction details unstated.",
        "One gap is not explained: the seasonal slopes for the 48 industry portfolios in Table 1 are about 20% "
        "smaller than the paper’s.",
        "We rebuilt Figures 1A and 4 and Tables 1, 2, 3, 5A and 7. The rest of the paper was not replicated "
        "(listed in section 5).",
    ])

    s.append(Paragraph("1. Data differences", H2))
    s.append(table([
        ["Item", "Paper", "Ours", "Effect"],
        ["CRSP stock files", "The release available when the paper was written (about 2017–2018)",
         "The current WRDS release (data through December 2024). WRDS does not serve older releases.",
         "CRSP revises past returns, share codes and delisting data. Likely source of the small remaining gaps."],
        ["Ken French factors and 48 industry portfolios", "Files as of the paper’s writing",
         "Archived May 2020 files (built from the March 2020 CRSP release), the oldest we could recover",
         "With these files Table 7’s French factors are within 0.02 of the paper (0.11 with today’s files) and "
         "Table 2’s industry panel is within 0.04 (0.65 with today’s files)."],
        ["Market index for mood betas (Table 5A)", "CRSP equal-weighted index",
         "Equal-weighted average return of our own stock universe", "Small; the paper’s mood-beta check reproduces "
         "(1.60, t 5.38, vs 1.63, t 5.17)."],
        ["Daily data (Table 3)", "CRSP daily file", "CRSP daily file, 1943–2016; Saturday trading days before 1953 "
         "are excluded", "The paper does not say how Saturdays are treated."],
    ], [1.35, 1.55, 2.0, 2.1]))

    s.append(Paragraph("2. Construction details the paper does not state", H2))
    s.append(Paragraph("For each of these we tried the plausible alternatives and kept the one that best "
                       "reproduced the published numbers. They are our inferences, not the authors’ stated method.", BODY))
    s.append(table([
        ["Exhibit", "Our choice", "Evidence"],
        ["Table 2 (signal windows)", "A stock needs a return in every month of the window (for example all 48 "
         "months for years 2–5).", "All-stocks gap 0.11, against 1.58 or more for looser rules."],
        ["Table 1 and the Table 7 factors (signal history)", "At least 5 of the 20 possible same-month returns; "
         "the average uses whatever is available.", "ANN mean / SD / t: 0.61 / 1.86 / 8.38 vs the paper’s "
         "0.61 / 1.85 / 8.37."],
        ["Figure 4 (sample)", "The later month is restricted to stocks with at least 5 years of same-month "
         "history, although the caption says “all common stocks”. The earlier month may reach back to 1943.",
         "Panel A gap 0.08, against 0.19 for all stocks."],
        ["Figure 1A (sample)", "All stocks with a return in both months, with no history filter.",
         "Yearly spikes within about 0.11 of the published panel, against 0.19 with the filter."],
        ["Table 3 (year-1 window)", "Windows are counted back from each day; the year-1 window ends 5 trading "
         "days before that day; a stock needs a full daily history in the window.",
         "Year-1 row gap 0.05, against 0.5 to 14 for other choices."],
        ["Table 5A (mood beta)", "Estimated on January, March, September and October plus each year’s best "
         "and worst market month, over 10 years, needing at least 50% of observations; the regressor is the "
         "average of the betas from 2 to 5 years earlier, all four required.",
         "Mood-beta columns gap 0.20; the paper’s footnote-11 check gives 1.60 vs 1.63."],
        ["Table 1 (book-to-market)", "Fama-French timing: book equity for the fiscal year ending in year y−1 "
         "over December y−1 market equity, used from July of year y.", "All-stocks gap 0.12."],
    ], [1.5, 3.1, 2.4]))

    s.append(Paragraph("3. How large the numerical differences are", H2))
    s.append(table([
        ["Exhibit", "Typical gap (root-mean-square, slopes × 100)", "Largest differences"],
        ["Table 2, all stocks", "0.11 (largest 0.26)", "Years 2–5 “all months”: −13.85 vs −13.63."],
        ["Table 2, all-but-microcaps", "0.32 (largest 0.66)", "Spread across the panel; consistent with CRSP revisions."],
        ["Table 2, 48 industries", "0.04 (largest 0.12)", "One borderline cell differs in significance."],
        ["Table 1, all stocks", "0.12", "Same-month, column 2: 4.39 vs 4.67."],
        ["Table 1, all-but-microcaps", "0.20", "Same-month, column 5: 5.92 vs 6.14."],
        ["Table 1, 48 industries", "2.20", "See section 4."],
        ["Table 3 (daily)", "0.53", "Years 2–5: all days −1.96 vs −3.31, other weekdays −13.96 vs −15.28. "
         "The year-1 row matches in every cell."],
        ["Table 5A", "0.29", "Mood-month same-month slope 5.41 vs 5.67."],
        ["Table 7", "All of Panel A within 0.02; correlations within 0.01",
         "NANN t-statistic 4.87 vs 4.89; AMN 9.91 vs 9.93."],
        ["Figure 4", "Panel A correlation 0.996 with the published line",
         "Panel B runs about 2 units lower (−34.1 vs −31.9 at 10 years). Our lag-1 covariance is −9.40 vs −9.21."],
        ["Figure 1A", "Yearly spikes within about 0.11",
         "Our 9- and 10-year spikes are about 0.2 higher (0.97 and 0.92 vs 0.78 and 0.72)."],
        ["Adding-up slope (eq. 13)", "−0.054 vs −0.057", "The paper’s bootstrap t-statistic (−33.1) was not recomputed."],
    ], [1.6, 2.2, 3.2]))
    s.append(Spacer(1, 4))
    s.append(Paragraph("The published Figure 1 and Figure 4 values are read off the paper’s charts (Figure 4 "
                       "by digitizing the image, Figure 1 by eye), so those comparisons are approximate.", BODY))

    s.append(Paragraph("4. The one unexplained gap: Table 1, industry columns", H2))
    s.append(table([
        ["", "(7)", "(8)", "(9)"],
        ["Same-month slope, ours", "14.98 (t 4.43)", "13.78 (t 4.05)", "14.49 (t 4.25)"],
        ["Same-month slope, paper", "19.10 (t 5.92)", "17.98 (t 5.46)", "19.22 (t 5.87)"],
        ["Other-month slope, ours", "", "−45.75 (t −3.58)", "−39.92 (t −3.01)"],
        ["Other-month slope, paper", "", "−42.94 (t −3.33)", "−35.25 (t −2.64)"],
    ], [2.2, 1.6, 1.6, 1.6]))
    s.append(Spacer(1, 4))
    s.append(Paragraph("Signs and significance agree, but our same-month slopes are about 20% smaller. We tested "
                       "and ruled out: the industry definitions and file version (2017, 2020 and current French "
                       "files), the history rule for the signal, using only post-1963 history, and skipping the "
                       "cross-sectional demeaning. The only setting that comes close is letting the signal use 25 "
                       "to 40 years of history, which contradicts the paper’s stated “up to 20 years”, so we "
                       "kept the stated rule and report the gap.", BODY))

    s.append(Paragraph("5. What we did not replicate", H2))
    s += bullets([
        "Figure 1 Panel B (annual returns), Figures 2 and 3 (the calibrated simulation), and Figures 5 and 6.",
        "Table 4 (international stocks, country indices, commodities), Table 5 Panel B (daily mood), Table 6 "
        "(limits to arbitrage), Tables 8 and 9 (spanning regressions and Sharpe ratios) and appendix Tables A1 to A5.",
        "The model panels in our Figure 1A are drawn from the paper’s formulas (equations 5 and 8) without "
        "simulation noise and scaled to our data, so they are smoother than the paper’s simulated panels.",
    ])

    s.append(Paragraph("6. What we added that is not in the paper", H2))
    s += bullets([
        "Large-cap ANN: the big-stock half of the ANN sort (long big stocks with high same-month returns, short "
        "big stocks with low ones). It earns 0.62% a month (t 5.99) over 1963–2016. The paper does not report "
        "it; the extensions use it.",
        "The Table 2 chart in the slides plots t-statistics, not slopes, because raw slopes are not comparable "
        "across the same-month and other-month signals.",
    ])

    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.75 * inch, bottomMargin=0.75 * inch,
                            title="Where our replication differs from the paper", author="Georgia Malueg")
    doc.build(s)
    print(OUT)


if __name__ == "__main__":
    main()
