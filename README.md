# Return seasonalities: replication and extensions of Keloharju, Linnainmaa & Nyberg (2021)

FIN 572 (Hedge Funds) final project. Team: Christine Anagnos, Georgia Malueg, Victoria Liando.

Paper: Keloharju, Linnainmaa and Nyberg (2021), "Are Return Seasonalities Due to Risk or Mispricing? Evidence from Seasonal Reversals," *Journal of Financial Economics* 139, 138–161.

| Part | Where | Author |
|---|---|---|
| Replication | `src/`, `output/`, `data/reference/` (this README) | Georgia Malueg |
| Extensions | `Extensions/` (see `Extensions/README.md`) | Victoria Liando |

## Replication

The code reproduces KLN Figures 1 (Panel A) and 4 and Tables 1, 2, 3, 5 (Panel A) and 7, plus the Equation 13 adding-up slope. The sample is January 1963 to December 2016, as in the paper. It covers common stocks (share codes 10 and 11) listed on NYSE, Amex and Nasdaq, with CRSP delisting returns.

### Data

CRSP and Compustat data come from WRDS and cannot be shared, so `data/raw/wrds/` and `data/processed/` are not in this repository. The download scripts rebuild them for anyone with a WRDS account.

The repository does include:

- `data/reference/`: the published numbers from KLN's tables, typed in from the paper, plus Figure 4 digitized from the published chart. These are used for the "ours vs paper" comparisons.
- `data/raw/french_2020/` and `data/raw/french_2017/`: archived Ken French factor and 48-industry files, retrieved from the Internet Archive. French rebuilds these files every year. The May 2020 version matches the paper best. `data/raw/ARCHIVED_FRENCH_FILES.md` explains how each version was chosen.

### Setup

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The WRDS scripts ask for your WRDS password at run time and never store it. To skip the username prompt, put `WRDS_USERNAME=<username>` in a `.env` file.

### Run order

| Step | Script | Output |
|---|---|---|
| 1 | `src/download_wrds.py` | CRSP monthly, delistings, Compustat, CCM links → `data/raw/wrds/` |
| 2 | `src/download_wrds_daily.py` | CRSP daily returns 1943–2016 (Table 3 only) |
| 3 | `src/download_french.py` | current Ken French files (the archived versions are already included) |
| 4 | `src/build_crsp_panel.py` | monthly stock panel → `data/processed/crsp_monthly.parquet` |
| 5 | `src/book_equity.py` | book equity for the log(BE/ME) control |
| 6 | `src/factors.py` | ANN, NANN and AMN seasonal factors |
| 7 | `src/figure1.py`, `src/figure4.py` | Figures 1A and 4 → `output/figures/`, `output/tables/` |
| 8 | `src/table1.py`, `table2.py`, `table3.py`, `table5a.py`, `table7.py` | Tables 1, 2, 3, 5A, 7 → `output/tables/` |
| 9 | `src/writeup_tables.py`, `src/writeup_differences_pdf.py` | "ours vs paper" tables, the Equation 13 slope, large-cap ANN, and a summary of differences → `output/writeup_package/` |

`src/signals.py` holds the shared same-month and other-month signal construction. Each script's docstring cites the passages of the paper it follows and lists its options. Table 3 is the slowest step, because it runs daily regressions over 54 years.

`src/validation/` holds the checks used to settle details the paper does not state:

- `digitize_paper_fig4.py` reads the published Figure 4 so it can be compared numerically.
- `table2_checks.py` and `table3_sweep.py` test alternative window and sample rules against the published numbers.

### Results

The finished results are in `output/`. `output/writeup_package/README.txt` lists every figure and table, how close each is to the paper, and the choices the paper leaves unstated. In short:

- Tables 2, 3, 5A and 7 match closely: root-mean-square gaps in slopes ×100 run from 0.04 to 0.53, and every Table 7 Panel A number is within 0.02.
- Figure 4 Panel A has a correlation of 0.996 with the published figure.
- The adding-up slope is −0.054, against the paper's −0.057.
- The main gap is Table 1's industry columns. Our seasonal slopes there are about 20% smaller, with the same signs and significance.
