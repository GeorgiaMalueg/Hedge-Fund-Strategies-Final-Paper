"""Build clean 'ours vs paper' tables for the write-up (output/writeup_package/tables/).

Each cell is 'slope (t)'; every column of the paper's table appears twice: Ours, then Paper.
Run: .venv/bin/python src/writeup_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "writeup_package" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
REF = ROOT / "data" / "reference"
TAB = ROOT / "output" / "tables"
LAB = {"logme": "log(ME)", "logbm": "log(BE/ME)", "r1": "r1", "r12_2": "r12,2", "r60_13": "r60,13",
       "same": "Same-month return", "other": "Other-month return", "mood": "Mood beta"}


def cell(b, t):
    if pd.isna(b):
        return ""
    return f"{b:.2f} ({t:.2f})".replace("-", "−")


def regression_table(ours_f, ref_f, colnames, out_name, note):
    o = pd.read_csv(ours_f).set_index(["var", "stat"])
    r = pd.read_csv(ref_f).set_index(["var", "stat"])
    rows = []
    for v in [x for x in LAB if (x, "b") in r.index]:
        row = {"Variable": LAB[v]}
        for i, name in enumerate(colnames, start=1):
            c = f"c{i}"
            row[f"{name} – ours"] = cell(o.loc[(v, "b"), c], o.loc[(v, "t"), c])
            row[f"{name} – paper"] = cell(r.loc[(v, "b"), c], r.loc[(v, "t"), c])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / out_name, index=False)
    (OUT / out_name.replace(".csv", "_NOTE.txt")).write_text(note)
    return df


def main():
    t1cols = ["(1) All stocks", "(2) All stocks", "(3) All stocks", "(4) All-but-microcaps",
              "(5) All-but-microcaps", "(6) All-but-microcaps", "(7) Industries", "(8) Industries",
              "(9) Industries"]
    regression_table(TAB / "table1.csv", REF / "kln_table1.csv", t1cols, "Table1_ours_vs_paper.csv",
                     "Table 1: Fama-MacBeth slopes x100 (t-statistics), Jan 1963-Dec 2016. Ours vs the paper.")
    t5cols = ["(1) All stocks, all months", "(2) All stocks, Jan/Mar/Sep/Oct", "(3) All stocks, other months",
              "(4) All stocks, + mood beta", "(5) Non-microcaps, all months", "(6) Non-microcaps, Jan/Mar/Sep/Oct",
              "(7) Non-microcaps, other months", "(8) Non-microcaps, + mood beta"]
    regression_table(TAB / "table5a.csv", REF / "kln_table5a.csv", t5cols, "Table5A_ours_vs_paper.csv",
                     "Table 5 Panel A: mood months and mood betas, Fama-MacBeth slopes x100 (t), 1963-2016.")

    # Table 2 and Table 3: years x {all, same, other, same-other}
    for ours_f, ref_f, out, panels in (
            (TAB / "table2.csv", REF / "kln_table2.csv", "Table2_ours_vs_paper.csv",
             {"stocks": "All stocks", "nonmicro": "All-but-microcaps", "industries": "48 industries"}),
            (TAB / "table3.csv", REF / "kln_table3.csv", "Table3_ours_vs_paper.csv", {"daily": "Daily returns"})):
        o = pd.read_csv(ours_f)
        r = pd.read_csv(ref_f)
        if "panel" not in o:
            o.insert(0, "panel", "daily")
        o["years"] = o["years"].astype(str)
        r["years"] = r["years"].astype(str)
        rows = []
        for p, plab in panels.items():
            for _, ro in o[o.panel == p].iterrows():
                rr = r[(r.panel == p) & (r.years == ro.years)].iloc[0]
                row = {"Panel": plab, "Years back": ro.years.replace("-", "–")}
                for k, klab in (("all", "All months"), ("same", "Same-month"), ("other", "Other-month"),
                                ("diff", "Same − Other")):
                    row[f"{klab} – ours"] = cell(ro[f"{k}_b"], ro[f"{k}_t"])
                    row[f"{klab} – paper"] = cell(rr[f"{k}_b"], rr[f"{k}_t"])
                rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / out, index=False)

    # Table 7 Panel A
    o = pd.read_csv(TAB / "table7_panelA.csv").set_index("factor")
    r = pd.read_csv(REF / "kln_table7_panelA.csv").set_index("factor")
    rows = []
    for f in r.index:
        rows.append({"Factor": f, "Name": o.loc[f, "name"],
                     "Mean % – ours": f"{o.loc[f, 'mean']:.2f}", "Mean % – paper": f"{r.loc[f, 'mean']:.2f}",
                     "SD % – ours": f"{o.loc[f, 'sd']:.2f}", "SD % – paper": f"{r.loc[f, 'sd']:.2f}",
                     "t – ours": f"{o.loc[f, 't']:.2f}", "t – paper": f"{r.loc[f, 't']:.2f}"})
    pd.DataFrame(rows).to_csv(OUT / "Table7A_factor_returns_ours_vs_paper.csv", index=False)

    # Table 7 Panel B: lower triangle, 'ours / paper'
    o = pd.read_csv(TAB / "table7_panelB.csv").set_index("factor")
    r = pd.read_csv(REF / "kln_table7_panelB.csv").set_index("factor")
    fs = list(r.index)
    tri = pd.DataFrame("", index=fs, columns=fs)
    for i, a in enumerate(fs):
        for j, b in enumerate(fs[: i + 1]):
            tri.loc[a, b] = "1" if a == b else f"{o.loc[a, b]:.2f} / {r.loc[a, b]:.2f}".replace("-", "−")
    tri.index.name = "Correlation (ours / paper)"
    tri.to_csv(OUT / "Table7B_correlations_ours_vs_paper.csv")

    # Figure data
    f4 = pd.read_csv(TAB / "figure4_covariances.csv")
    dig = pd.read_csv(REF / "kln_fig4_digitized.csv")
    pd.DataFrame({"lag_months": f4.k, "years": (f4.k / 12).round(3),
                  "PanelA_cov_x1e4_ours": (1e4 * f4.cov_later).round(3),
                  "PanelA_cov_x1e4_paper_digitized": dig.paperA.round(3),
                  "PanelB_cumsum_x1e4_ours": (1e4 * f4.cumsum_later).round(3),
                  "PanelB_cumsum_x1e4_paper_digitized": dig.paperB.round(3)}
                 ).to_csv(OUT / "Figure4_data.csv", index=False)
    f1 = pd.read_csv(TAB / "figure1_slopes.csv")
    pd.DataFrame({"lag_months": f1.k, "years": (f1.k / 12).round(3),
                  "slope_x100": (100 * f1.b_all).round(3), "t_stat": f1.t_all.round(2)}
                 ).to_csv(OUT / "Figure1A_data.csv", index=False)

    # Other results used in the slides
    f = pd.read_parquet(ROOT / "data/processed/seasonal_factors.parquet")
    f = f[(f.ym >= 196301) & (f.ym <= 201612)]
    lc = 100 * (f.ANN_BH - f.ANN_BL)
    pd.DataFrame([
        {"Result": "Adding-up slope, eq. (13): avg return in month m on sum of other 11 months",
         "Ours": "−0.054", "Paper": "−0.057 (simulated perfect reversal: −0.061)",
         "Notes": "Stocks with 10+ years of data, returns demeaned across stocks, 1963–2016"},
        {"Result": "Large-cap ANN (big-stock half of the ANN 2x3 sort), % per month",
         "Ours": f"{lc.mean():.2f} (t {lc.mean() / (lc.std(ddof=1) / np.sqrt(len(lc))):.2f})",
         "Paper": "not reported", "Notes": "Our addition; same construction as Vic's large-cap ANN"},
    ]).to_csv(OUT / "Other_results.csv", index=False)
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
