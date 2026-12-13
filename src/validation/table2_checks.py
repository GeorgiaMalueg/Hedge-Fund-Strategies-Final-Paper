"""Robustness checks: which reading of the paper's (unstated) details best matches Table 2?

Each variant changes one thing relative to the baseline (full-window rule,
signals from universe returns, demeaning across all stocks, our own NYSE p20):
  demean_nonmicro   all-but-microcaps panel: demean past returns across non-microcaps only
  sig_common_any    signals use returns of ordinary common shares on any exchange
  sig_all_crsp      signals use every CRSP return for the stock (no filters)
  p20_french        microcap cutoff from Ken French's NYSE ME breakpoints
  delist_proxy      crude delisting proxy (-30% NYSE/Amex, -55% Nasdaq in the month
                    after a stock's last return if it ended below $5 before 2020)

Run: .venv/bin/python src/validation/table2_checks.py --panel data/processed/crsp_monthly_prelim.parquet
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import table2 as t2  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CELLS = [("stocks", "1", "all"), ("stocks", "1", "other"), ("stocks", "2-5", "all"), ("stocks", "2-5", "other")]


def frame(R, nonmicro, rule="full", panels=("stocks", "nonmicro"), **kw):
    parts = []
    if "stocks" in panels:
        parts.append(t2.to_frame(t2.run(R, None, rule, R_sig=kw.get("R_sig")), "stocks"))
    if "nonmicro" in panels:
        parts.append(t2.to_frame(t2.run(R, nonmicro, rule, R_sig=kw.get("R_sig"),
                                        demean_over_sample=kw.get("demean_over_sample", False)), "nonmicro"))
    return pd.concat(parts, ignore_index=True)


def score(name, ours):
    f = t2.fit(ours)
    ref = pd.read_csv(t2.REF, dtype={"years": str}).set_index(["panel", "years"])
    o = ours.set_index(["panel", "years"])
    cells = {f"{p}:{y}:{s}": round(o.loc[(p, y), f"{s}_b"] - ref.loc[(p, y), f"{s}_b"], 2)
             for p, y, s in CELLS if (p, y) in o.index}
    rows = []
    for _, r in f.iterrows():
        rows.append({"variant": name, "panel": r["panel"], "RMSE_b": round(r["RMSE_b"], 3),
                     "mean_err_b": round(r["mean_err_b"], 3), "max_abs_err_b": round(r["max_abs_err_b"], 2)})
    return rows, cells


def delist_proxy_panel(panel: Path) -> Path:
    p = pd.read_parquet(panel)
    u = p[p["in_universe"] & p["ret"].notna()]
    last = u.sort_values("ym").groupby("permno").tail(1)
    cand = last[(last["ym"] < 202012) & (last["prc"].abs() < 5)].copy()
    y, m = cand["ym"] // 100, cand["ym"] % 100 + 1
    cand["ym"] = np.where(m > 12, (y + 1) * 100 + 1, y * 100 + m)
    cand["ret"] = np.where(cand["exchcd"].isin([1, 2]), -0.30, -0.55)
    cand["me"] = np.nan
    # In CRSP the delisting month usually already has a row with a missing return (the
    # delisting return lives in the separate delisting file): fill that row; else append one.
    key = ["permno", "ym"]
    p = p.merge(cand[key + ["ret"]].rename(columns={"ret": "proxy"}), on=key, how="left")
    fill = p["ret"].isna() & p["proxy"].notna()
    p.loc[fill, "ret"] = p.loc[fill, "proxy"]
    have = cand.set_index(key).index.isin(p.set_index(key).index)
    p = pd.concat([p.drop(columns="proxy"), cand[~have]], ignore_index=True)
    print(f"delist proxy: filled {fill.sum():,} existing delisting-month rows, appended {(~have).sum():,}")
    out = Path(tempfile.gettempdir()) / "crsp_monthly_prelim_delistproxy.parquet"
    p.to_parquet(out, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=ROOT / "data/processed/crsp_monthly_prelim.parquet")
    a = ap.parse_args()
    R, nonmicro, x = t2.stock_inputs(a.panel, extra=True)

    # NYSE breakpoint check against Ken French
    fr = pd.read_parquet(ROOT / "data/raw/french/me_breakpoints__monthly.parquet").set_index("date")["p20"]
    fr = fr.reindex(t2.MONTHS).to_numpy()
    ok = np.isfinite(fr) & np.isfinite(x["p20"])
    ratio = x["p20"][ok] / fr[ok]
    print(f"Our NYSE p20 / French p20: median {np.median(ratio):.4f}, 5th-95th pct "
          f"{np.percentile(ratio, 5):.3f}-{np.percentile(ratio, 95):.3f}")
    nonmicro_fr = x["ME"] >= fr[:, None]

    variants = [
        ("baseline", frame(R, nonmicro)),
        ("demean_nonmicro", frame(R, nonmicro, panels=("nonmicro",), demean_over_sample=True)),
        ("sig_common_any", frame(R, nonmicro, R_sig=x["R_common_any_exch"])),
        ("sig_all_crsp", frame(R, nonmicro, R_sig=x["R_all_crsp"])),
        ("p20_french", frame(R, nonmicro_fr, panels=("nonmicro",))),
    ]
    del x
    Rd, nonmicro_d = t2.stock_inputs(delist_proxy_panel(a.panel))
    variants.append(("delist_proxy", frame(Rd, nonmicro_d)))

    rows, cell_rows = [], []
    for name, ours in variants:
        r, c = score(name, ours)
        rows += r
        if c:
            cell_rows.append({"variant": name, **c})
        ours.round(4).to_csv(ROOT / "output" / "tables" / f"table2_check_{name}_prelim.csv", index=False)
    print("\nFit vs published Table 2 (slopes x100; baseline = full-window rule):")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nErrors in the four worst baseline cells (ours - paper):")
    print(pd.DataFrame(cell_rows).to_string(index=False))


if __name__ == "__main__":
    main()
