"""Search the unstated window details of Table 3 against the published numbers.

Loads the daily data once, then runs variants of the window definition:
  * year-1 skip: how many of the most recent trading days year 1 leaves out
  * unit: calendar years vs 252-trading-day years
  * shift: whether the longer windows move back by the same skip
  * history rule: every day present (full) vs >= 95% of days (p95)

Run: .venv/bin/python src/validation/table3_sweep.py   (~15 min)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import table3 as t3  # noqa: E402

REF = pd.read_csv(t3.REF, dtype={"years": str}).set_index("years")
SIGS = ["all", "same", "other", "diff"]


def score(res, windows):
    e = np.array([res[(y, s)][0] - REF.loc[y, f"{s}_b"] for y in windows for s in SIGS])
    return np.sqrt(np.mean(e ** 2)), np.abs(e).max()


def cells(res, y):
    return " ".join(f"{res[(y, s)][0]:6.2f}" for s in SIGS) + "  | paper " + " ".join(f"{REF.loc[y, f'{s}_b']:6.2f}" for s in SIGS)


def main():
    P = t3.prepare(t3.load_daily(), "exclude")
    rows = []

    print("\n== Year-1 window: trading days skipped at the recent end (calendar-year windows)")
    for skip in [0, 1, 2, 3, 4, 5, 7, 10, 15, 21]:
        r = t3.run_days(P, "full", skip=skip, only=["1"])
        rmse, mx = score(r, ["1"])
        rows.append(("year1", f"skip={skip}", rmse, mx))
        print(f"  skip {skip:2d}: year-1 RMSE {rmse:.2f}  | ours {cells(r, '1')}")
    best_skip = min((x for x in rows if x[0] == "year1"), key=lambda x: x[2])[1].split("=")[1]
    best_skip = int(best_skip)

    print(f"\n== Full table variants (year-1 skip = {best_skip} trading days)")
    variants = {
        "calendar years": dict(unit="cal", skip=best_skip),
        "252-trading-day years": dict(unit="td", skip=best_skip),
        "calendar years, all windows shifted by skip": dict(unit="cal", skip=best_skip, shift=True),
        "calendar years, >=95% of days": dict(unit="cal", skip=best_skip, rule="p95"),
        "current default (year 1 ends 7 calendar days back)": dict(unit="cal", y1="week"),
    }
    for name, kw in variants.items():
        rule = kw.pop("rule", "full")
        r = t3.run_days(P, rule, **kw)
        rmse, mx = score(r, list(t3.DAY_WINDOWS))
        print(f"  {name:52s} RMSE {rmse:.2f} max {mx:.2f}")
        for y in t3.DAY_WINDOWS:
            print(f"      {y:>5}: {cells(r, y)}")


if __name__ == "__main__":
    main()
