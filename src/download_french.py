"""Download Ken French Data Library files needed for the KLN replication.

Saves raw zips to data/raw/french/zips/ and parses every section of each CSV
into tidy parquet files under data/raw/french/.

Files and their use:
  F-F_Research_Data_Factors   MKT-RF, SMB, HML, RF  (Tables 7, 8, 9, A1)
  F-F_Momentum_Factor         UMD                   (Tables 7, 8, 9, A1)
  F-F_LT_Reversal_Factor      LTREV                 (Tables 7, 8, 9, A1)
  48_Industry_Portfolios      VW returns, firm size, BE/ME (industry columns of Tables 1, 2)
  ME_Breakpoints              NYSE size percentiles (check our microcap cutoff)
  6_Portfolios_2x3            size x B/M portfolios (check our 2x3 sort code)
  Historical_BE_Data          Davis-Fama-French book equity (pre-Compustat BE)

Run:  .venv/bin/python src/download_french.py
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "french"
ZIPS = OUT / "zips"
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

CSV_FILES = {
    "ff3": "F-F_Research_Data_Factors_CSV.zip",
    "umd": "F-F_Momentum_Factor_CSV.zip",
    "ltrev": "F-F_LT_Reversal_Factor_CSV.zip",
    "ind48": "48_Industry_Portfolios_CSV.zip",
    "me_breakpoints": "ME_Breakpoints_CSV.zip",
    "p6_size_bm": "6_Portfolios_2x3_CSV.zip",
}
DFF_BE = "Historical_BE_Data.zip"


def fetch(name: str) -> bytes:
    ZIPS.mkdir(parents=True, exist_ok=True)
    r = requests.get(BASE + name, timeout=120, headers={"User-Agent": "academic-research-client"})
    r.raise_for_status()
    (ZIPS / name).write_bytes(r.content)
    return r.content


def slug(title: str) -> str:
    """Short file-name-safe section name; footnote-like titles become 'main'."""
    t = re.sub(r"^For portfolios formed in June of year t\s*", "", title.strip())
    t = re.sub(r"\s+Calculated.*$", "", t)
    if not re.match(r"(Average|Number|Sum|Value.Weight|Annual Factors|January)", t, re.I):
        return "main"
    return re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")[:60]


def parse_me_breakpoints(text: str) -> pd.DataFrame:
    """ME_Breakpoints has no header: date, n NYSE firms, then p5..p100 ($ millions)."""
    rows = []
    for line in text.replace("\r", "").split("\n"):
        if re.match(r"^\s*\d{6}\s*,", line):
            cells = [c.strip() for c in line.split(",") if c.strip() != ""]
            rows.append([int(cells[0]), int(cells[1])] + [float(x) for x in cells[2:22]])
    cols = ["date", "n_nyse"] + [f"p{p}" for p in range(5, 101, 5)]
    return pd.DataFrame(rows, columns=cols)


def parse_dff_be(path: Path) -> pd.DataFrame:
    """Davis-Fama-French BE ($ millions).

    Each row: permno, first BE year, last BE year, then 76 values for fiscal
    years 1926..2001 (always starting at 1926; -99.99 = missing).
    """
    recs = []
    for line in path.read_text(encoding="latin-1").splitlines():
        parts = line.split()
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        permno = int(parts[0])
        for k, v in enumerate(parts[3:]):
            be = float(v)
            if be > -99.0:
                recs.append((permno, 1926 + k, be))
    return pd.DataFrame(recs, columns=["permno", "year", "be"])


def parse_sections(text: str) -> dict[str, pd.DataFrame]:
    """Split a French CSV into its sections.

    A section is a header row (first cell empty) followed by rows whose first
    cell is a date (YYYYMM or YYYY). The title is the last non-data text line
    before the header.
    """
    lines = text.replace("\r", "").split("\n")
    sections: dict[str, pd.DataFrame] = {}
    last_text = "main"
    i = 0
    while i < len(lines):
        line = lines[i]
        cells = [c.strip() for c in line.split(",")]
        is_header = len(cells) > 1 and cells[0] == "" and any(cells[1:])
        if not is_header:
            if line.strip() and not re.match(r"^\s*\d{4,6}\s*,", line):
                last_text = line.strip()
            i += 1
            continue
        cols = ["date"] + cells[1:]
        rows = []
        i += 1
        while i < len(lines) and re.match(r"^\s*\d{4,6}\s*,", lines[i]):
            rows.append([c.strip() for c in lines[i].split(",")][: len(cols)])
            i += 1
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=cols)
        freq = "monthly" if len(df["date"].iloc[0]) == 6 else "annual"
        df["date"] = df["date"].astype(int)
        for c in cols[1:]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        # French uses -99.99 / -999 as missing
        df = df.mask(df.isin([-99.99, -999]))
        key = f"{slug(last_text)}__{freq}"
        n = 2
        while key in sections:
            key = f"{slug(last_text)}__{freq}_{n}"
            n += 1
        sections[key] = df
    return sections


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for short, fname in CSV_FILES.items():
        z = zipfile.ZipFile(io.BytesIO(fetch(fname)))
        for member in z.namelist():
            text = z.read(member).decode("latin-1")
            if short == "me_breakpoints":
                df = parse_me_breakpoints(text)
                path = OUT / "me_breakpoints__monthly.parquet"
                df.to_parquet(path, index=False)
                summary.append((path.name, len(df), int(df["date"].min()), int(df["date"].max())))
                continue
            for key, df in parse_sections(text).items():
                path = OUT / f"{short}__{key}.parquet"
                df.to_parquet(path, index=False)
                summary.append((path.name, len(df), int(df["date"].min()), int(df["date"].max())))

    # Davis-Fama-French historical book equity (fixed-width text keyed by PERMNO)
    try:
        z = zipfile.ZipFile(io.BytesIO(fetch(DFF_BE)))
        for member in z.namelist():
            raw = OUT / "dff_be" / Path(member).name
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_bytes(z.read(member))
            if raw.suffix.lower() == ".txt":
                df = parse_dff_be(raw)
                path = OUT / "dff_be__annual.parquet"
                df.to_parquet(path, index=False)
                summary.append((path.name, len(df), int(df["year"].min()), int(df["year"].max())))
    except requests.HTTPError as e:
        print(f"WARNING: could not download {DFF_BE}: {e}")

    print(f"{'file':70s} {'rows':>8s} {'first':>8s} {'last':>8s}")
    for name, n, lo, hi in summary:
        print(f"{name:70s} {n:8d} {lo:8d} {hi:8d}")


if __name__ == "__main__":
    main()
