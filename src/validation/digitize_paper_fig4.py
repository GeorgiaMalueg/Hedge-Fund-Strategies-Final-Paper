"""Digitize the published Figure 4 of KLN so our replication can be compared numerically.

Renders PDF page 22 (Figure 4) at 8x, finds each panel's frame and its tick marks,
and reads the plotted line at every lag k = 1..240:
  * x axis: the year tick marks 1..20 (the axis starts at k = 1, not 0)
  * y axis: the labelled tick marks (Panel A: 3..-2; Panel B: 0..-35)
  * Panel A (jagged line): at each vertex take the top pixel for local peaks,
    the bottom pixel for local troughs, the median otherwise
  * Panel B (smooth line): mean pixel row
  * k = 1..3 sit on the left frame: A(2) and A(3) are read from the frame-adjacent
    columns, B(3) from Panel B, and A(1) = B(3) - A(2) - A(3) (A(1) is clipped in print).
Accuracy is about +/-0.05 in Panel A units and +/-0.2 in Panel B units.

Output: data/reference/kln_fig4_digitized.csv  (k, paperA, paperB; both x 10,000)
Run:    .venv/bin/python src/validation/digitize_paper_fig4.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / "ssrn-3276334.pdf"
OUT = ROOT / "data" / "reference" / "kln_fig4_digitized.csv"


def groups(idx):
    if len(idx) == 0:
        return []
    return [g.mean() for g in np.split(idx, np.where(np.diff(idx) > 2)[0] + 1)]


def panel(dark, band, ylabels):
    sub = dark[band[0]:band[1]]
    cols = np.where(sub.mean(0) > 0.5)[0]
    L, R = cols.min(), cols.max()
    rr = np.where(dark[band[0]:band[1], L:R].mean(1) > 0.9)[0] + band[0]
    T, B = rr.min(), rr.max()
    xt = [x for x in groups(np.where(dark[B - 14:B - 4, L - 5:R + 5].mean(0) > 0.9)[0] + L - 5)
          if x > L + 4][-20:]                      # years 1..20; drop anything touching the left frame
    dx, cx = np.polyfit(xt, np.arange(1, 21), 1)   # year = cx + dx * col
    yt = groups(np.where(dark[T + 4:B - 3, L + 4:L + 12].mean(1) > 0.9)[0] + T + 4)[:len(ylabels)]
    by, ay = np.polyfit(yt, ylabels, 1)            # value = ay + by * row
    zero = -ay / by

    def rows_at(col, margin=30, skip=()):
        r = np.where(dark[T + margin:B - margin, col])[0] + T + margin
        r = r[np.abs(r - zero) > 3]
        for s in skip:
            r = r[np.abs(r - s) > 3]
        return r
    return dict(L=L, R=R, ay=ay, by=by, yt=yt, rows_at=rows_at,
                col=lambda k: (k / 12 - cx) / dx, val=lambda r: ay + by * r)


def main():
    pdf = pdfium.PdfDocument(str(PDF))
    dark = np.asarray(pdf[21].render(scale=8).to_pil().convert("L")) < 128
    H = dark.shape[0]
    A = panel(dark, (int(H * .10), int(H * .33)), [3, 2, 1, 0, -1, -2])
    B = panel(dark, (int(H * .34), int(H * .58)), [0, -5, -10, -15, -20, -25, -30, -35])

    def near(P, k):
        c = int(round(P["col"](k)))
        if c - 1 < P["L"] + 25 or c + 1 > P["R"] - 25:
            return np.array([])
        return np.concatenate([P["rows_at"](x) for x in (c - 1, c, c + 1)])

    mid, lo, hi, vb = (np.full(240, np.nan) for _ in range(4))
    for k in range(1, 241):
        ra, rb = near(A, k), near(B, k)
        if len(ra):
            mid[k - 1], lo[k - 1], hi[k - 1] = A["val"](np.median(ra)), A["val"](ra.max()), A["val"](ra.min())
        if len(rb):
            vb[k - 1] = B["val"](rb.mean())
    va = mid.copy()
    for i in range(1, 239):
        p, n = mid[i - 1], mid[i + 1]
        if np.isfinite([p, n, hi[i]]).all():
            if hi[i] > p and hi[i] > n:
                va[i] = hi[i]
            elif lo[i] < p and lo[i] < n:
                va[i] = lo[i]

    # k = 1..3 against the left frame (tick-mark rows excluded)
    def frame_col(P, k, margin):
        return P["rows_at"](int(round(P["col"](k))), margin=margin, skip=P["yt"])
    va[1] = A["val"](frame_col(A, 2, 3).min())   # top of the steep rise into k=2
    va[2] = A["val"](frame_col(A, 3, 3).min())   # local peak at k=3
    vb[2] = B["val"](frame_col(B, 3, 3).mean())
    va[0] = vb[2] - va[1] - va[2]
    vb[0], vb[1] = va[0], va[0] + va[1]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"k": np.arange(1, 241), "paperA": va.round(3), "paperB": vb.round(3)})
    df.to_csv(OUT, index=False)
    print(f"Saved {OUT.relative_to(ROOT)}; missing A: {df.paperA.isna().sum()}, missing B: {df.paperB.isna().sum()}")
    print(df.set_index("k").loc[[1, 2, 3, 4, 5, 6, 12, 24, 60, 120, 236]].T.round(2).to_string())


if __name__ == "__main__":
    main()
