"""Structural analysis of a generated_images.png figure (6 runs x 4 datasets grid).

Reports: image size, per-cell non-white ('ink') pixel counts for a 6x4 grid,
and per-cell ink bounding boxes (to characterize content shape/extent).
"""
import sys
import numpy as np
from PIL import Image

path = sys.argv[1]
im = Image.open(path).convert("RGB")
a = np.asarray(im)
h, w, _ = a.shape
print(f"file={path} size={w}x{h}")

ink = (a.min(axis=2) < 240)  # non-near-white pixels (points, text, axes)

n_rows, n_cols = 6, 4
print(f"\nink density per {n_rows}x{n_cols} cell (even split):")
for r in range(n_rows):
    row_counts = []
    for c in range(n_cols):
        ys = slice(int(h * r / n_rows), int(h * (r + 1) / n_rows))
        xs = slice(int(w * c / n_cols), int(w * (c + 1) / n_cols))
        cell = ink[ys, xs]
        row_counts.append(cell.sum())
    print(f"  row {r}: " + " ".join(f"{v:7d}" for v in row_counts))

print("\nink bounding box per cell (x0,y0,x1,y1 within cell; width,height in px):")
for r in range(n_rows):
    for c in range(n_cols):
        ys = slice(int(h * r / n_rows), int(h * (r + 1) / n_rows))
        xs = slice(int(w * c / n_cols), int(w * (c + 1) / n_cols))
        cell = ink[ys, xs]
        if cell.sum() == 0:
            print(f"  cell({r},{c}): EMPTY")
            continue
        yy, xx = np.where(cell)
        x0, x1, y0, y1 = xx.min(), xx.max(), yy.min(), yy.max()
        print(f"  cell({r},{c}): bbox w={x1-x0:4d} h={y1-y0:4d} aspect(w/h)={(x1-x0)/max(y1-y0,1):.2f}")

# Column-level summary: total ink per dataset column
print("\ntotal ink per column (datasets order: circle, dino, line, moons):")
for c in range(n_cols):
    xs = slice(int(w * c / n_cols), int(w * (c + 1) / n_cols))
    print(f"  col {c}: {ink[:, xs].sum()}")