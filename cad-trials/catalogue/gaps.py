"""Count unclosed junctions in input vs output with the same raster procedure.

A gap = a stroke end that stops GAP_MIN..GAP_MAX px short of a different connected stroke.
Usage: python gaps.py <baseline results dir> <res> <out csv>
"""
import csv, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import convolve, distance_transform_edt, label
from skimage.morphology import skeletonize
from measure_utils import render_aligned

GAP_MIN, GAP_MAX = 3, 20  # px at input resolution (2048 wide)


def gap_ends(mask):
    sk = skeletonize(mask)
    nbrs = convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    ends = np.argwhere(sk & (nbrs == 1))
    comp, n = label(sk, structure=np.ones((3, 3)))
    gaps = []
    for y, x in ends:
        y0, y1, x0, x1 = max(y - GAP_MAX, 0), y + GAP_MAX + 1, max(x - GAP_MAX, 0), x + GAP_MAX + 1
        win = comp[y0:y1, x0:x1]
        other = (win > 0) & (win != comp[y, x])
        if other.any():
            d = distance_transform_edt(~other)[y - y0, x - x0]
            if GAP_MIN < d <= GAP_MAX:
                gaps.append((y, x))
    return len(ends), gaps


root, res, out_csv = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
rows = []
for img in sorted((root / "images").glob("*.png")):
    inp = np.asarray(Image.open(img).convert("L")) < 200
    h, w = inp.shape
    out = render_aligned(root / f"out_{res}" / "svg_full" / f"{img.stem}_final.svg", w, h)
    ie, ig = gap_ends(inp)
    oe, og = gap_ends(out)
    rows.append({"file": img.stem, "in_ends": ie, "in_gaps": len(ig), "out_ends": oe, "out_gaps": len(og)})

with open(out_csv, "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
ig = np.array([r["in_gaps"] for r in rows]); og = np.array([r["out_gaps"] for r in rows])
print(f"n={len(rows)} gaps per sketch  input median {np.median(ig):.0f} (total {ig.sum()})  output median {np.median(og):.0f} (total {og.sum()})")
print(f"output has more gaps than input in {(og > ig).sum()} sketches, fewer in {(og < ig).sum()}, same in {(og == ig).sum()}")
for r in sorted(rows, key=lambda r: r["in_gaps"] - r["out_gaps"])[:5]:
    print("most added:", r)
