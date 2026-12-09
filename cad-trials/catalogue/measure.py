"""Objective baseline measures: input ink vs vectorized output, per sketch.

Usage: python measure.py <baseline results dir> <res> <out csv>
  recall    = share of input ink within TOL px of output ink (low -> strokes dropped)
  precision = share of output ink within TOL px of input ink (low -> spurious strokes)
  near_gaps = open stroke ends that stop short of another stroke (unclosed junctions)
"""
import csv, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from svgpathtools import svg2paths
from measure_utils import render_aligned, viewbox_width

root, res, out_csv = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
TOL, GAP_MIN, GAP_MAX = 6, 2, 20  # px at input resolution

rows = []
for img_path in sorted((root / "images").glob("*.png")):
    svg = root / f"out_{res}" / "svg_full" / f"{img_path.stem}_final.svg"
    inp = np.asarray(Image.open(img_path).convert("L")) < 200
    h, w = inp.shape
    out = render_aligned(svg, w, h)

    d_to_out = distance_transform_edt(~out)
    d_to_in = distance_transform_edt(~inp)
    recall = float((d_to_out[inp] <= TOL).mean()) if inp.any() else 0.0
    precision = float((d_to_in[out] <= TOL).mean()) if out.any() else 0.0

    paths, _ = svg2paths(str(svg))
    scale = w / viewbox_width(svg)
    strokes, ends = [], []
    for p in paths:
        for sub in p.continuous_subpaths():
            if sub.length() == 0:
                continue
            pts = np.array([sub.point(t) for t in np.linspace(0, 1, max(8, int(sub.length() / 2)))]) * scale
            strokes.append(np.c_[pts.real, pts.imag])
            if abs(sub.start - sub.end) * scale > GAP_MIN:
                ends += [(len(strokes) - 1, 0), (len(strokes) - 1, -1)]
    near_gaps = 0
    for si, k in ends:
        e = strokes[si][k]
        others = [s for j, s in enumerate(strokes) if j != si]
        own = strokes[si][8:-8] if len(strokes[si]) > 16 else np.empty((0, 2))
        cand = np.vstack(others + [own]) if others or len(own) else np.empty((0, 2))
        if len(cand):
            d = np.min(np.hypot(*(cand - e).T))
            near_gaps += GAP_MIN < d < GAP_MAX
    rows.append({"file": img_path.stem, "recall": round(recall, 3), "precision": round(precision, 3),
                 "strokes": len(strokes), "open_ends": len(ends), "near_gaps": near_gaps})

with open(out_csv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
r = np.array([x["recall"] for x in rows]); p = np.array([x["precision"] for x in rows])
g = np.array([x["near_gaps"] for x in rows])
print(f"n={len(rows)}  recall median {np.median(r):.3f} min {r.min():.3f}  precision median {np.median(p):.3f} min {p.min():.3f}")
print(f"near_gaps median {np.median(g):.0f}  p90 {np.percentile(g, 90):.0f}  max {g.max()}  sketches with >=5: {(g >= 5).sum()}")
for x in sorted(rows, key=lambda x: x["recall"])[:6]:
    print("low recall:", x)
for x in sorted(rows, key=lambda x: -x["near_gaps"])[:6]:
    print("most gaps:", x)
