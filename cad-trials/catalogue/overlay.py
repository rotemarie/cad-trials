"""Overlay input ink (grey) and vectorized output (blue) with open stroke ends (red), cropped to the drawing.

Usage: python overlay.py <baseline results dir> <res> <out dir> <stem> [<stem> ...]
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from svgpathtools import svg2paths
from measure_utils import render_aligned, viewbox_width

root, res, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
for stem in sys.argv[4:]:
    inp = Image.open(root / "images" / f"{stem}.png").convert("L")
    w, h = inp.size
    svg = root / f"out_{res}" / "svg_full" / f"{stem}_final.svg"
    o = render_aligned(svg, w, h)
    k = w / viewbox_width(svg)
    i = np.asarray(inp) < 200
    rgb = np.full((h, w, 3), 255, np.uint8)
    rgb[i] = (185, 185, 185)
    rgb[o] = (20, 90, 220)
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    paths, _ = svg2paths(str(svg))
    for p in paths:
        for sub in p.continuous_subpaths():
            if abs(sub.start - sub.end) * k > 2:
                for z in (sub.start, sub.end):
                    x, y = z.real * k, z.imag * k
                    d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(220, 30, 30), width=3)
    ys, xs = np.nonzero(i | o)
    im.crop((max(xs.min() - 30, 0), max(ys.min() - 30, 0), min(xs.max() + 30, w), min(ys.max() + 30, h))).save(out / f"{stem}.png")
print("done")
