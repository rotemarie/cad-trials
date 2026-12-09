"""Count false connectors: short output strokes whose midpoint lies off the drawn ink.

Usage: python short_strokes.py <baseline results dir> <setting> [<setting> ...]
Fragments of real strokes lie on the ink; connectors bridging two nearby lines cross blank paper.
Lengths and distances are in input pixels (strokes are ~2.4 px wide at 2048).
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from svgpathtools import svg2paths
from measure_utils import viewbox_width

MAX_LEN, OFF_INK = 25, 3
root = Path(sys.argv[1])
dist = {}
for img in sorted((root / "images").glob("*.png")):
    g = np.asarray(Image.open(img).convert("L"))
    dist[img.stem] = (distance_transform_edt(g >= 200), g.shape[1])
for setting in sys.argv[2:]:
    counts = []
    for stem, (d, w) in dist.items():
        svg = root / f"out_{setting}" / "svg_full" / f"{stem}_final.svg"
        k = w / viewbox_width(svg)
        paths, _ = svg2paths(str(svg))
        n = 0
        for p in paths:
            for sub in p.continuous_subpaths():
                if 0 < sub.length() * k < MAX_LEN:
                    m = sub.point(0.5) * k
                    y, x = min(int(m.imag), d.shape[0] - 1), min(int(m.real), d.shape[1] - 1)
                    n += d[y, x] > OFF_INK
        counts.append(n)
    c = np.array(counts)
    print(f"{setting:24s} false connectors total {c.sum():4d}  sketches with any: {(c > 0).sum()}")
