"""Stroke-appearance variants of the sample, to separate stroke width/darkness from drawing scale.

Usage: python make_variants.py <run dir with images/>
  images_dark:       grey strokes darkened to near-black (gamma 3: centre grey 112 -> ~21)
  images_thick_dark: strokes widened by one pixel on each side (~2.4 -> ~4.4 px at 2048), then darkened
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import grey_erosion

root = Path(sys.argv[1])
for name in ("images_dark", "images_thick_dark"):
    (root / name).mkdir(exist_ok=True)
for f in sorted((root / "images").glob("*.png")):
    g = np.asarray(Image.open(f).convert("L")).astype(float)
    dark = 255 * (g / 255) ** 3
    thick = 255 * (grey_erosion(g, size=(3, 3)) / 255) ** 3
    Image.fromarray(dark.astype(np.uint8)).save(root / "images_dark" / f.name)
    Image.fromarray(thick.astype(np.uint8)).save(root / "images_thick_dark" / f.name)
print("done")
