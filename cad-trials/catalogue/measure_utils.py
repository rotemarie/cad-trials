import io, re
import numpy as np
import cairosvg
from PIL import Image


def _viewbox(svg):
    w, h = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg.read_text()[:2000]).groups()
    return float(w), float(h)


def viewbox_width(svg):
    return _viewbox(svg)[0]


def render_aligned(svg, w, h):
    """Rasterize output ink onto the input's pixel grid (boolean mask)."""
    # The model pads the output frame (e.g. 1920x976 -> 1024x512), so scale by width only.
    vb_w, vb_h = _viewbox(svg)
    png = cairosvg.svg2png(url=str(svg), output_width=w, output_height=round(vb_h * w / vb_w),
                           background_color="white")
    full = np.asarray(Image.open(io.BytesIO(png)).convert("L")) < 200
    out = np.zeros((h, w), bool)
    out[:min(h, full.shape[0])] = full[:h]
    return out
