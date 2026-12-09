"""Render input | output@512 | output@1024 rows for visual cataloguing, 6 sketches per page.

Usage: python review_grid.py <baseline results dir> <out dir>
Expects <dir>/images/*.png and <dir>/out_<res>/svg_full/<stem>_final.svg.
"""
import io, sys
from pathlib import Path
import cairosvg
from PIL import Image, ImageDraw

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
CELL, PER_PAGE, RES = 380, 6, (512, 1024)


def fit(im):
    im = im.convert("RGB")
    im.thumbnail((CELL - 10, CELL - 30))
    cell = Image.new("RGB", (CELL, CELL), "white")
    cell.paste(im, ((CELL - im.width) // 2, 25 + (CELL - 30 - im.height) // 2))
    return cell


def render_svg(path):
    if not path.exists():
        return None
    png = cairosvg.svg2png(url=str(path), output_width=1024, background_color="white")
    return Image.open(io.BytesIO(png))


images = sorted((root / "images").glob("*.png"))
missing = []
for page in range(0, len(images), PER_PAGE):
    batch = images[page:page + PER_PAGE]
    sheet = Image.new("RGB", (CELL * 3, CELL * len(batch)), "white")
    d = ImageDraw.Draw(sheet)
    for r, img in enumerate(batch):
        cols = [Image.open(img)]
        for res in RES:
            svg = render_svg(root / f"out_{res}" / "svg_full" / f"{img.stem}_final.svg")
            if svg is None:
                missing.append(f"{img.stem}@{res}")
            cols.append(svg)
        labels = [f"{page + r + 1}. {img.stem[:40]}", "out @512", "out @1024"]
        for c, (im, lab) in enumerate(zip(cols, labels)):
            if im is not None:
                sheet.paste(fit(im), (c * CELL, r * CELL))
            else:
                d.text((c * CELL + 10, r * CELL + 150), "NO OUTPUT", fill="red")
            d.text((c * CELL + 6, r * CELL + 4), lab, fill="black")
            d.rectangle([c * CELL, r * CELL, (c + 1) * CELL - 1, (r + 1) * CELL - 1], outline="#bbb")
    sheet.save(out / f"page_{page // PER_PAGE + 1:02d}.png")

print(f"{len(images)} sketches, {(len(images) + PER_PAGE - 1) // PER_PAGE} pages -> {out}")
print("missing outputs:", missing or "none")
