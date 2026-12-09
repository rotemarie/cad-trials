"""Pick a fixed, category-stratified sample of CADSketchNet hand-drawn sketches.

Usage: python make_sample.py <ESB_Sketches dir> <out dir> [per_category]
"""
import csv, random, shutil, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
per_cat = int(sys.argv[3]) if len(sys.argv) > 3 else 2
random.seed(0)

(out / "images").mkdir(parents=True, exist_ok=True)
rows = []
for cat in sorted(p for p in src.iterdir() if p.is_dir() and not p.name.startswith(".")):
    # The release zip includes macOS "._" metadata files alongside the PNGs.
    files = sorted(f for f in cat.glob("*.png") if not f.name.startswith("._"))
    if not files:
        continue
    for f in random.sample(files, min(per_cat, len(files))):
        # Filenames repeat across categories, so prefix the category.
        name = f"{cat.name.replace(' ', '_')}__{f.name}"
        shutil.copy(f, out / "images" / name)
        rows.append({"file": name, "category": cat.name, "source": f"{cat.name}/{f.name}"})

with open(out / "sample.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "category", "source"])
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} sketches from {len({r['category'] for r in rows})} categories -> {out}")
