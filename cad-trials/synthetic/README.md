# Synthetic rough sketches for fine-tuning Deep Sketch Vectorization

`make_rough.py` replaces the repo's Illustrator brush step (`dataset/AI_add_brushes.jsx`),
which needs an Adobe Illustrator license we don't have. Source drawings: CAD-VGDrawing
`svg_raw` (Drawing2CAD release, 157,591 DeepCAD models × 4 views, clean SVG).

## What the original step does (checked in the repo source)

- Applies one of 7 brush styles with a random stroke width per path, then exports an
  anti-aliased RGBA PNG at the SVG's own pixel size. **Geometry is never changed.**
- Training (`dataset/s1_sketchy.py`) reads `svg/<name>.svg`, `gt/<name>.npz` and
  `png/<style>/<name>.png`, asserts PNG size == SVG `width`/`height`, crops 256 px patches,
  and adds paper texture, JPEG compression, flips and rotation itself.

## What ours does

- Fits each drawing so its long side fills 60–90% of a **768 px** canvas, the operating size
  chosen in the catalogue, with a random offset. Drops slivers (short/long side < 0.1) and drawings with
  fewer than 2 strokes.
- Writes the clean drawing to `svg/` at canvas coordinates (the training code ignores `viewBox`).
- Renders 7 styles to `png/00`–`png/06`:

| Folder | Style |
|---|---|
| 00 | clean pen |
| 01 | pencil, strong grain |
| 02 | tapered pen (pressure falls off at ends) |
| 03 | tablet: solid dark-grey ~1 px with light grain, matched to CADSketchNet at 768 px |
| 04 | tablet + wobble (≤2 px) + overshoot up to 8 px / undershoot up to 3 px at line ends |
| 05 | tablet + partially retraced (doubled) strokes, 0.6–2 px apart |
| 06 | tablet + small breaks (2–6 px) |

  Strokes are split at sharp corners with probability 0.6, mimicking pen lifts, so over- and
  undershoots also happen at corners.
- Training targets always come from the clean SVG, so styles 04–06 teach the model to snap back
  to the clean line: close small gaps, trim overshoots, merge doubled lines. These are the failures
  found in `../catalogue/README.md`.
- Output names are 7-digit integers, because the repo's `utils/ndc_tools.py` parses names with `int()`.
  `index_<shard>.csv` maps each number to its CAD-VGDrawing source.
- Deterministic: the same seed gives byte-identical output.

## Checks done (19 mixed-view drawings)

- Every style covers ≥ 99.7% of the clean drawing within 3 px, and at most 0.03% of the ink lies more
  than 4 px from it.
- Visual comparison with a real CADSketchNet sketch at 768 px:
  ![synthetic vs real](../envs/assets/synthetic_vs_real.png)
  (left: real CADSketchNet; then styles 03, 04, 05). Stroke appearance matches. Real sketches
  are still geometrically rougher overall (lumpier ellipses, larger wobble) than style 04.
- Cost: ~0.4 s and ~145 KB per drawing (all 7 styles).

## Usage

```bash
python make_rough.py <svg_raw dir> <repo>/data/full --n 40000 --shard K --nshards N
```

Then, from the repo, the ground-truth steps as in its README (paths are fixed relative to `utils/`):

```bash
python dataset/junction_detection.py data/full/svg -o data/full/keypt -x
cd utils && python ndc_tools.py          # writes data/full/gt, uses 32 processes
```
