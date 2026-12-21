# Sketched geometry in make_rough.py — design (short)

Date: 2026-12-18. Status: draft for approval. Option A chosen by Rotem.

**Intent.** Synthetic rough sketches still look like CAD with noisy line texture: perfectly parallel
lines, true ellipses, exact proportions. Real CADSketchNet sketches differ mainly in large-scale
geometry. Make the large-scale geometry imprecise too, without breaking the training pairs.

**Approaches.** (A, chosen) Two levels: large-scale imprecision is applied to the geometry itself, so
both the rough sketch and its target SVG get it; small-scale stroke noise (styles 04–07) stays
sketch-only, inside the ~4.5 px target band. The vectorizer learns to trace what was drawn; fixing
the imprecision is cadification's job, with the exact primitives (exporter JSON) as its ground truth.
(B, rejected) Keep the exact target and widen Deep Sketch Vectorization's target band to 15+ px:
makes the vectorizer beautify (cadification's job) and stretches its distance-field targets beyond
what they are built for.

**Design.**
- New option `--sketch-geometry` (off by default, so existing runs reproduce). Per drawing, after
  fitting to the canvas and before writing `svg/<name>.svg` and rendering any style, the strokes are
  distorted by:
  1. a smooth global warp: a low-frequency displacement field (a few random Gaussian bumps),
     amplitude about 1–2.5% of the drawing's size (≈ 6–15 px at 768 px), so proportions drift and
     edges that should be parallel no longer are;
  2. per open stroke, a bow: a smooth sideways bulge that is zero at both ends, peak up to about 2%
     of the stroke's length (capped at 8 px);
  3. per closed loop (circles, ellipses), lumpiness: 2–4 smooth lobes, amplitude about 3–6% of the
     loop's size, plus a slight change of aspect ratio.
  All three keep shared endpoints shared (the warp is one continuous field; bows vanish at the ends;
  loops have no ends), so the target still has connected corners and junctions.
- The target SVG is written from the distorted polylines (`M … L …` paths), so `svg/` and every
  `png/<style>/` agree; style 00 shows the distorted target cleanly.
- `index_<shard>.csv` gains the canvas transform (scale, x offset, y offset), the distortion seed and
  a `sketch_geometry` flag, so each drawing can be mapped back to its exact exporter JSON for
  cadification training.

**Checks.** Tests: shared endpoints stay shared; displacement stays within its bounds; targets and
renders agree; default runs are byte-identical to before. Visual: clean, distorted target and
style 07 side by side next to real CADSketchNet sketches, tuned by eye before any cluster run.

**Left to the builder.** Exact bump counts and amplitudes within the ranges above, chosen from the
side-by-side check and recorded in the README.
