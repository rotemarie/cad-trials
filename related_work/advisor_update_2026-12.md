# Update for Andrei: December 2026

Pipeline, unchanged: **freehand sketch → vectorization (Deep Sketch Vectorization) → cadification
(2D parametric CAD)**, tested on real CADSketchNet sketches. Since last time I worked on stage 1:
what it gets wrong on real mechanical sketches, and how to fine-tune it. Short version:

- There's no real hand-drawn ↔ clean paired data anywhere, so fine-tuning has to use synthetic
  pairs. That's also what the CADSketchNet group did.
- Off the shelf, the vectorizer is accurate, but it outputs unconnected strokes and gets tangled
  where lines are drawn close together.
- The input size matters a lot. 768 px is the best setting; 512 and 1024 each fail differently.
- I built a synthetic training-data generator and checked that fine-tuning from the released
  model is possible. I stopped before spending GPU time on it, to check with you first.

---

## 1. The paired-data question is settled: synthetic pairs

I had hoped to fine-tune on CADSketchNet's hand-drawn sketches paired with SketchCleanNet's clean
traced versions. **No such pairing exists.** Neither release maps a hand-drawn sketch to its clean
version, and reading the papers shows SketchCleanNet and SketchCleanGAN (same group) never used
one: they trained on *computer-generated* rough sketches paired with the hand traces. Real hand-drawn
sketches only appear for testing.

So we follow their precedent: **train on synthetic pairs, test on real sketches.**

Clean source drawings: **CAD-VGDrawing** (released with Drawing2CAD). 157k DeepCAD models, each with
4 clean SVG views (front, top, right, and an oblique 3D view like CADSketchNet's). Caveat: DeepCAD
parts are simple extrusions: no gears, fillets or cast shapes, and at most ~100 line segments per
drawing. CADSketchNet is more complex. ABC (more complex parts) is the fallback if this turns out to
matter; it would need its own SVG export.

| Real CADSketchNet sketches (test) | CAD-VGDrawing oblique views (training source) |
|---|---|
| ![CADSketchNet](../cad-trials/envs/assets/cadsketchnet_b_random.png) | ![CAD-VGDrawing](../cad-trials/envs/assets/cadvgdrawing_random.png) |

## 2. Baseline: what the vectorizer gets wrong on real sketches (RQ1)

84 real CADSketchNet sketches, 2 from each of the 42 categories, released model, no retraining.
Measured against the drawing itself, since there's no ground truth.

**What works:**
- It keeps ≥ 99.3% of the drawn ink and invents almost none. No strokes are lost or made up.
- It closes about half of the gaps already in the hand drawings: 1,003 → 489 at 512 px.

![Input vs vectorized output](../cad-trials/envs/assets/fig_vectorization_example.png)

In the overlays below: **grey** = drawn ink, **blue** = vectorized output, **red circles** = stroke
ends that don't connect to anything.

**What fails:**
1. **No connectivity.** Strokes are split at every corner and junction into pieces that touch
   but aren't linked. Cadification will have to rebuild which strokes meet (coincidence).
2. **Close parallel lines get tangled:** short false connectors between them, merges, breaks.
3. **Concentric circles merge.** The worst case for mechanical parts: ring-and-hole bolt holes
   get bridged, and the hole turns into a polygon.
4. **Sketch imprecision passes straight through** (wobble, overshoots, doubled strokes). That's
   expected from a vectorizer, and it's cadification's job.

| 1. Split at every corner | 2. Close lines tangled | 3. Bolt holes merged (512 px) |
|---|---|---|
| ![split corners](../cad-trials/envs/assets/catalogue512_split_corners.png) | ![close parallel](../cad-trials/envs/assets/catalogue512_close_parallel.png) | ![concentric 512](../cad-trials/envs/assets/catalogue512_concentric_holes.png) |

**Input size is the main control.** Same sketches at different sizes:

| Input size | Junction gaps (drawings have 1,003) | Close lines / concentric circles |
|---|---|---|
| 512 px (default) | 489 | joined by false connectors |
| **768 px** | **649** | **kept separate, correct** |
| 1024 px | 1,600 | correct, but long strokes break apart |

I tested whether the 1024 problem was stroke thickness or darkness: heavier strokes made it *worse*
(3,116 gaps). So it's the drawing's scale in pixels, not stroke appearance. **768 px is the operating
point.** Caveat: false connectors are judged from overlays of the 4 sketches where they appeared; my
automatic count of them wasn't reliable.

![Same oil pan at three input sizes](../cad-trials/envs/assets/fig_input_size_comparison.png)

Same bolt-hole plate at 768 px. All rings and holes come out correctly (compare with failure 3 above):

![Bolt holes at 768 px](../cad-trials/envs/assets/catalogue768_concentric_holes.png)

## 3. Synthetic training data: built and checked

The repo makes its rough training sketches with an Adobe Illustrator script, and we have no license.
I read what it does (brush style and stroke width only, never the geometry) and wrote a replacement:

- Each CAD-VGDrawing SVG is fitted to a 768 px canvas and rendered in 7 styles: clean pen, grainy
  pencil, tapered pen, and four "tablet" styles matched to CADSketchNet strokes. The tablet styles add
  wobble, overshoot/undershoot at line ends, doubled strokes, and small breaks.
- Training targets always come from the clean SVG. So the rough styles teach the model to close gaps,
  trim overshoots and merge doubled strokes, which are the failures above.
- Checks: every style stays within 3 px of the clean drawing; strokes look like real CADSketchNet
  strokes at the same scale; output is reproducible. Real sketches are still rougher in overall shape
  (lumpier ellipses, bigger wobble) than the synthetic ones.
- Cost: ~0.4 s per drawing. 30–40k drawings is a few CPU-hours.

The 7 styles on one drawing (top), and zoomed (bottom):

![Synthetic styles](../cad-trials/envs/assets/fig_synthetic_styles.png)

A real CADSketchNet sketch (left) next to tablet styles 3, 4 and 5 at the same scale:

![Synthetic vs real](../cad-trials/envs/assets/synthetic_vs_real.png)

**Fine-tuning is feasible:** the repo's end-to-end training stage loads the released weights, so we
can start from them rather than from scratch.

## 4. Proposal updates

- Stage 1 is now: catalogue (baseline) → fine-tune on synthetic pairs → catalogue again on the same
  84 sketches. RQ1 now also asks how much fine-tuning helps.
- Added SketchCleanNet/SketchCleanGAN (the synthetic-pair precedent) and **CLR-Wire** (SIGGRAPH 2025)
  to related work. CLR-Wire generates 3D curve wireframes and can take a sketch as input, but it
  reduces the sketch to one global feature and only follows its overall structure. That supports
  doing 2D directly. Its curves + adjacency-list representation is a good model for the learned
  cadification option, since it handles the connectivity problem from finding 1.

## 5. Questions for you

1. **Is fine-tuning stage 1 worth the GPU time,** or should I use the released model at 768 px and
   move to cadification, the actual contribution? My plan: one timeboxed fine-tuning round, and if it
   doesn't clearly reduce the failures, move on.
2. **Is CAD-VGDrawing enough** as the source of clean drawings, given it's simpler than CADSketchNet?
   Or should I export complex ABC parts now?
3. **Where to start cadification:** a geometric fitting baseline (fit lines/arcs/ellipses, infer
   constraints by rules) before any learned model? Finding 1 (no connectivity) suggests the first
   step of either approach is rebuilding the stroke graph.
4. **Evaluation without ground truth:** is the plan (fidelity to the drawn strokes, validity,
   simplicity, plus a small hand-annotated subset) convincing enough for real sketches?

## 6. Next steps

- Generate the synthetic set and training targets on the cluster, then run a short fine-tuning round.
- Rerun the catalogue at 768 px on the same 84 sketches and compare.
- Start cadification with the fitting baseline on stage 1 output.

Everything (scripts, metric tables, write-ups, overlay images) is on GitHub in `rotemarie/cad-trials`:
`cad-trials/catalogue/` and `cad-trials/synthetic/`.
