# Piece 1: Vectorizer (Deep Sketch Vectorization)

*Last updated: 2026-12-15*

**Job in the pipeline:** raster freehand sketch → clean vector strokes. Stage 1, shared by everything
downstream.
**Status:** runs on the BGU cluster; baseline measured on 84 real sketches; operating size 768 px
chosen; synthetic fine-tuning data generator built and checked; fine-tuning not yet run.

## Reference

Chuan Yan, Yong Li, Deepali Aneja, Matthew Fisher, Edgar Simo-Serra, Yotam Gingold.
**"Deep Sketch Vectorization via Implicit Surface Extraction."** ACM Transactions on Graphics
(SIGGRAPH 2024). Project page: <https://cragl.cs.gmu.edu/sketchvector/>. Code:
`github.com/Nauhcnay/Deep-Sketch-Vectorization` (MIT). Weights: Hugging Face `waterheater/deepsketch`.
BibTeX key in the proposal: `yan2024deepsketch`.

## The paper, explained

**The problem it solves.** A rough sketch has strokes that wobble, overlap, are drawn twice, or stop
short. Tracing it naively gives several parallel lines where the artist meant one. The goal is the
*intended* centerlines as clean vector curves.

**The idea: treat lines as a surface to extract.** In 3D graphics, a smooth surface can be stored
implicitly as a distance field (each point stores how far it is from the surface) and then extracted
as a mesh with "dual contouring". The paper does the 2D version of this for lines:

1. **Distance field network (stage S1).** For every pixel, predict the *unsigned distance* to the
   nearest intended centerline (a UDF). Doubled or sketchy strokes that mean one line produce one
   valley in this field, so the network does the "what did they mean" part here.
2. **Line reconstruction network (stage S2), neural dual contouring (NDC).** Over a grid of cells, a
   second network decides in which cells the line passes and where exactly inside the cell, then
   connects neighbouring cells into polylines. It also predicts **keypoints** (junctions, endpoints,
   sharp corners) and uses finer sampling where needed, so corners and junctions come out sharp
   instead of rounded.
3. **Full pipeline (stage S3).** The two networks are fine-tuned together end to end.
4. **Post-processing.** Optional refinement (`--refine`) and Ramer–Douglas–Peucker simplification
   (`--rdp`) reduce the number of points. Output: SVG.

**How it was trained.** 100k sketches sampled from QuickDraw and the Creative Creatures dataset
(consumer doodles of animals and objects), stored as clean vector SVGs. Rough training inputs were
made by restyling each clean SVG with 7 Adobe Illustrator brushes (geometry unchanged), and training
adds paper texture, JPEG artifacts, flips and rotations. Targets are computed from the clean SVG:
keypoints (`junction_detection.py`) and distance-field/contouring targets (`ndc_tools.py` →
`gt/*.npz`).

**How it was evaluated.** On a benchmark of 369 rough sketches with professional clean-ups, against
earlier vectorization methods: more accurate on complex drawings, and fast. Ships with an interactive
web UI for fixing connections.

**Known limits (paper).** Very thick, noisy or ambiguous strokes can come out as several parallel
lines instead of one. **For us:** it was trained on doodles, not mechanical drawings, and it outputs
strokes with no connectivity (which strokes meet is not recorded).

## Why this method (and what didn't work)

Chosen because it runs on a modern stack (PyTorch, CUDA 12.4), has reliable pretrained weights, and
works on rough input. Three earlier candidates failed:

- **Sketch Simplification** (Simo-Serra et al., 2016/2018): needs PyTorch 0.4.1 to load Torch7 `.t7`
  weights (`load_lua` was removed from PyTorch years ago).
- **Deep Vectorization of Technical Drawings** (Egiazarian et al., ECCV 2020): archived, and the
  cleaning model (rough → clean) is not in the release.
- **General Virtual Sketching** (Mo et al., SIGGRAPH 2021): full TF1.15 environment built and running,
  but output was blank on GPU and CPU alike: a numerical (NaN) bug in old recurrent TF1 code.

## Setup

Conda env `deepsketch` on the cluster (Python 3.10, PyTorch 2.6 + CUDA 12.4), checkpoints
`udf_full.pth` / `ndc_full.pth` (need ≥ 8 GB VRAM), ImageMagick and git-lfs from conda-forge. Full
steps and gotchas: [`cad-trials/envs/deep-sketch-vectorization.md`](../../cad-trials/envs/deep-sketch-vectorization.md).
Batch command: `python predict_s1.py --input <dir> --output <dir> --refine --rdp`.

First real test: a rough pencil rocket sketch came out as clean, accurate lines.

| Input | Output |
|---|---|
| ![rocket input](../../cad-trials/envs/assets/deepsketch_rocket_input.png) | ![rocket output](../../cad-trials/envs/assets/deepsketch_rocket_final.png) |

## What we found: the failure catalogue (RQ1)

**Setup.** Released model, no retraining, on **84 real CADSketchNet sketches** (2 per category, all
42 categories, fixed seed), on an RTX 3090. No ground truth exists, so the output is compared with the
drawn ink itself:

- **Ink recall / precision:** how much drawn ink is covered by the output, and how much output lies on
  drawn ink (6 px tolerance at 2048 px width).
- **Unclosed junctions:** stroke ends that stop 3–20 px short of another stroke, counted the same way
  on input and output.
- **Overlays:** grey = drawn ink, blue = output, red circles = stroke ends connected to nothing.

Code and tables: [`cad-trials/catalogue/`](../../cad-trials/catalogue/README.md).

![Input vs vectorized output](../../cad-trials/envs/assets/fig_vectorization_example.png)

**What works.** Ink recall ≥ 0.993 and precision ≥ 0.988 on every sketch: it never drops or invents
whole strokes. It closes about half the gaps people left: 1,003 unclosed junctions in the inputs →
489 in the outputs at 512 px.

**What fails**, in order of what it means for cadification:

1. **No connectivity.** Strokes are split at every corner and junction into separate paths that
   touch but aren't linked. Cadification must rebuild which strokes meet.
2. **Close parallel strokes get tangled:** short false connectors, merges, breaks.
3. **Concentric circles merge.** Ring-and-hole bolt holes get bridged and the hole becomes a polygon.
4. **Sketch imprecision passes through** (wobble, overshoot, doubled strokes). Expected from a
   vectorizer; it's cadification's job.

| 1. Split at every corner | 2. Close lines tangled | 3. Bolt holes merged (512 px) |
|---|---|---|
| ![](../../cad-trials/envs/assets/catalogue512_split_corners.png) | ![](../../cad-trials/envs/assets/catalogue512_close_parallel.png) | ![](../../cad-trials/envs/assets/catalogue512_concentric_holes.png) |

**Input size is the main control.** The model is sensitive to how big the drawing is in pixels.

| Setting | Unclosed junctions (input: 1,003) | Sketches worse than input | Close lines / concentric circles | Long strokes |
|---|---|---|---|---|
| 512 px (default) | 489 | 16 / 84 | bridged, merged | continuous |
| **768 px** | **649** | **21 / 84** | **kept separate, correct** | few breaks |
| 1024 px | 1,600 | 45 / 84 | correct | chopped into pieces |
| 1024 px, darker strokes | 1,437 | 44 / 84 | | |
| 1024 px, thicker + darker | 3,116 | 66 / 84 | | heavily fragmented |

Heavier strokes made 1024 px *worse*, so the cause is drawing scale, not stroke appearance. **768 px
is the operating point.** Caveat: false connectors were judged from overlays of the 4 sketches where
they appear (Oil_Pans 005, Machined_Plates 032, Curved_Housings 002, Cylindrical_Parts 005); the
automatic count undercounts them. The tangle in Curved_Housings persists at every setting.

![Same oil pan at three sizes](../../cad-trials/envs/assets/fig_input_size_comparison.png)

![Bolt holes at 768 px](../../cad-trials/envs/assets/catalogue768_concentric_holes.png)
*Same bolt-hole plate at 768 px: all rings and holes correct.*

**Implications for fine-tuning:** train at the size we run at (768 px); keep stroke weight near
CADSketchNet's; include close parallel lines, concentric circles and many junctions; measure with
junction gaps and close-line overlays (ink recall is saturated).

## Fine-tuning data: the synthetic rough-sketch generator

**Why.** No real (rough, clean) pairs exist (see [datasets](../datasets.md#the-core-problem-the-data-has-to-solve)).
The repo makes rough inputs with an Illustrator script, and we have no licence. Reading the script
showed it changes only brush style and stroke width, never geometry, so we replaced it:
[`cad-trials/synthetic/make_rough.py`](../../cad-trials/synthetic/make_rough.py).

**What it does.**
- Fits each clean SVG so its long side fills 60–90% of a **768 px** canvas, with a random offset.
  Drops slivers (short/long side < 0.1) and drawings with fewer than 2 strokes.
- Writes the clean drawing to `svg/` in canvas coordinates and 7 rough renderings to `png/00`–`png/06`:

| Folder | Style |
|---|---|
| 00 | clean pen |
| 01 | pencil, strong grain |
| 02 | tapered pen (pressure falls off at ends) |
| 03 | tablet: solid dark-grey ~1 px with light grain, matched to CADSketchNet at 768 px |
| 04 | tablet + wobble (≤ 2 px) + overshoot up to 8 px / undershoot up to 3 px at line ends |
| 05 | tablet + partially retraced (doubled) strokes, 0.6–2 px apart |
| 06 | tablet + small breaks (2–6 px) |

- Strokes are split at sharp corners with probability 0.6 (like pen lifts), so over/undershoots also
  happen at corners.
- Targets always come from the clean SVG, so styles 04–06 teach the model to close gaps, trim
  overshoots and merge doubled strokes: failures from the catalogue.
- Names are 7-digit integers (the repo parses names with `int()`); an index CSV maps each back to its
  source drawing. Deterministic per seed.

![Synthetic styles](../../cad-trials/envs/assets/fig_synthetic_styles.png)

**Checks (19 mixed-view drawings).** Every style covers ≥ 99.7% of the clean drawing within 3 px, and
≤ 0.03% of ink lies more than 4 px away. Stroke appearance matches real CADSketchNet sketches at the
same scale. Real sketches are still rougher in overall shape (lumpier ellipses, bigger wobble).

![Synthetic vs real](../../cad-trials/envs/assets/synthetic_vs_real.png)
*Left: real CADSketchNet sketch. Then styles 03, 04, 05.*

**Feasibility.** The repo's end-to-end stage (S3) loads the released weights, so we can fine-tune
from them instead of training from scratch.

Usage and the target-computation commands: [`cad-trials/synthetic/README.md`](../../cad-trials/synthetic/README.md).

## Next steps

1. Run `make_rough.py` on the exported drawings (train split, probably oblique views only), then the
   repo's keypoint and ground-truth steps.
2. One timeboxed fine-tuning round from the released weights at 768 px.
3. Re-run the catalogue on the same 84 sketches and compare junction gaps and overlays with the
   baseline. If it doesn't clearly help, use the released model at 768 px and move on to
   cadification. (Question 1 to Andrei.)
