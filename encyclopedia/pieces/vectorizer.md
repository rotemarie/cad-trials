# Piece 1: Vectorizer (Deep Sketch Vectorization)

*Last updated: 2026-12-21*

**Job in the pipeline:** raster freehand sketch → clean vector strokes. Stage 1, shared by everything
downstream.
**Status:** runs on the BGU cluster; baseline measured on 84 real sketches; operating size 768 px.
**Decision (2026-12-21): use the released model at 768 px, no fine-tuning for now** (see
[below](#decision-no-fine-tuning-for-now)). The synthetic rough sketches become cadification's input.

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

*Section updated 2026-12-19.*

**Why.** No real (rough, clean) pairs exist (see [datasets](../datasets.md#the-core-problem-the-data-has-to-solve)).
The repo makes rough inputs with an Illustrator script, and we have no licence. Reading the script
showed it changes only brush style and stroke width, never geometry, so we replaced it:
[`cad-trials/synthetic/make_rough.py`](../../cad-trials/synthetic/make_rough.py). It reads the clean
SVGs from the [drawing exporter](drawing-exporter.md) (or CAD-VGDrawing) and writes the layout the
vectorizer's training code expects: `svg/` (targets), `png/00`–`png/08` (rough inputs), `index_*.csv`.

### The constraint that shapes everything

The vectorizer's training targets only reach about **4.5 px** around each target line (at 768 px).
Ink farther away than that is treated as background, so the model learns to erase it rather than
snap it back to the line. So rough strokes must stay within ~4 px of their target, and a sketch can't
be made to look hand-drawn by moving its lines far from perfect CAD geometry.

### Two levels of roughness (2026-12-18)

Style 07 alone still looked like CAD with a noisy line: perfectly parallel lines, true ellipses, exact
proportions. Real CADSketchNet sketches differ mainly in **large-scale geometry**. The fix splits the
roughness into two levels:

| Level | What | Applied to | Size |
|---|---|---|---|
| **Large-scale geometry** (`--sketch-geometry`) | lines bow; loops (holes, rims) get 2–4 smooth lobes and a slightly different aspect ratio; each corner moves by its own offset; a smooth global warp drifts proportions | the **target SVG and every style** | well beyond 4.5 px (bows ≤ 8 px, warp 1–2.5% of the drawing) |
| **Small-scale stroke noise** (styles 04–08) | wobble, over/undershoots, breaks, doubled and re-traced strokes, split strokes | the rough input only | inside the ~4.5 px band |

So the target becomes "the strokes the person meant to draw, cleanly", not the CAD geometry. That
matches the split between the two stages: the vectorizer traces what was drawn; fixing the imprecise
geometry is cadification's job, with the exact primitives from the exporter's JSON as its answer key.
The index records each drawing's canvas transform (`scale`, `offset_x`, `offset_y`), so every sketch
maps back to that JSON. Design:
[`docs/superpowers/specs/2026-12-18-sketched-geometry-design.md`](../../docs/superpowers/specs/2026-12-18-sketched-geometry-design.md).

**Touching strokes stay touching** (each pinned by a test): bows and lumps are pinned to zero where
another stroke ends on them (T-junctions, a cylinder's side lines meeting its rim); concentric loops
(rims, counterbores) share one lump pattern so they never cross; corner offsets are capped at 12% of
the shortest stroke at that corner, so a small hole drawn as two arcs isn't pinched; the global warp
is one continuous field.

![Clean vs fully sketched](../assets/sketch_geometry_examples.png)
*Seven ABC parts: left of each pair the exact drawing, right the full sketch (sketched geometry +
style 07). Bowed lines, lumpy holes and rims, drifting proportions; touching strokes still touch.*

### The styles

| Folder | Style |
|---|---|
| 00 | clean pen (with `--sketch-geometry`: the sketched target, drawn cleanly) |
| 01 | pencil, strong grain |
| 02 | tapered pen (pressure falls off at ends) |
| 03 | tablet: solid dark-grey ~1 px with light grain, matched to CADSketchNet at 768 px |
| 04 | tablet + wobble (≤ 2 px) + overshoot up to 8 px / undershoot up to 3 px at line ends |
| 05 | tablet + partially retraced (doubled) strokes, 0.6–2 px apart |
| 06 | tablet + small breaks (2–6 px) |
| 07 | **Lee-inspired** (ours): wobble that grows with stroke length (a·log(1+length)), long strokes drawn as overlapping pieces, random re-traces, lumpy loops; offsets clipped to 3.6 px (2026-12-16) |
| 08 | **Lee et al. 2019, as the paper describes it** (no code was released): strokes as quadratic Béziers; each curve cut into M_c pieces and drawn M_s times (both Poisson(3)); Gaussian noise of std scale·α·log(length) on every control point, α ∈ {30, 40, 50}. `--lee-scale` (default 0.01) is our rescaling, because the paper doesn't give units. Their background/illumination changes, hatch fills and MUNIT texture step are **not** included (2026-12-18) |

Training uses all of them: the vectorizer's training code picks a style per patch.

**Lee et al. 2019 vs. ours.** [Lee et al.](../literature.md#19-lee-et-al-2019) roughen clean line
drawings (step 1, rule-based noise) and then add real pencil texture with MUNIT (step 2). Style 08 is
step 1; style 07 is our milder version of the same ideas; `--sketch-geometry` is ours, not from Lee.
Step 2 is skipped: CADSketchNet sketches are clean tablet strokes with little texture, we have 801
real sketches against their 20,000, and an unpaired GAN can move strokes out of the target band.
That last point is a judgment, not a tested result.

### Checks

- **Ink outside the 4.5 px band**, mean over 7 ABC drawings: style 04 0.4%, style 07 0.1%, style 08
  0.0% / 0.6% / 6.0% / 18.8% at `--lee-scale` 0.005 / 0.01 / 0.02 / 0.04.
- **Style 08 looks like a multi-stroke pencil rough** (Lee's domain), not like a CADSketchNet tablet
  sketch, which is closer to style 07 with `--sketch-geometry`. Its ellipses are hairier than in
  Lee's own pipeline, because our quadratic fit cuts each ellipse into many short curves.
- Without `--sketch-geometry`, targets and styles 00–06 are byte-identical to the earlier version.
- Earlier check (19 CAD-VGDrawing drawings, styles 00–06): every style covers ≥ 99.7% of the clean
  drawing within 3 px.

![Style 08 at different scales](../assets/lee_style_scales.png)
*Left to right: exact drawing, style 07, style 08 at `--lee-scale` 0.01, 0.02, 0.04.*

**Bugs found by testing** (all fixed, each with a regression test): style 07 first cut closed loops
into independent pieces (holes looked torn); `--sketch-geometry` first let concentric rims cross and
pinched small two-arc holes; style 08's fit put the control point of 2-point strokes at the canvas
origin; style 07 crashed on ~1 px loops, ending 9 of 32 cluster tasks (2026-12-18).

### The training set (2026-12-18)

Generated on the cluster from the exported drawings: **training split, oblique views only,
`--sketch-geometry`, all 9 styles** → **19,750 drawings** in
`/home/ariero/Deep-Sketch-Vectorization/data/full` (10,061 parts × 2 oblique views, minus ~2% skipped
as slivers). 32 CPU tasks, about 15 minutes. Command (from `/home/ariero/cad-trials`, `deepsketch`
environment):

```bash
sbatch --array=0-31 --cpus-per-task 1 --mem 4G --time 2:00:00 -o cad-trials/results/slurm-rough-%A_%a.out \
  --wrap "$PY cad-trials/synthetic/make_rough.py data/drawings /home/ariero/Deep-Sketch-Vectorization/data/full \
          --parts data/drawings/parts.csv --split train --exclude-views front,top,right --sketch-geometry \
          --shard \$SLURM_ARRAY_TASK_ID --nshards 32"
```

`$PY` must be the full path of the `deepsketch` environment's Python (`PY=$(which python)` after
`conda activate deepsketch`), because CPU nodes can't load the conda module. Still to do: the
vectorizer's own target computation (`junction_detection.py`, `ndc_tools.py`) and a validation split.

**Feasibility.** The repo's end-to-end stage (S3) loads the released weights, so we can fine-tune
from them instead of training from scratch.

Usage details: [`cad-trials/synthetic/README.md`](../../cad-trials/synthetic/README.md).

## Decision: no fine-tuning for now

*2026-12-21.* We use the released model at 768 px.

- **What's left after choosing 768 px is what cadification handles anyway.** Ink is preserved
  (recall ≥ 0.993); the damaging failures (merged concentric circles, tangled close lines) mostly
  disappear at 768 px. The rest — unconnected strokes, 3–20 px junction gaps (649 vs 1,003 drawn),
  wobble and overshoot — are rebuilt by cadification's connectivity step, endpoint snapping and
  primitive fitting. Fine-tuning cannot fix the missing connectivity at all: it's how the method
  represents output.
- **The benefit can't be measured yet.** Whether fine-tuning helps depends on cadification's results,
  which don't exist.
- **The interactive mode barely needs it.** Pen strokes on a tablet are already vectors.

**Known remaining issues:** 21 of 84 sketches have more junction gaps than the drawing; one tangle
persists (Curved_Housings 002).

**What the generator work is used for now:** the rough synthetic sketches go through the released
vectorizer to give cadification realistic input with exact ground truth, and comparing the
vectorizer's errors on them with the real catalogue measures the synthetic-to-real gap.

**When to revisit:** if cadification's error analysis traces most failures to vectorization. The data
is ready (19,750 drawings in the training layout); the run is an optional step after work-plan
phase 3, judged by the change in cadification results.

## Fine-tuning steps (if revisited)

1. The repo's keypoint and ground-truth steps on the rough-sketch set.
2. One timeboxed fine-tuning round of stage S3 from the released weights at 768 px.
3. Re-run the catalogue on the same 84 sketches, and re-run cadification; keep the weights only if
   cadification improves.
