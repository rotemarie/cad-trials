# Project Summary — Freehand Geometric Sketch → Parametric CAD

*Last updated: 2026-11-18. This file is the single place to catch up on the
current plan and status without re-reading the whole research trail. Technical
setup details for each component live in `cad-trials/envs/*.md`.*

## The idea

Take a rough, freehand-drawn **geometric/engineering sketch** (straight lines,
circles, arcs describing a mechanical part — not freeform doodles) and turn it
into a real, editable **parametric CAD model**. Nobody has built this exact
combination yet. Scoped as a real thesis contribution, aimed at being strong
enough for a SIGGRAPH-level submission — execution and evaluation rigor will
matter as much as the idea itself, but the underlying gap is real and verified,
not assumed.

**Context on why this specific framing:** an earlier direction (freehand
sketch → frozen CAD-diffusion backbone, ControlNet-style) was explored first,
got real infrastructure running (see "Superseded direction" below), then set
aside after advisor feedback: the input domain should be more *constructed and
geometric* (closer to how CAD sketches or architectural drawings actually
look), not freeform/artistic freehand sketching. That redirect led to the
current plan.

## The framework — three pieces

1. **Front-end — sketch cleanup.** Rough freehand sketch → clean, precise
   vector line drawing. **Working now** — see Results below.
2. **Backbone — Drawing2CAD.** Clean vector drawing → predicted CAD operation
   sequence (lines, circles, extrudes), executed into a real 3D model.
   Published, real, public code. **Verified, not yet trained.**
3. **Training fix — GIFT.** A bootstrapping technique applied to how
   Drawing2CAD is trained: instead of learning toward one "official" answer
   per sketch, let the model sample several of its own attempts, keep the
   ones that are actually correct (even if textually different) as
   *additional* valid targets, and turn near-misses into worked
   error-correction examples. Fixes a real, confirmed gap — Drawing2CAD's own
   loss function never accounts for the fact that many different operation
   sequences can build the identical shape. **Not yet implemented** — this is
   a training-time addition to step 2, done once step 2 is running.

## What we still need to do

- **Fine-tune the front-end on the mechanical domain first.** Its pretrained
  checkpoint only knows QuickDraw-style consumer doodles. CADSketchNet
  Dataset-B + SketchCleanNet give real (rough, clean) mechanical sketch
  pairs, already collected, no generation step needed — the direct fix.
- **Build training pairs for the adapted Drawing2CAD.** Drawing2CAD trains on
  (CAD model → clean FreeCAD-exported SVG) pairs — never touches rough
  sketches during training. To train it on front-end-realistic noisy input,
  we need: CAD model → clean SVG (their own pipeline) → *roughened into a
  freehand-looking sketch* → our (now fine-tuned) front-end → noisy-but-cleaned
  vector drawing, paired with the known ground-truth CAD. The roughening step
  itself is still unbuilt — Liao et al.'s generator was the original
  candidate but turns out to release code only, no pretrained weights or
  dataset, so using it means training their pipeline from scratch first.
  CADSketchNet's real (sketch, CAD) pairs may cover enough of this need
  directly, worth checking before building a separate roughening tool.
- **Retrain/fine-tune Drawing2CAD** on that noisier input distribution.
- **Implement GIFT's two mechanisms** (soft-rejection sampling,
  failure-driven augmentation) on top of that training loop.
- **Evaluate on OpenSketch** — real freehand multi-view (front/side/top)
  sketches with registered ground-truth 3D models, matching Drawing2CAD's own
  multi-view input assumption closely. Not yet run.
- **Optional, later, not blocking:** three further Drawing2CAD limitations
  (view-conflict handling, an explicit 3D intermediate step, a learned prior
  for geometry no view shows) — real candidate directions for extending the
  contribution further, deliberately out of scope for now.

## Candidate datasets for the mechanical-sketch domain gap

Deep Sketch Vectorization's pretrained checkpoint was trained on QuickDraw and
Creative Creature sketches — consumer doodles, not mechanical/geometric
sketches. Same domain-mismatch problem flagged earlier for StrokeFusion; we
got lucky that the rocket example worked. These are real, directly relevant,
no-training-required datasets found for fine-tuning the front-end (and
potentially useful later for Drawing2CAD's own retraining) on the actual
target domain:

- **CADSketchNet** (Manda et al., *Computers & Graphics* 2021,
  `bharadwaj-manda/CADSketchNet`, CC BY-NC-SA 4.0) — two parts:
  - **Dataset-A**: 58,696 computer-generated sketches, 68 MCB categories.
  - **Dataset-B**: 801 *real hand-drawn* sketches, 42 ESB categories, drawn
    by ~50 people with CAD/engineering-drawing experience, each paired with
    its real CAD ground-truth model.
- **SketchCleanNet** (same lab, `bharadwaj-manda/SketchCleanNet`, CC
  BY-NC-SA 4.0) — hand-traced *clean* ground-truth sketches for every ESB CAD
  model, explicitly meant to pair with CADSketchNet Dataset-B's rougher
  sketches of the same models. Together: a real **(rough mechanical sketch,
  clean mechanical sketch)** pair dataset, already collected, in exactly the
  target domain.

| Dataset-A (computer-generated, 58,696 sketches) | Dataset-B (real hand-drawn, 801 sketches) |
|---|---|
| ![Dataset-A](../../cad-trials/envs/assets/cadsketchnet_compgen.png) | ![Dataset-B](../../cad-trials/envs/assets/cadsketchnet_handdrawn.png) |

### What the pairing actually is (verified by downloading both, 2026-11-18)

Both archives were downloaded and extracted directly, not taken on faith from
documentation. Real structure found:

- **Dataset-B** (`datasetB.zip` → `ESB_Sketches/`): one folder per ESB
  category (`Nuts`, `Handles`, `90 degree elbows`, `Spoked Wheels`, …), files
  named per-category like `001_1.png`, `002_1.png`. 800 files found (vs. the
  documented 801 — one file short, not investigated further).
- **SketchCleanNet ground truth** (`sketchcleannet_gt.zip` →
  `SketchCleanNet_Data/{Train Data, Validation Data}/`): flat, globally
  numbered files like `88.png`, `162.png` — no category subfolders.
- **No index or mapping file exists in either archive.** The two numbering
  schemes don't correspond to each other directly, so a specific Dataset-B
  file cannot currently be matched to its specific ground-truth file from the
  downloaded data alone.

| Dataset-B example (real hand-drawn, "Nuts/001_1.png") | SketchCleanNet example (hand-traced clean, "88.png") |
|---|---|
| ![rough](../../cad-trials/envs/assets/cadsketchnet_b_example.png) | ![clean](../../cad-trials/envs/assets/sketchcleannet_gt_example.png) |

**These two images are *not* a verified matched pair** — pulled to show each
side's real style (rough hand-drawn vs. precise hand-traced), not the same
underlying part (one is a nut, the other a bolt). Finding the actual
per-model correspondence will need either contacting the authors for a
mapping, or matching by category + visual inspection once both sets are
browsed in full.

**Checked and ruled out: UniSketch** (Lin, He, Fan — AAAI 2026, 3,836,290
sketches, `skylark1003/UniSketch`, data on Hugging Face as
`unisketch/unisketch-subset` and `unisketch/unisketch-full`). Large scale,
but confirmed to be **precise/parametric sketch data** (vector sequences of
7 primitive types + 23 constraint types, same lineage as SketchGraphs/
Vitruvion), not freehand. Its image files are literally named
`image_clean.tar.gz` — clean renders, not rough sketches. Not useful for the
front-end fine-tuning need; kept as a reference in case a precise-sketch task
comes up later.

## How Drawing2CAD actually works, visually

![Drawing2CAD method figure](../../cad-trials/envs/assets/drawing2cad_teaser.png)

The method treats both sides as the same kind of problem: a sequence of
parametrized drawing commands. Top half: an SVG vector drawing is just a
sequence of `LineTo`/`CubicBezier` commands, each with coordinate
parameters. Bottom half: a CAD model is, in exactly the same shape, a
sequence of `Line`/`Arc`/`Sketch`/`Extrude`/`Circle` commands with their own
parameters. **Drawing2CAD's whole job is learning the mapping from the first
parametrized sequence to the second** — predicting *which* CAD command comes
next and *what parameters* it takes, directly from the vector drawing's own
command sequence. That's why our front-end has to output something in this
same vector-command format (which it does — SVG with `LineTo`/`CubicBezier`
segments) rather than a raw image: Drawing2CAD's input layer is built to read
exactly this representation, not pixels.

## Results so far (verified, working)

### ✅ Front-end — Deep Sketch Vectorization (SIGGRAPH 2024)

Real environment built on the BGU cluster (modern PyTorch, CUDA 12.4 — see
`cad-trials/envs/deep-sketch-vectorization.md` for exact setup). Ran on a real
rough pencil sketch and produced a clean, accurate vector line drawing:

| Input (rough pencil sketch) | Output (clean vector lines) |
|---|---|
| ![input](../../cad-trials/envs/assets/deepsketch_rocket_input.png) | ![output](../../cad-trials/envs/assets/deepsketch_rocket_final.png) |

Nose cone, circular window, body panel lines, fin, and the jagged flame trail
are all faithfully preserved from the original pencil sketch into clean,
precise lines. This confirms the front-end stage of the pipeline genuinely
works.

### 🔧 Backbone — Drawing2CAD (ACM Multimedia 2025)

Repo cloned and verified for real (`github.com/lllssc/Drawing2CAD`, MIT
licensed, real paper + dataset). Its actual loss function was read in detail
(not assumed) — confirmed it does *not* handle representation multiplicity,
which is the gap GIFT is meant to close. No pretrained checkpoint exists;
training from scratch on their released dataset (~157K pairs) is required
before we see real output from this piece. Not yet run.

### ⏳ GIFT (ICML 2026)

Mechanism fully understood and documented from the original paper (image→CAD
domain). Not yet implemented in this new setting — waiting on Drawing2CAD
training to exist first.

## Dead ends (for the record — don't retry these)

- **Sketch Simplification** (Simo-Serra, 2016/2018) — uses a PyTorch API
  (`load_lua`) removed years ago; needs an unobtainable PyTorch 0.4.1.
- **Deep Vectorization of Technical Drawings** (Egiazarian et al., ECCV 2020)
  — archived; the cleaning-stage model is explicitly not included in the
  release.
- **`virtual_sketching`** (Mo et al., SIGGRAPH 2021) — got a full TF1.15
  environment working (real effort), but produced consistently blank/broken
  output, identically on GPU and confirmed CPU-only execution — a real
  numerical bug (NaN) somewhere in six-year-old recurrent TF1 code, not a
  hardware mismatch. Abandoned in favor of Deep Sketch Vectorization (2024),
  which just works.
- **cad2sketch** (Hähnlein et al., SIGGRAPH Asia 2022) — real tool, but
  requires a live Onshape account/API and Gurobi (commercial solver), and the
  authors explicitly warn against using it for exactly our use case (bulk
  synthetic dataset generation: *"we do not advise you to use this script to
  generate automatically large training datasets... your account might get
  blocked"*). Set aside once Drawing2CAD's own SVG-export pipeline covered
  the same need more directly.

## Superseded direction (earlier this project, kept for reference)

Before the advisor's redirect, the plan was: freeze a pretrained CAD-diffusion
backbone (**BrepGen**, SIGGRAPH 2024) and train a ControlNet-style adapter
conditioned on a sketch encoder (**StrokeFusion**, AAAI 2026). Both were
actually set up and run successfully on the cluster:

- BrepGen generated 142 valid, watertight CAD solids from pure noise
  (`cad-trials/envs/brepgen.md`).
- StrokeFusion successfully encoded and reconstructed 16 real TU-Berlin
  sketches through its real architecture (`cad-trials/envs/strokefusion.md`).

Set aside (not deleted) after the advisor's redirect toward more constructed/
geometric sketch input. BrepGen in particular remains a plausible *future*
addition — as a frozen "plausibility check" on Drawing2CAD's output, not as
the main generator — but this turned out to be more architecturally involved
than first assumed (BrepGen is four chained diffusion stages, not one, and
its public code has no ready encoder for an existing shape), so it's
deliberately out of scope for now.

## Key references

| Component | Paper | Venue |
|---|---|---|
| Front-end | Deep Sketch Vectorization via Implicit Surface Extraction (Yan, Li, Aneja, Fisher, Simo-Serra, Gingold) | SIGGRAPH 2024 |
| Backbone | Drawing2CAD: Sequence-to-Sequence Learning for CAD Generation from Vector Drawings (Qin, Lu, Hou, Wang, Fang, Liu) | ACM Multimedia 2025 |
| Training fix | GIFT: Bootstrapping Image-to-CAD Program Synthesis via Geometric Feedback (Giannone, Doris, Heyrani Nobari, Xu, Srivastava, Ahmed) | ICML 2026 |
| Eval benchmark | OpenSketch: A Richly-Annotated Dataset of Product Design Sketches (Gryaditskaya et al.) | SIGGRAPH Asia 2019 |
| Roughening candidate (code only, no released weights/data) | Freehand Sketch Generation from Mechanical Components (Liao et al.) | ACM Multimedia 2024 |
| Mechanical-domain fine-tuning data | CADSketchNet (Manda et al.) | Computers & Graphics 2021 |
| Mechanical-domain fine-tuning data (clean side) | SketchCleanNet (Manda et al.) | — |
| Checked, not freehand — ruled out | UniSketch (Lin, He, Fan) | AAAI 2026 |
| Superseded backbone | BrepGen (Xu, Lambourne, Jayaraman, Wang, Willis, Furukawa) | SIGGRAPH 2024 |
| Superseded encoder | StrokeFusion (Zhou, Zhou, Yang, Xu, Huang) | AAAI 2026 |
