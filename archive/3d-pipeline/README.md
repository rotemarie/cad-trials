# Archive: earlier 3D-pipeline work

Archived 2026-12-15. Nothing here was deleted. It is kept so the work can be read, cited or picked
up again. The current plan and everything still in use is in [`encyclopedia/`](../../encyclopedia/README.md).

Everything in this folder is about building a pipeline that ends in a **3D CAD model**. The thesis
moved to **freehand sketch → 2D CAD drawing** after the advisor asked for a 2D, geometric focus (late
November 2026). A 3D branch may come back later, but it will be designed fresh; these attempts are
the record of what was tried.

## Timeline: the three 3D plans

| When | Plan | What was built | Why it stopped |
|---|---|---|---|
| Aug–Sep 2026 | **"Problem 1" probe.** Can existing models turn views of a part (renders, orthographic views, point clouds) into editable 3D CAD? Started from a real exam drawing and a SolidWorks part (`initial-examples/`). | A test harness (`problem1-harness/`): renders an STL into several input styles and point clouds, runs **cadrille** (image or point cloud → CadQuery code) and **CAD-Recode** (point cloud → CadQuery code), executes the code safely, scores it with voxel IoU, Chamfer distance and operation count, and runs on Slurm. | A survey, meant to help pick a direction. The direction chosen next was freehand sketches. |
| Oct–Nov 2026 | **Sketch → frozen 3D diffusion model.** Freeze **BrepGen** (generates B-rep solids) and train a ControlNet-style adapter that conditions it on a sketch encoder (**StrokeFusion**, or CLIP as the cheapest option). | BrepGen ran on the cluster and produced 142 valid, watertight solids from noise. StrokeFusion encoded and reconstructed 16 TU-Berlin sketches. A CLIP sketch-encoder probe ran locally. | Advisor feedback: the input should be constructed, geometric drawings, not artistic sketches. BrepGen also turned out to be four chained diffusion stages with no encoder for an existing shape. |
| Nov 2026 | **Sketch → vectorizer → Drawing2CAD (+ GIFT).** Clean the sketch with Deep Sketch Vectorization, then translate the vector drawing into a sketch-and-extrude sequence with **Drawing2CAD**, with **GIFT** (self-generated extra training targets) to handle many valid sequences per shape. | Deep Sketch Vectorization ran (it is still used, see the encyclopedia). Drawing2CAD's repo was read and verified, never trained. GIFT was never implemented. | Redirected to 2D CAD output. GIFT is not part of any current plan. |

## What is where

| Path | What it is |
|---|---|
| [`PROJECT_SUMMARY.md`](PROJECT_SUMMARY.md) | The Nov 18 status page for plan 3 (Drawing2CAD + GIFT). Its CADSketchNet section and dead-ends list were merged into the encyclopedia. |
| [`envs/brepgen.md`](envs/brepgen.md), [`envs/strokefusion.md`](envs/strokefusion.md), [`envs/sketch-raster.md`](envs/sketch-raster.md) | Cluster/local setup and first runs for plan 2. `sketch_raster_probe.py` is the CLIP encoder probe. |
| [`envs/cadrille.md`](envs/cadrille.md), [`envs/cadrecode.md`](envs/cadrecode.md) | Setup and runs for the plan 1 models. |
| `envs/assets/` | Images used only by those pages, plus an old HTML status page. |
| [`docs/specs/2026-09-08-2d-to-cad-model-probe-design.md`](docs/specs/2026-09-08-2d-to-cad-model-probe-design.md), [`docs/plans/2026-09-08-cad-trials-foundation.md`](docs/plans/2026-09-08-cad-trials-foundation.md) | Design and implementation plan for plan 1. |
| [`problem1-harness/`](problem1-harness/README.md) | Plan 1's code: the `cad_trials.common`, `.models`, `.data`, `.slurm` packages, their tests, Slurm scripts, the CAD-Recode demo notebook and Dockerfile, and the vendored `cadrecode_model.py`. |
| `initial-examples/` | The starting material: `inital/` (photos of an Afeka exam drawing and 3D views), `extracts/` (SolidWorks screenshots), `output/` (the pillow-block part as STL and SLDPRT, used as plan 1's reference part). |
| `related_work/` | The first, 3D-focused related-work draft and its bibliography. |

## Running the archived harness

It is a self-contained package. From `problem1-harness/` with the `probe-common` environment:

```bash
python -m pytest            # 55 passed, 3 skipped (GPU smoke tests) on 2026-12-15
```

Paths inside its README, specs and Slurm scripts are as they were when written (e.g.
`output/fine.STL` is now `../initial-examples/output/fine.STL`, and the package used to live in
`cad-trials/cad_trials/`). The upstream model repos (`BrepGen`, `StrokeFusion`, `cadrille`,
`cad-recode`, `Drawing2CAD`) were cloned locally into `cad-trials/vendor/`, which git ignores; those
local clones were left where they are.
