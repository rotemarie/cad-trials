# Interactive sketch-guided diffusion: DoodleAssist, SketchAssist, CoProSketch

*Last updated: 2026-12-21. SketchAssist and CoProSketch read in full; DoodleAssist from page 1 of the
paper, the project page and the code repository (later sections not read).*

These are the closest prior work to Andrei's interactive-diffusion draft, which led to direction C.
Full comparison: [../proposals/three-directions.md](../proposals/three-directions.md).

## DoodleAssist (TVCG 2025/26)

Mo, Shen, Simo-Serra, Wang. [Project](https://markmohr.github.io/DoodleAssist),
[code](https://github.com/MarkMoHR/DoodleAssist).

- **What it does:** progressive line-art generation for anime and concept design. The user draws,
  edits or deletes strokes in an SVG editor over many rounds; a mask is computed from the changed
  strokes; only that region is regenerated; the rest is copied from the previous result's latent.
- **Model:** Stable Diffusion 1.5 fine-tuned for line art + ControlNeXt (a light ControlNet variant);
  "latent distribution alignment" blends regenerated and kept regions without seams or broken lines.
  Trained with the SketchMan dataset.
- **Runs on:** one RTX 4090 (~13 GB).

## SketchAssist (CVPR 2026)

Zou et al. (Baidu). [arXiv 2512.14140](https://arxiv.org/abs/2512.14140).

- **What it does:** edits character line art two ways: by text instruction ("remove hat, add scarf")
  or by redrawing a masked region along user guidance strokes.
- **Model:** FLUX.1-Kontext fine-tuned with LoRA; source sketch, mask and guidance lines packed into
  the R, G, B channels; a mixture of LoRA experts routed by task.
- **Data:** synthetic multi-step edit chains (attributes added one at a time), ~100k pairs.
- **Each call is stateless:** iteration = feeding the output back in; no memory of what the user drew
  vs. what the model generated.

## CoProSketch (arXiv 2025)

Zhan, Li, et al. (Zhejiang University, Alibaba). [arXiv 2504.08259](https://arxiv.org/abs/2504.08259).

- **What it does:** text + bounding box → rough sketch → (user edits) → detailed sketch.
- **Model:** SDXL fine-tuned to generate sketches as **unsigned distance fields** (training on raw
  binary sketches gave "chaotic" results) — the same representation idea as Deep Sketch Vectorization.

## Running it on engineering sketches (2026-12-23)

Code, weights and base model are all public, so we run it ourselves rather than argue from its
paper: `cad-trials/experiments/doodleassist/` (runner, edit-pair maker, scorer) and
`cad-trials/envs/doodleassist.md`. Questions: does it keep drawn lines where they are, straighten and
close them, or invent details (one-shot, 84 real sketches)? In an edit session, is everything outside
the edited region untouched, and does a newly drawn hole land on its exact geometry (30 pairs with
ground truth)?

**One-shot results.**

| Run (84 CADSketchNet sketches, 2 samples each) | Recall | Precision | Recall (centrelines) | Precision (centrelines) |
|---|---|---|---|---|
| Strokes as drawn, technical-drawing prompt | 0.871 | 0.156 | 0.765 | 0.176 |
| Strokes solid black 3 px | 0.901 | 0.395 | 0.818 | 0.342 |
| + style-only prompt, control 1.2 | 0.944 | 0.421 | 0.862 | 0.379 |

Recall = share of drawn ink within 4 px of generated ink; precision = share of generated ink within
4 px of drawn ink; centrelines = both thinned to 1 px first, so bolder lines don't count as invented.
**Even in the fairest setting, about 60% of what it draws is not near anything drawn.** By eye: with
faint strokes it invents whole machinery (a plain plate becomes a fan panel); with solid strokes it
follows the outline but draws every edge as two or three parallel lines, adds hatching, grey fills
and backgrounds and extra rings around bores, and does not straighten or regularize anything (wobbly
lines stay wobbly, skew is kept). It restyles a sketch; it doesn't make it more precise.

Same sketches across the three settings (sample 0 of each):

![DoodleAssist one-shot, sheet 1](../assets/doodleassist_oneshot_1.png)

![DoodleAssist one-shot, sheet 2](../assets/doodleassist_oneshot_2.png)

Edit sessions: pending.

## The pattern, and why it pointed us to C

All three work on raster images of illustrations, keep no geometry, and must *learn* (or enforce with
masks) that unedited regions stay unchanged. None handles engineering drawings, treats an erase as a
change in design intent, or measures geometric regularity. With explicit primitives and constraints,
"unchanged" is exact by construction, and an erase has structural meaning through the constraints —
which is the core of interactive cadification.
