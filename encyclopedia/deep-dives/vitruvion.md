# Vitruvion (2022) — and the SketchGraphs dataset it is trained on

*Last updated: 2026-12-21. Read in full (both papers, including appendices).*

**Papers.** Seff, Zhou, Richardson, Adams. "Vitruvion: A Generative Model of Parametric CAD
Sketches." ICLR 2022. [arXiv 2109.14124](https://arxiv.org/abs/2109.14124). Code:
<https://github.com/PrincetonLIPS/vitruvion>. **Pretrained weights and preprocessed data are no longer
available** (checked 2026-12-23): the hosting account at users.flatironinstitute.org/~wzhou was
removed, every download returns 404/403 since Sept 2024, and GitHub issues #8, #9, #11 asking for a
mirror are unanswered. The raw SketchGraphs data is still downloadable, so the model can be retrained. · Seff, Ovadia, Zhou, Adams. "SketchGraphs: A Large-Scale
Dataset for Modeling Relational Geometry in Computer-Aided Design." ICML 2020 workshop.
[arXiv 2007.08506](https://arxiv.org/abs/2007.08506). Code and data:
<https://github.com/PrincetonLIPS/SketchGraphs>.

**Why it matters to us:** the closest existing system to one-shot cadification (image → primitives →
constraints → solver), the only image-to-CAD-sketch method with released code, and the source of the
key lesson that constraint models must be trained on noisy input.

## SketchGraphs in one page

- **15M+ real sketches** from public Onshape documents (2015–2020), each a graph: primitives are
  nodes (with separate nodes for sub-parts like endpoints and centres), constraints are edges;
  constraints with 3+ references (Mirror) are hyperedges.
- **What's in it:** lines 68% of primitives, circles 10%, arcs 9%, points 9%, splines 2.6%,
  **ellipses 0.08%**. Constraints: coincident 42%, projected 10%, distance 7%, horizontal 6%,
  mirror 6%, vertical 5%, parallel 4%, length 4%, perpendicular 3%, tangent 3%.
- **Order:** the user's drawing order is kept; constraints are placed right after their last
  primitive.
- **Baselines:** an *autoconstrain* model (a message-passing graph network that, for each primitive,
  picks a partner and a constraint type) reaches precision/recall 0.74, F1 0.71. At inference it may
  only choose constraints the geometry already (approximately) satisfies, so it never deforms the
  sketch. It was not tested on noisy input.
- **Useful values:** the most common lengths (5 mm, 1 cm, …) and angles (45°, 15°, 60°, 120°) cover
  most dimensions — priors for snapping.

## Vitruvion: the idea

Split the problem in two and use a solver at the end:

```
image (optional) ──► primitive model ──► primitives P ──► constraint model ──► constraints C ──► solver ──► sketch
```

The constraint model sees only the primitives, never the image. This is exactly our pipeline's
shape: vectorized strokes → primitives → constraints.

## Representation

- **Primitives:** arc (start, mid, end), circle (centre, radius), line (two endpoints), point; each
  with an is-construction flag. Normalized to a unit box, coordinates **quantized to 6 bits** (64
  bins). Each parameter is a token made of value + parameter-kind + primitive-index embeddings.
- **Constraints:** 13 types — coincident, concentric, equal, fix, horizontal, midpoint, normal,
  offset, parallel, perpendicular, quadrant, tangent, vertical. Only 1- or 2-reference constraints
  without numbers (no dimensions, no mirror).
- **References:** pointer-style. The constraint model outputs "line 3's end point" by pointing at a
  fixed slot of that primitive's tokens.

## Model

- Both models: transformers, 12 layers, 8 heads, width 256. Primitive model is autoregressive
  (decoder-only); constraint model is encoder–decoder (encodes primitives, decodes constraints).
- **Image conditioning:** 128×128 image → 64 patches of 16×16 → a ViT-style encoder; the primitive
  decoder attends to the patches.
- **Training data:** SketchGraphs filtered to 6–16 primitives of the four types, deduplicated:
  1.7M sketches (92.5/2.5/5 split).
- **Synthetic hand-drawn images:** each primitive is randomly moved/rotated slightly, then drawn with
  Gaussian-process wobble (a smooth random curve along the line; radius modulated for arcs); plus
  affine jitter (≤8 px shift, 10° rotation, 10° shear, 20% scale). 5 renders per sketch.
- **Noisy primitives for the constraint model:** Gaussian noise on input parameters during training.
- **Solver:** D-Cubed via Onshape's API.

## Results worth remembering

| Experiment | Result |
|---|---|
| Image-conditional primitives on held-out data | 82% token accuracy (vs 72% without the image) |
| Real hand drawings (someone redrew test sketches on a tablet) | 47% accuracy when trained on precise renders → **76%** when trained on synthetic hand-drawn + affine |
| Constraint model, trained clean, tested on noisy primitives | 91.5% → **68.6%** |
| Constraint model, trained noisy, tested noisy | **90.6%** |

Two lessons: synthetic hand-drawn training is what makes real drawings work, and the constraint model
must see noisy primitives in training.

## Limitations (stated)

Struggles with non-axis-aligned lines; sometimes points to the wrong primitive; no dimensions or
mirror; one-shot and append-only.

## What we take

- The two-stage split (primitives, then constraints from primitives only) with a solver at the end.
- Train the constraint part on noisy primitives.
- The pointer / sub-reference scheme for referring to endpoints and centres.
- Synthetic hand-drawn rendering as the bridge to real sketches.
- Sampling a few outputs and letting the user choose — fits our interactive candidates.
- SketchGraphs as possible pretraining data, and its autoconstrain "only propose constraints the
  geometry already nearly satisfies" rule as a safety net.

## What doesn't transfer

- **Flat profiles only.** Its most common constraints (horizontal, vertical, perpendicular, equal)
  don't survive an oblique view; it has no ellipse ([concepts](concepts.md#what-survives-a-parallel-projection)).
- **≤ 16 primitives, 128 px images.** Our drawings often have 30–400 edges.
- **No editing.** A prefix can be extended, but nothing can be erased; constraint order depends on
  primitive order, so deleting a primitive breaks the sequence.

## Questions to think about

1. If we add ellipse to Vitruvion's primitive set and retrain on our drawings, does its constraint
   model learn the projection-invariant vocabulary on its own?
2. Is a solver needed for oblique views, or is fitting + rule-based constraints enough?
3. Would the user's drawing order (which SketchGraphs records) help an interactive model predict
   what comes next?
