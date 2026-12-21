# DAVINCI (2024) and PICASSO (2025)

*Last updated: 2026-12-21. Both read in full (PICASSO including supplementary sections 8–17).*

**Papers** (same group: Karadeniz, Mallis, Mejri, Cherenkova, Kacem, Aouada — SnT, University of
Luxembourg, and Artec 3D):
- "DAVINCI: A Single-Stage Architecture for Constrained CAD Sketch Inference." BMVC 2024.
  [arXiv 2410.22857](https://arxiv.org/abs/2410.22857), [project](https://cvi2snt.github.io/davinci).
- "PICASSO: A Feed-Forward Framework for Parametric Inference of CAD Sketches via Rendering
  Self-Supervision." WACV 2025. [arXiv 2407.13394](https://arxiv.org/abs/2407.13394),
  [project](https://cvi2snt.github.io/picasso).

**Code:** neither released code or weights. Only DAVINCI's augmented dataset is public:
<https://github.com/cvi2snt/CPTSketchGraphs>. Using either as a baseline means reimplementing it.

**Why they matter to us:** the state of the art for image → CAD sketch; planned baselines in the
proposal; and each has one idea we can reuse (DAVINCI: joint constraints + solver-based augmentation;
PICASSO: learning from unlabelled sketches).

---

## DAVINCI: primitives and constraints in one network

**Problem.** Vitruvion predicts primitives, then constraints, with two autoregressive models; errors in
the first stage spoil the second. DAVINCI predicts both at once, as a graph.

**Input / output.** A 128×128 binary image (precise, or Vitruvion-style synthetic hand-drawn). Up to
16 primitives (arc, circle, line, point; 64-bin coordinates; construction flag) and constraints of
the same 13 types as Vitruvion, each between sub-references (start, end, middle, whole).

**Architecture.**
1. U-Net with a ResNet34 encoder → feature map → transformer encoder.
2. Transformer decoder with learnable queries → per-primitive token embeddings (8 per primitive) and
   4 sub-reference embeddings per primitive.
3. Heads: type, each parameter, construction flag. Constraints: an MLP over **pairs** of
   sub-reference embeddings, made symmetric ([a+b, a−b]), outputting one of 13 types or "none".
   Only valid pairs for the primitive types are scored (a circle has no start point).
4. Loss: cross-entropy after Hungarian matching of primitives; the same matching is reused for
   constraints.

**Constraint-preserving transformations (CPT).** Load a constrained sketch in FreeCAD, move a random
point a little, and let the solver re-satisfy all constraints; the change cascades through connected
primitives. Repeat a few times. The result is a *new* sketch with the *same* correct constraints.
They released 80M such sketches (CPTSketchGraphs) made from 1.5M.

**Results (SketchGraphs test).**

| | Precise PF1 | Precise CF1 | Hand-drawn PF1 | Hand-drawn CF1 |
|---|---|---|---|---|
| Vitruvion | 0.83 | 0.19 | 0.70 | 0.24 |
| **DAVINCI** | **0.92** | **0.63** | **0.88** | **0.63** |

Constraint F1 triples. With only 1k training sketches, CPT augmentation reaches ~89% of the accuracy
and ~75% of the CF1 of training on 100k real ones, and beats naive synthetic patterns and rotation.

**Limitations.** No ellipses; ≤16 primitives; flat profiles; synthetic hand-drawn input only; no
dimensions; no released code.

---

## PICASSO: learning from sketches without labels

**Problem.** Parameter labels exist only for synthetic data. Real rough sketches or scan
cross-sections have none. Can a model learn from the images alone?

**Idea: rendering self-supervision.**
1. Train a **Sketch Rendering Network (SRN)** — a transformer that turns primitive tokens into an
   image — on random primitives and their true renderings. Then freeze it. It is a *differentiable
   renderer* the rest of the system can backpropagate through.
2. The **Sketch Parameterization Network (SPN)** (DETR-style, U-Net/ResNet34 backbone, 16 queries)
   predicts primitives from an image. Pretrain it with **no labels**: render its prediction through
   the SRN and compare with the input image using a multiscale ℓ2 loss (coarse levels tolerate the
   offset of rough strokes).
3. Fine-tune with labels where available (cross-entropy after Hungarian matching).

The learned renderer beat the standard differentiable rasterizer DiffVG, which was unstable here.

**Results.** With 16k labelled samples, hand-drawn input: token accuracy 0.66 vs Vitruvion 0.46,
Chamfer distance 1.09 vs 5.26. Pretraining helps at every label budget. Fully supervised, its SPN is
~10× faster than Vitruvion (0.11 s vs 1.1 s per sketch). PICASSO outputs **no constraints**; it hands
its primitives to Vitruvion's constraint model.

**Limitations.** Four primitive types; zero-shot results suffer because real hand-drawn strokes don't
look like the SRN's precise renders; separate models for precise and hand-drawn input; no real human
sketches evaluated; no code.

---

## What we take

- **Joint constraint prediction** with a symmetric pair head over sub-reference embeddings, and
  masking impossible pairs (DAVINCI). A good design for our learned model's constraint part.
- **Solver-based augmentation:** for us, the cleanest version is in 3D — change a parameter in a
  DeepCAD recipe, rebuild, re-project. Every label stays correct.
- **Rendering self-supervision on real sketches** (PICASSO): a way to use the 801 CADSketchNet sketches
  for training without labels. With vector input, a stroke-space loss (Chamfer to the drawn strokes)
  could replace the neural renderer.
- **Fast, order-free set prediction** suits interactive latency.
- **Their metrics** (PF1, CF1, CD) so our numbers are comparable.

## What doesn't transfer

No ellipses; flat-profile constraint vocabulary; 16 primitives at 128 px; no stroke input; one-shot
only. Their "hand-drawn" input is the same synthetic Vitruvion noise in every paper, never real.

## Questions to think about

1. Is a reimplementation of DAVINCI worth it as a baseline, or is Vitruvion (with code) enough?
2. Could a PICASSO-style renderer be trained on our primitive set (with ellipses) cheaply? Its
   training data is purely synthetic.
3. Does CPT-style augmentation in 3D (perturb recipe → re-project) give better training data than
   more parts from ABC?
