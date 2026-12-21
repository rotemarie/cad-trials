# Sketch2CAD (2020) and Free2CAD (2022)

*Last updated: 2026-12-21. Sketch2CAD read in full (arXiv HTML). Free2CAD read from the paper's text
(abstract, introduction, dataset, user study, limitations), plus its code repository.*

**Papers** (Li, Pan, Bousseau, Mitra — UCL, Microsoft Research Asia, Inria, Adobe):
- "Sketch2CAD: Sequential CAD Modeling by Sketching in Context." ACM TOG 39(6), SIGGRAPH Asia 2020.
  [arXiv 2009.04927](https://arxiv.org/abs/2009.04927). Code/data: <https://github.com/Enigma-li/Sketch2CAD>.
- "Free2CAD: Parsing Freehand Drawings into CAD Commands." ACM TOG 41(4), SIGGRAPH 2022 (Best Paper
  Honorable Mention). [PDF](https://enigma-li.github.io/projects/free2cad/Free2CAD_SIG_2022.pdf).
  Code (MIT): <https://github.com/Enigma-li/Free2CAD>.

**Why they matter to us:** the two best examples of turning freehand sketches of mechanical parts
into editable CAD — one incrementally, one all at once. They output 3D operations, not 2D drawings,
but their recipe (network recognizes, geometric fitting gives exact numbers, synthetic training data
from CAD sequences) is the one we follow.

---

## Sketch2CAD: one operation at a time, in context

**Interaction.** The user starts from a box and builds the part step by step. Each step: from a view
they choose, they sketch **one operation** on top of the current 3D model (e.g. the outline of a
pocket on a face). The system recognizes the operation, fits its parameters, applies it, and adds it
to an editable operation list. Supported: extrude (a face by an offset), bevel (rounded/chamfered
corner), add/subtract a prism, and sweep (between two circles along a curve).

**The key idea: context.** The network gets the strokes **plus the current model rendered as depth and
normal maps** from the same view (3 channels of 256×256). Without that context, finding which face the
operation sits on collapses (e.g. bevel face IoU 92% → 3%).

**Pipeline.**
1. A CNN classifies the operation type (99.8% accurate).
2. A per-operation U-Net segments: which face is the base, and which strokes are which curves.
3. **Geometric fitting** turns the segmentation into exact parameters: pick the face with the most
   probability, line-search the extrude depth, fit polygons with ICP (the number of strokes gives the
   number of sides), fit ellipses and back-project them to circles.
They tried regressing parameters directly and it failed; segmentation + fitting worked.

**Regularization layer.** Snap to corners, centres and midpoints within 10% of the face size; make
lines parallel / angles equal within 20°, lengths equal within 20%.

**Training data.** 40k random operation sequences (1–4 operations), with only the last operation's
curves drawn on top of the earlier shape; views 20°–80° from the face normal; occluded views rejected;
strokes perturbed only by jittering endpoints. Robustness drops quickly with more noise (operation
classification 99.8% → 85% → 53% at 2× and 3× the training noise).

**Evaluation.** Ablations; 6 novices recreated 3 shapes in 4–23 minutes with a mouse; no comparison
with other methods.

**Limitations.** Planar faces only; small features hard; needs some sketching skill; near-clean
training strokes; one operation per step (the user's step boundary tells the system what to group).

## Free2CAD: a whole drawing at once

**Problem.** Users shouldn't have to know how to decompose a part into operations. Free2CAD takes a
complete freehand drawing (pen strokes, in drawing order) and outputs the operation sequence.

**Method.**
1. Each stroke is embedded (image of the stroke → 256-D vector).
2. A **transformer groups the strokes** into operations, outputting one group at a time.
3. Each group is fitted as a 3D operation (Sketch2CAD-style segmentation + fitting with the
   current shape as context); fitting reveals mislabelled strokes, which **corrects the grouping
   before the next group** is predicted. Interleaving grouping and fitting is the main contribution.
4. A sliding window handles long drawings.

**Training data.** 82k synthetic sequences of up to 5 operations (cuboids and cylinders, extrude and
subtract), drawn from a 3/4 view ±30°, strokes shuffled so any drawing order works, perturbed as in
Sketch2CAD; augmented to 123k for the sliding window. Evaluated on ~300 drawings from Fusion 360
Gallery CAD sequences and a user study (5 novices, two shapes each, under 15 minutes each, with
different drawing orders handled).

**Limitations (stated).** Only cuboids and cylinders, extrude and perpendicular subtract; assumes the
user draws feature lines, including hidden ones; real sketches have more viewpoints, over-sketched and
over-shot strokes; drawing order still matters (coarse-to-fine works best).

---

## What we take

- **Network + fitting:** let the network decide *what* (type, grouping, labels) and geometry decide
  *exactly where*. This is our learned cadification's structure.
- **Context conditioning** for the interactive update: give the model the current CAD drawing
  (rendered, or as primitives) together with the new strokes.
- **Synthetic data from CAD sequences**, including drawing order: for us, DeepCAD recipes give
  realistic incremental sessions and feature-level edits.
- **Users draw coarse to fine:** a natural order for simulated sessions.
- **Regularization as snapping rules** with tolerances (20° / 20%) — values to start from.

## What doesn't transfer

- They output **3D operations** and need a camera and a 3D model; we output a **2D drawing**.
- Their stroke noise is mild (endpoint jitter); robustness falls fast — CADSketchNet sketches are
  rougher.
- No erasing: Sketch2CAD only adds operations; Free2CAD parses a finished drawing.
- They assume the user draws hidden lines (Free2CAD) or one operation per step (Sketch2CAD);
  CADSketchNet sketches show visible edges only.

## Questions to think about

1. Our interactive update needs to know which new strokes belong together (a hole drawn as two
   strokes). Free2CAD's grouping transformer solves that for whole drawings — can a simpler rule
   (strokes drawn within a short time, close together) do for interactive use?
2. Is rendering the current drawing as an image (Sketch2CAD) the right context, or should the model
   see the primitives directly?
