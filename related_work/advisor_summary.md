# Hand Sketch → Parametric 2D CAD

Quick update on where we are and where we're headed.

## What we're trying to do

Take a freehand sketch of a mechanical part and turn it into a real,
editable, parametric **2D CAD sketch** — lines/arcs/circles tied together by
proper geometric constraints (parallel, tangent, coincident, etc.) — not
just a cleaned-up drawing, and not a 3D model. 3D is a separate problem
we're deliberately leaving for later.

## Why not just use an existing sketch-to-3D method and flatten the result to 2D?

We considered this and decided against it, for three reasons:

- Going through 3D means solving a harder, more ambiguous problem (depth,
  hidden geometry) than we actually need answered for the 2D case. The 2D
  input already has all the information needed to answer the 2D question —
  going through 3D first can only introduce error, not remove it.
- A 2D profile extracted from a 3D model isn't a real CAD sketch anyway —
  it wouldn't carry the constraints that make a CAD sketch actually
  editable. Existing sketch-to-3D methods output an extrusion sequence, not
  a constraint graph.
- Real paired data for the direct 2D task already exists at scale
  (SketchGraphs, CADSketchNet). Good sketch-to-3D-history data is much
  harder to come by.

## The pipeline we're aiming for

1. **Clean the sketch.** Rough hand-drawn sketch → precise vector line
   drawing. Using *Deep Sketch Vectorization* (SIGGRAPH 2024, Yan, Li,
   Aneja, Fisher, Simo-Serra, Gingold). It was trained on consumer doodles
   (QuickDraw-style), not mechanical parts, so the plan is:
   - Run it as-is on the real CADSketchNet hand-drawn sketches first and
     catalogue where it breaks (merged parallel lines, broken corners,
     fragmented circles, etc.).
   - Fine-tune it on **synthetic** pairs: rough sketches rendered from CAD
     models, paired with clean drawings of the same models. The catalogue
     tells us which distortions the synthetic sketches need to have.
   - Re-run the catalogue on the real sketches afterwards to see how much
     of the synthetic-to-real gap is left.

   Why synthetic and not real pairs: there's no public dataset that pairs
   a real hand-drawn sketch with its clean version. SketchCleanNet and
   SketchCleanGAN, the same group's follow-ups to CADSketchNet, hit the
   same wall. They hand-traced clean sketches for the 801 models but
   trained on *computer-generated* rough sketches, not the hand-drawn ones.
   So we're following their precedent here, not inventing a workaround.
   Bonus: the same generator (project CAD edges to 2D, then roughen them)
   also gives us training pairs for stage 2.
2. **"Cadify" the sketch.** Turn that clean vector drawing into a
   constrained 2D CAD sketch — typed primitives plus the geometric
   constraints relating them. This is the new piece; nobody has built this
   exact step. **We haven't settled on exactly how to connect stage 1's
   output into stage 2 yet** — that's the open design question we're
   working through next, not a decided architecture.

## Where we actually are right now

- **Stage 1 is running for real.** Set up and verified on the BGU cluster,
  tested on a real rough pencil sketch, and it produced a clean, accurate
  vector drawing on the first real attempt — no cherry-picking.
- **Real sketch data found and verified.** CADSketchNet (801 real
  hand-drawn mechanical sketches, one per CAD model) and SketchCleanNet
  (hand-traced clean versions of the same models), both downloaded and
  inspected directly. Neither release includes a mapping between a
  hand-drawn sketch and its clean version, and both papers confirm that
  none was ever used. So the real sketches are for testing, and training
  uses synthetic pairs (see above).
- **Stage 2 is not built yet.** This is the central open problem and the
  actual contribution of the thesis.

## Related work we're building on / positioning against

- **Sketch-to-vector:** Deep Sketch Vectorization, SwiftSketch
- **Sketch-to-CAD (mostly 3D so far):** Sketch2CAD, Free2CAD, Drawing2CAD,
  SketchGraphs, Vitruvion, SketchGen, SketchDNN
- **Sketch beautification:** Sketch Beautification (Yu et al.),
  SketchCleanGAN

A full three-part related-work write-up and a more formal version of the
proposal exist in LaTeX for the actual thesis document — this is just the
short version for a quick read.
