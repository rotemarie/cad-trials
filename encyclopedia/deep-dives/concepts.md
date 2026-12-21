# Concepts you need for the deep dives

*Last updated: 2026-12-21*

The ideas the papers assume you know, explained once. Read this before the paper deep dives.

## A CAD sketch is a constraint program

A 2D CAD sketch (Onshape, SolidWorks, FreeCAD) has two parts:

- **Primitives**: lines, arcs, circles, points (and sometimes ellipses, splines), each with numbers.
- **Constraints**: relations between them: *coincident* (two endpoints are the same point),
  *parallel*, *perpendicular*, *tangent*, *concentric*, *equal* (length or radius), *horizontal*,
  *vertical*, *midpoint*, plus *dimensions* (this length is 20 mm).

A **geometric constraint solver** takes approximate primitives and constraints and moves the
primitives until every constraint holds exactly. That's why rough coordinates are fine: the solver
fixes them. Common solvers: D-Cubed (Siemens, inside Onshape and SolidWorks), FreeCAD's *planegcs*,
SolveSpace.

**Degrees of freedom (DOF).** A line has 4 (two endpoints), a circle 3 (centre, radius), an arc 5,
an ellipse 5. Each constraint removes some (coincident removes 2, parallel removes 1). A sketch with 0
remaining DOF is *fully constrained*: one change moves everything consistently. This is what
"editable" means: change one number, and the design intent holds.

**Sub-references.** Constraints often refer to *part* of a primitive: a line's start or end point, an
arc's centre. Models must say not only "line 3 and arc 5" but "line 3's end point and arc 5's start".

**Autoconstrain.** Given unconstrained geometry (e.g. imported or fitted), predict the constraints the
designer meant. This is exactly the second half of cadification.

## What survives a parallel projection

Our drawings are views of 3D parts — mostly **oblique (3/4)**, also orthographic (front/top/side) —
drawn (approximately) as a *parallel projection*: all
points move along the same direction onto the drawing plane. Mathematically this is an **affine map**
per plane of the part. Affine maps keep some relations and destroy others:

| Kept (usable as constraints in our drawings) | Destroyed (cannot be used) |
|---|---|
| Points on a line stay on a line (collinear); lines meeting stay meeting (coincident) | Right angles: perpendicular edges don't look perpendicular |
| Parallel lines stay parallel | Horizontal / vertical (depends on the view) |
| Tangency (touching curves still touch) | Equal lengths of edges in different directions |
| Midpoints and ratios along one line | Angles in general |
| Centres: concentric circles → concentric ellipses | Circles stay circles: they become **ellipses** |
| Equal lengths of *parallel* segments | Equal radius of circles in non-parallel planes |
| Circles in parallel planes → ellipses of the same shape and orientation | |

**Faces seen straight on are the exception.** When a face is parallel to the drawing plane, the
projection is just a shift and scale for that face, so *everything* on it survives: right angles,
horizontal/vertical, equal lengths, true circles. That is the whole drawing in an orthographic view
(front/top/side) for the faces facing you, and it's exactly the flat-profile setting of SketchGraphs.
In an **isometric** view (a special 3/4 view) the three axes are foreshortened equally, so equal
lengths along the axis directions survive too. Our vocabulary is therefore a **core** (left column,
every view) plus **view-dependent** constraints (right column, only for frontal faces).

Every flat-profile method (SketchGraphs, Vitruvion, DAVINCI, PICASSO, …) learns the right-hand
column's constraints as some of its most common ones, and none has an ellipse. That's the core
reason our cadification needs its own vocabulary. Real sketches also have some perspective, so in
practice "parallel" means "nearly parallel"; tolerances matter.

## How models output a set of things

A drawing is a *set* of primitives; their order doesn't matter. Two ways to predict it:

- **Autoregressive sequence** (DeepCAD, Vitruvion): output one token at a time, like a language
  model. Needs an arbitrary order for training; errors accumulate; slower. Easy to condition on a
  prefix ("autocomplete").
- **Set prediction** (DETR-style; DAVINCI, PICASSO, Wang et al.): N learnable *queries*, each
  outputs one primitive or "nothing". To compute a loss, predictions are matched to ground truth
  one-to-one by the **Hungarian algorithm** (the cheapest assignment), then each pair gets a normal
  loss. Order-free and parallel.

**Pointer networks.** To output "this constraint refers to primitive 7", the model scores each
existing primitive's embedding and picks one, instead of outputting the number 7. Vitruvion and Wang
et al. use this; DAVINCI uses a pair classifier over primitive embeddings instead.

**Quantization.** Coordinates are often turned into one of 64 bins (6 bits) and predicted by
classification, which trains better than regression (Wang et al. measured it). The solver then
removes the rounding error.

## Training without real labels

- **Synthetic hand-drawn input**: render exact geometry with noise (Vitruvion: Gaussian-process
  wobble; ours: `make_rough.py`). The model learns to undo the noise.
- **Augmentation that keeps labels valid**: DAVINCI's constraint-preserving transformations move one
  point and let the solver re-satisfy every constraint, giving a new, correctly labelled sketch.
- **Rendering self-supervision** (PICASSO): render the predicted primitives and compare the picture
  with the input. Needs no labels, so it works on real sketches.

## Metrics you'll see

| Metric | Meaning |
|---|---|
| Token accuracy (Acc) | Share of output tokens (type, each parameter bin) that are exactly right |
| PF1 (primitive F1) | A primitive counts if its type is right and all parameters are within a tolerance (e.g. 5 bins) |
| CF1 (constraint F1) | A constraint counts only if its type is right *and* its primitives were matched |
| Chamfer distance (CD) | Average distance from each point of drawing A to the nearest point of B, and back |
| ParamMSE / ImgMSE | Squared error of parameters / of rendered pixels |
| Bits per primitive | How well a generative model predicts data (lower is better) |
| Perplexity | Same idea per token |

## Interaction vocabulary

- **Beautification**: turning a rough stroke into clean geometry that respects relations with what's
  already there.
- **Candidates / suggestions**: when a stroke is ambiguous, offer several interpretations to pick from
  (Igarashi, ShipShape).
- **Context conditioning**: feeding the current state (the drawing so far) to the model with the new
  strokes (Sketch2CAD).
- **Locality / preservation**: an edit should change only what it affects, and never what the user
  already accepted. In a raster diffusion model this must be learned or enforced with masks; with
  explicit primitives it's guaranteed by construction.
