# Cadification vocabulary: primitives and constraints

*Last updated: 2026-12-21. Status: decided (work plan phase 2, step 1); implemented by
`cad_trials/drawings/link3d.py` and `constraints.py`.*

The output language of cadification: what a 2D CAD drawing of a part seen in a parallel view is made
of, and the constraints we label and predict. Everything in phase 2 implements this page: the
exporter extension, the constraint labeler, the solver, and later the models.

Background: [concepts: what survives a parallel projection](../deep-dives/concepts.md#what-survives-a-parallel-projection).

## Principles

1. **A label must hold in the exact drawing and have a reason in 3D.** A relation that is true in the
   drawing only by accident of the viewpoint (two unrelated edges that happen to look parallel) is
   not a constraint. Every label records its reason (`basis`, below).
2. **Core constraints hold in any parallel view; view-dependent ones only where faces are seen
   straight on.** The labeler decides per edge using the 3D part and the camera, so the same part
   gets different labels in its front and 3/4 views.
3. **Only relations, no numbers.** No dimensions, distances or angles (as in Vitruvion and DAVINCI).
   Dimensions are a possible later extension.
4. **Compact.** Groups of the same relation are stored as a star around one anchor, not as every pair.

## Coordinates

Same as the exporter's edge JSON: normalized drawing units (the part's longest bounding-box side is
1), y pointing down, angles in degrees. Labels are computed on the exact exported geometry, so their
tolerances are tight (below). Tolerances for *inferring* constraints from rough strokes are a separate
matter for the cadification methods.

## Primitives

The exporter's six edge types, unchanged:

| Type | Parameters | Degrees of freedom | Sub-references |
|---|---|---|---|
| `line` | `p0`, `p1` | 4 | `start`, `end`, `whole` |
| `arc` (circular) | `center`, `radius`, `start_deg`, `end_deg` (clockwise on screen) | 5 | `start`, `end`, `center`, `whole` |
| `circle` | `center`, `radius` | 3 | `center`, `whole` |
| `ellipse` | `center`, `radii` [major, minor], `rotation_deg` (major axis) | 5 | `center`, `whole` |
| `ellipse_arc` | ellipse + `start_deg`, `end_deg` (parametric, from the major axis) | 7 | `start`, `end`, `center`, `whole` |
| `bspline` | `degree`, `poles`, `knots` (`approx` if fitted) | 2 × poles | `start`, `end`, `whole` |

Circles and circular arcs appear only where a circle is seen straight on; in other views circles
become ellipses. B-splines are a fallback (outlines of revolved or free-form surfaces); they take part
only in coincident, point-on and tangent constraints.

Each edge keeps its `kind`: `sharp` (a model edge) or `outline` (a silhouette, with no edge on the
model).

## Constraints

A constraint references primitives, optionally a sub-reference of each: `[edge index, sub-ref]`.

### Core: hold in every parallel view

| Constraint | References | Holds in the drawing when (2D test) | Reason in 3D (`intent`) |
|---|---|---|---|
| `coincident` | point, point (`start`/`end`) | endpoints within τp | the 3D endpoints are the same vertex |
| `point_on` | point, curve (`whole`) | endpoint on the curve's interior within τp (a T-junction) | the 3D endpoint lies on the 3D curve |
| `parallel` | line, line | directions within τa | the 3D directions are parallel |
| `collinear` | line, line | same infinite line within τp, τa | the 3D lines are the same line |
| `tangent` | curve, curve/line at a shared endpoint | coincident and tangents within τa | the 3D edges meet with the same tangent |
| `concentric` | two of circle / arc / ellipse / ellipse_arc (`center`) | centers within τp | the 3D circles are coaxial (centers on one axis, parallel normals) |
| `midpoint` | point, line | point is the line's midpoint within τp | same in 3D |
| `equal_length` | line, line, **parallel only** | lengths within τr | the 3D lengths are equal (parallel projection keeps length ratios of parallel segments) |
| `same_orientation` | two ellipses / ellipse arcs | same rotation (τa) and same axis ratio (τr) | the 3D circles lie in parallel planes |
| `equal` | two of circle / arc / ellipse / ellipse_arc | same radii (τr) and, for ellipses, same rotation | the 3D circles have equal radius and parallel normals |
| `vertical` | line | direction vertical in the drawing within τa | the 3D direction is the part's up axis (Z), and the camera has no roll |

`vertical` is core only because our cameras keep the part's up axis pointing up in the drawing,
which is also how people draw. A rotated sketch would break it; at inference time tolerances absorb
small rotations.

Lines labelled `vertical` or `horizontal` get no `parallel` links among themselves (implied), and no
`perpendicular` between a vertical and a horizontal line (implied).

### View-dependent: hold only for edges on faces seen straight on

An edge is **frontal** if it lies in a plane parallel to the drawing (for a line: its 3D direction is
perpendicular to the view direction, so it appears at true length; for a circle: its normal is along
the view direction, so it appears as a true circle). View-dependent constraints are labelled only
when **every** referenced edge is frontal.

| Constraint | References | 2D test | Reason in 3D |
|---|---|---|---|
| `perpendicular` | line, line | directions at 90° within τa | perpendicular in 3D, both frontal |
| `horizontal` | line | direction horizontal within τa | 3D direction is a part axis (X or Y), frontal |
| `vertical` (non-Z) | line | direction vertical within τa | 3D direction is a part axis other than Z, frontal (e.g. Y edges in the top view) |
| `equal_length` (non-parallel) | line, line | lengths within τr | equal in 3D, both frontal |

In an orthographic view every face parallel to the drawing is frontal, which is the flat-profile
setting of SketchGraphs. In a general 3/4 view almost nothing is frontal. True circles (type
`circle`/`arc`) are already frontal by construction.

**Isometric views** (not produced by our exporter, but common in real sketches) would add
`equal_length` along the three axis directions. Defined here for later; not labelled yet.

### Not in the vocabulary

Dimensions (distance, length, radius, angle), symmetry and mirror, fix, construction geometry,
offsets with numbers. Most need numbers or 3+ references; symmetry may be added later.

## Basis: why a constraint holds

Every label carries one of:

| `basis` | Meaning | Example |
|---|---|---|
| `intent` | Holds on the 3D part (the 3D test above) | two edges of the same face are parallel |
| `visibility` | Holds only because of occlusion: an edge disappears behind a nearer one, so the drawn line ends on the occluder (`point_on` / `coincident`) | the back edge of a box stopping at the front face's outline |
| `silhouette` | Involves an `outline` edge, which has no 3D edge; the 2D relation is exact by the geometry of silhouettes | a cylinder's side line tangent to its end ellipses |

Relations that hold in the drawing for none of these reasons are **accidental** and are not labelled.
Their number is reported in the labeler's statistics, since it tells us how often a 2D-only labeler
would have been wrong.

`visibility` constraints are real constraints of the 2D drawing (they keep it consistent when edited)
but not of the part. Models should predict them; evaluations can report them separately.

## Tolerances for labelling (exact geometry)

| Symbol | Value | Used for |
|---|---|---|
| τp | 1e-5 (normalized units) | positions: coincidence, point-on, centers, collinearity |
| τa | 0.01° | directions: parallel, vertical, perpendicular, tangent |
| τr | 1e-4 (relative) | lengths, radii, axis ratios |
| τ3 | 1e-5 / 0.01° | the same tests in 3D |

The exporter's geometry is exact to about 1e-6, so these leave margin without admitting near-misses.
To be checked against the label statistics on the local sample (step 5).

## Storage

One file per drawing next to the existing ones: `view_<view>.constraints.json`

```json
{
  "view_type": "oblique",
  "frontal": [3, 7, 12],
  "src3d": {"0": [14], "1": [14, 15], "2": [], "...": "..."},
  "constraints": [
    {"type": "parallel",   "refs": [[0, "whole"], [4, "whole"]],  "class": "core", "basis": "intent"},
    {"type": "coincident", "refs": [[0, "end"], [1, "start"]],    "class": "core", "basis": "intent"},
    {"type": "point_on",   "refs": [[9, "end"], [2, "whole"]],    "class": "core", "basis": "visibility"},
    {"type": "tangent",    "refs": [[5, "end"], [6, "start"]],    "class": "core", "basis": "silhouette"}
  ],
  "accidental": 2
}
```

- `view_type`: `orthographic` (view direction along a part axis) or `oblique`.
- `frontal`: indices of frontal edges.
- `src3d`: for each 2D edge, the 3D model edges it came from (several if cleanup merged pieces; empty
  for outlines). Found by projecting every model edge with the same camera and matching curves; where
  several project onto the same 2D curve, the one nearest the viewer is the visible one.
- Groups (all parallel lines of one direction, all endpoints at one corner, all coaxial circles) are
  stored as a star: every member references the group's lowest-index edge.

## Implementation (2026-12-21)

| Code | What it does |
|---|---|
| `cad_trials/drawings/link3d.py` | Links each drawn edge to its 3D model edge(s): every model edge is projected with the same camera and matched to the drawn curves (tolerance 1.5e-4); where several overlap, the one nearest the viewer wins; a source must cover ≥ 25% of the best source's samples. Also `is_frontal`, `view_type`, and `lift` (2D point → visible 3D point). |
| `cad_trials/drawings/constraints.py` | The labeler: every relation in this page, its 2D test, its 3D reason, stars for groups, accidental / unverified counts. Analytic tangents for arcs, ellipses and B-splines. |
| `cad_trials/drawings/export.py` | Writes `view_<view>.constraints.json` for every drawing. |
| `cad_trials/drawings/constraint_stats.py` | Label statistics and a review sheet with the labels drawn on the drawings. |
| `cad_trials/cadify/solver.py` | A least-squares constraint solver for this vocabulary, ellipses included (see below). |

**Checks.** Unit tests on a box, cylinder, plate with a hole, slotted block and a stepped block
(occlusion), in 3/4, front and top views: exact expected labels (e.g. a 3/4 box: 11 coincident, 3
vertical, 4 parallel, 6 equal length, all `intent`); every labelled constraint has residual < 1e-6 on
the exact geometry; the stepped block's hidden slab edges are labelled `visibility`.

**Local sample (2026-12-21).** The first 50 parts of ABC chunk 0000 (23 kept with the 4 DeepCAD test
parts) → 115 drawings, 16,857 labels: about 135 per orthographic and 164 per 3/4 drawing (54 and 76
edges). Most common: coincident 6,367, tangent 3,255, point-on 2,536, equal length 1,369, vertical
809, parallel 793. Basis: intent 64%, silhouette 26%, visibility 9%. View-dependent labels appear only
in orthographic views (593), as intended. **5.1% of relations true in the drawing were rejected as
accidental**; spot checks show real coincidences (e.g. two slanted edges in a plane x = const that look
parallel from the top; curves tangent only in projection). Every label holds on the exact geometry
within the labelling tolerances (worst: parallel 1.6e-4, i.e. edges parallel to 0.009° on the part).
Labelling adds about 20% to export time (8.8 s per kept part on a Mac).

Problems found on real parts and fixed: STEP files often store straight lines and circles as
B-splines, which hid their 3D direction or circle (now recognized: accidental rejections fell from
10.8% to 5.1%); loose matching linked tiny edges to neighbours (tolerance tightened to 1.5e-4); B-spline
end tangents and 3D tangents of generic curves are now exact; tangencies where one edge disappears
behind another are labelled `visibility`.

**Solver.** SolveSpace has no ellipse entity and FreeCAD is a heavy install, so the spike is our own:
find the primitives closest to the given ones that satisfy every constraint (scipy least squares,
constraint residuals weighted 1000×). On the test parts, after perturbing every parameter by σ = 0.005,
it restores all constraints (residual < 1e-7) and moves the geometry by < 0.05. B-splines are held
fixed and constraints on them skipped. FreeCAD's solver can still cross-check it on the cluster.
On the local sample: from the exact geometry it satisfies every label in all drawings tried; after
perturbing every parameter by 0.005 (0.5% of the part) it restores all constraints in 22 of 25
drawings (median largest move 0.011), about 5 s per drawing with a sparse Jacobian and staged
weights (1e3 → 1e5 → 1e7). The 3 failures have edges shorter than the perturbation (flipped or
collapsed); at 0.001, 2 of them solve. **Open:** ABC 00000026 view obl1 still leaves 11 constraints
unsatisfied at 0.001 — check before relying on the solver for fitting.

## Decisions (2026-12-21)

1. `vertical` stays core (our cameras and people both draw the up axis vertical); tolerances at
   inference handle slightly rotated sketches.
2. `visibility` constraints are predicted by the models like any other: they keep the 2D drawing
   consistent when it is edited.
3. Symmetry is deferred. It survives a parallel projection as an affine (skewed) symmetry, but is the
   hardest relation to label and use; revisit after the fitting baseline.
