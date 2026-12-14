# CAD → 2D drawing export (ABC + DeepCAD) — design

Date: 2026-12-14. Status: draft for approval.

## Intent

Build clean 2D line drawings, with exact per-edge ground truth, from real 3D CAD parts. They are the
clean half of synthetic training pairs: `cad-trials/synthetic/make_rough.py` turns each clean SVG
into rough sketch renderings, already in Deep Sketch Vectorization's training layout.

Why: there is no real hand-drawn ↔ clean paired data. CAD-VGDrawing (the current clean source) has
only simple sketch-and-extrude DeepCAD parts and stores plain SVG paths with no primitive types or
connectivity. ABC adds the complex parts that CADSketchNet contains (fillets, revolves, holes,
housings), and our own exporter adds the ground truth cadification needs.

The same export feeds both thesis stages:
- **Vectorization fine-tuning:** rough (from `make_rough.py`) → clean SVG.
- **Cadification (later):** clean drawing → exact primitives and which primitives meet.
  Constraints are not exported; they are computed later from the exact geometry.

## Goals

- One exporter for both **ABC** and **DeepCAD**, so every drawing follows the same line rules,
  views and output format.
- Per part: **2 oblique views + front, top, right** = 5 drawings.
- Per drawing: an SVG that `make_rough.py` reads unchanged, and a JSON file with exact edge ground truth.
- A pilot on **one ABC chunk (10k parts)** plus a matching DeepCAD subset, then scale if it works.

## Non-goals

- No learning, no training. This is deterministic geometry.
- No constraint labels (parallel, tangent, ...) at export time.
- No 3D targets (construction history) beyond keeping the source ID.
- Not replacing CAD-VGDrawing: it stays the reference for style and the data for early
  fine-tuning runs.

## Anti-goals (fails even if it runs)

- ABC and DeepCAD drawings that differ in style, so a model can learn "style = complexity".
- Drawings that contain lines a person would never draw (seam lines, tangent lines between smooth
  faces), or that miss lines a person would draw (outlines of cylinders and spheres).
- An edge JSON that does not match the SVG exactly.

## Constraints

- Runs on the BGU cluster under Slurm, sharded by chunk/index, like the existing `slurm/*.sbatch`.
- `make_rough.py` input contract: SVG of plain `<path>` elements, coordinates in user units, no
  transforms. It rescales each drawing to the canvas itself.
- ABC STEP files come in 7z chunks of 10k models. ABC is uncurated: duplicates, broken
  models, trivial shapes.
- DeepCAD ships JSON construction sequences, not STEP. STEP files must be built from them (see
  Open items).

## Approaches considered

1. **Open Cascade hidden-line removal from Python — chosen.** Reads STEP directly; returns visible
   edges and outlines of curved surfaces as exact curves with their types. Light install.
2. **FreeCAD TechDraw (what CAD-VGDrawing used).** Can also return typed projected edges
   (`TechDraw.projectEx`) and would match CAD-VGDrawing's style by construction, but it is a heavy
   application to run headless on the cluster. Since we set the line rules ourselves for both
   datasets, style matching is no longer a reason to use it.
3. **Render meshes and trace edges as images.** Rejected: approximate lines defeat the purpose.

Decided with the user: approach 1, one exporter for ABC and DeepCAD, CAD-VGDrawing kept as reference.

**My call:** use the OCP bindings already installed with cadquery in the `probe-common` environment,
rather than a new pythonOCC environment. Same Open Cascade algorithms (`HLRBRep_Algo` / `HLRBRep_HLRToShape`).

## Design

### Pipeline

```
STEP ─► load + filter ─► normalize ─► for each of 5 views:
          hidden-line removal ─► edge cleanup ─► SVG + edges JSON + preview PNG
```

1. **Load + filter.** Skip a part and log why if it: fails to load; has no solid; has more than one
   solid (keep only single-body parts in the pilot); has a duplicate geometry hash (ABC); is trivial
   (≤ 6 faces and all planar, i.e. a plain box; also single-cylinder-like parts with ≤ 3 faces);
   or produces more than a maximum edge count in any view (default 400, so drawings stay
   drawable).
2. **Normalize.** Center at the bounding-box center and scale to a unit bounding box, so
   tolerances are the same for every part.
3. **Views.** Orthographic projection in all 5.
   - front (−Y looking +Y), top (+Z looking −Z), right (+X looking −X), Z up;
   - 2 oblique views: azimuth uniform in each of two different quadrants, elevation 20°–40°
     above the horizon, so that each oblique view sees three faces like an isometric.
   - Seeded per part ID (deterministic).
4. **Hidden-line removal.** Keep visible sharp edges and visible outlines (silhouettes of curved
   surfaces). Drop hidden edges, seam edges, and smooth edges (where two faces meet tangentially,
   e.g. fillet boundaries). This matches technical-drawing convention and CADSketchNet sketches.
5. **Edge cleanup.** Drop edges shorter than a minimum length (default 0.002 of the view's extent).
   Merge collinear or co-circular pieces that HLR split at visibility changes, if they are contiguous.
6. **Classify each edge** from its Open Cascade curve type, projected into 2D:
   `line`, `circle`, `arc`, `ellipse`, `ellipse_arc`, `bspline` (anything else is sampled into a
   B-spline and flagged).
7. **Connectivity.** HLR output does not keep the 3D model's vertices, so connections are rebuilt
   in 2D: endpoints within 1e-6 (normalized units) of each other become one junction. T-junctions
   (an endpoint touching another edge's interior) are also recorded.
8. **Write outputs** (below). The SVG and JSON are written from the same edge list in one pass,
   so they always match.

### Outputs

Per source part `<src>` (`abc` or `deepcad`) and ID `<id>`:

```
<out>/<src>/<id>/
  view_front.svg   view_top.svg   view_right.svg   view_obl0.svg   view_obl1.svg
  view_*.json      # edge ground truth, one per view
  view_*.png       # small preview raster (optional, for visual QA)
<out>/<src>/index_<shard>.csv   # id, source path, status (ok / skipped + reason), per-view edge counts
```

SVG: one `<path>` per edge, absolute coordinates in normalized drawing units, y pointing down, no
transforms, stroke only. Circles and ellipses are written as arcs (`A`) and B-splines as cubic
Béziers (`C`), so `svgpathtools` reads them.

Edge JSON (per view):

```json
{
  "source": "abc", "id": "00000050", "view": "obl0",
  "camera": {"dir": [x, y, z], "up": [x, y, z], "azimuth_deg": 0, "elevation_deg": 0},
  "edges": [
    {"i": 0, "type": "line",   "p0": [x, y], "p1": [x, y], "kind": "sharp"},
    {"i": 1, "type": "ellipse_arc", "center": [x, y], "radii": [a, b], "rotation_deg": 0,
     "start_deg": 0, "end_deg": 90, "kind": "outline"},
    {"i": 2, "type": "bspline", "degree": 3, "poles": [[x, y]], "knots": [], "kind": "sharp"}
  ],
  "junctions": [{"point": [x, y], "edges": [0, 1], "type": "corner"},
                {"point": [x, y], "edges": [2, 5], "type": "T"}]
}
```

`kind` records whether the edge came from a sharp 3D edge or a silhouette outline.

### Running

- Module `cad-trials/cad_trials/data/export_drawings.py`, CLI:
  `python -m cad_trials.data.export_drawings <step dir> <out> --source abc --shard K --nshards N`.
- Slurm script `cad-trials/slurm/export_drawings.sbatch`, array job over shards, `probe-common` env.
- A per-part timeout (default 60 s) so one pathological part cannot stall a shard.
- Then `make_rough.py` on `<out>/<src>/*/view_*.svg`. Its `index` CSV must keep the
  mapping back to `<src>/<id>/<view>` so the edge JSON can be found from each training sample.

### Checks

- Unit tests on hand-built shapes with known answers: a box (9 visible edges in the oblique views,
  4 in each orthographic view), a cylinder (outline lines present, seam absent), a filleted box
  (no tangent lines), a plate with a hole (circle in top view, ellipse in oblique).
- SVG ↔ JSON consistency: sample every edge from the JSON and check it lies on the SVG path.
- Visual QA: a contact sheet of 50 random ABC and 50 random DeepCAD parts × 5 views.
- Style match: our DeepCAD drawings next to CAD-VGDrawing's for the same IDs.
- Pilot report: parts kept / skipped by reason, edge-count distribution per source, time per part.

## Calls made during review (my calls; correct if wrong)

- **No hidden lines in any view, front/top/right included.** Technical drawings often show hidden
  edges as dashed lines, but CADSketchNet sketches never do, and `make_rough.py` has no dashed style.
  One rule for all views keeps them consistent.
- **Splits by part, never by view.** All 5 views of a part go to the same train/val/test split, so
  the model is never tested on a part it saw from another angle.
- **DeepCAD is a subset of ABC.** The same part can appear in both sources, so splits are assigned
  by ABC ID across both sources, and a part exported from both is kept once.
- **Pilot DeepCAD subset:** 10k random DeepCAD parts, matching the 10k ABC chunk.

## Open items (for the builder)

- **DeepCAD STEP files.** DeepCAD's release has JSON sequences. Either run DeepCAD's own
  JSON→STEP export (`cadlib`, pythonOCC) once in a separate environment, or port its small
  sketch/extrude builder to OCP. Builder picks; record which.
- **ABC download.** Fetch chunk 0000 of the STEP data (`abc_0000_step_v00.7z`) to the cluster; the exact URL
  comes from the ABC download list.
- **Smooth-edge detection.** Use Open Cascade's continuity flags; if unreliable on ABC data, compare
  the normals of the two faces along the edge (smooth if within 1°).
- **Defaults** (edge cap 400, min edge length, elevation range) are starting points; adjust after
  the first contact sheet and record the change.
