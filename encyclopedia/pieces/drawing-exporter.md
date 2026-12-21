# Piece 2: Drawing exporter (3D CAD part → labelled 2D drawings)

*Last updated: 2026-12-15*

**Job in the pipeline:** make the clean half of every synthetic training pair, with an exact answer
key. Feeds vectorizer fine-tuning (through `make_rough.py`) and, later, cadification.
**Status:** built and tested (2026-12-14); pilot run on ABC chunk 0000 + 10k DeepCAD parts → 11,232
parts × 5 views.

Code: [`cad-trials/cad_trials/drawings/`](../../cad-trials/cad_trials/drawings/). Runbook (commands,
statuses, decisions): [`cad-trials/synthetic/EXPORT.md`](../../cad-trials/synthetic/EXPORT.md). Design:
[`docs/superpowers/specs/2026-12-14-cad-to-2d-drawing-export-design.md`](../../docs/superpowers/specs/2026-12-14-cad-to-2d-drawing-export-design.md).

## Why we built it

- **CAD-VGDrawing is too simple:** only sketch-and-extrude DeepCAD parts, ≤ ~100 segments. Real
  sketches show fillets, revolved parts, threads, housings. ABC has those parts, but no drawings.
- **CAD-VGDrawing has no labels:** its SVGs are plain drawing commands. Nothing says "this is a circle
  of radius 0.27" or "these two lines meet here". Cadification needs exactly that as its answer key.
- **One exporter for both ABC and DeepCAD**, so both have the same line rules and style. Otherwise a
  model could learn "style = complexity".

**Approach chosen:** Open Cascade's hidden-line removal (HLR), called from Python through the OCP
bindings that come with CadQuery (already in the `probe-common` environment). It reads STEP directly
and returns exact, typed curves. Rejected: FreeCAD TechDraw (what CAD-VGDrawing used; heavy to run
headless on the cluster) and tracing rendered images (approximate lines defeat the purpose).

## How it works, for each part

1. **Load and filter** (`filters.py`). Skip and log the reason if the STEP fails to load, has no
   solid, has more than one solid (`multi_body`), is trivial (≤ 6 faces all planar, i.e. a box; or
   ≤ 3 faces), duplicates an earlier part's geometry hash, or has more than 400 edges in any view
   (`too_dense`, so drawings stay drawable). 60 s timeout per part.
2. **Normalize** (`project.py`). Center the bounding box at the origin and scale the longest side to 1,
   so tolerances mean the same thing for every part.
3. **Choose 5 cameras** (`views.py`). Orthographic `front`, `top`, `right` (Z up), and two oblique 3/4
   views `obl0`, `obl1`: azimuth random within two different quadrants (kept 15° away from the quadrant
   borders so three faces show), elevation 20°–40° above the horizon. Seeded by part id, so it's
   reproducible.
4. **Hidden-line removal** (`project.py`). Open Cascade computes which edges are visible from the
   camera. **Kept:** visible sharp edges, and visible **outlines** (silhouettes of curved surfaces, e.g.
   the side lines of a cylinder, which are not edges of the model but which anyone would draw).
   **Dropped:** hidden edges, **seam** edges (a bookkeeping edge where a round surface closes on
   itself), and **smooth** edges where two faces meet tangentially (e.g. a fillet's boundary; faces
   within 1° count as tangent). This is technical-drawing convention and matches CADSketchNet, which
   never shows hidden lines.
5. **Clean up** (`edges.py`). Drop edges shorter than 0.2% of the view's extent; merge collinear or
   co-circular pieces that HLR split at visibility changes.
6. **Classify** each edge from its exact curve type, projected to 2D (see [the labels](#the-labels)).
   Unusual curve types are sampled and fitted as a B-spline, flagged `"approx": true`.
7. **Rebuild connectivity.** HLR does not keep the 3D model's vertices, so connections are found in
   2D: endpoints within 1e-6 of each other become a `corner`; an endpoint lying on another edge's
   interior becomes a `T`.
8. **Write** (`writers.py`). SVG and JSON from the same edge list in one pass, then a consistency check
   (every JSON edge must lie on its SVG path within 1e-4; fails → `inconsistent`, skipped). Circles
   and ellipses become SVG arcs; B-splines become cubic Béziers (degree > 3 is fitted within 1e-6 in
   the SVG and stays exact in the JSON).

**DeepCAD needs one extra step first.** DeepCAD ships construction sequences (JSON), not solids.
[`deepcad_step.py`](../../cad-trials/cad_trials/drawings/deepcad_step.py) is DeepCAD's own solid
builder, ported from pythonOCC to OCP; DeepCAD's parsing code is copied unchanged into
`deepcad_cadlib/` (MIT). It writes a STEP per part, which is then exported like any ABC part.

**After all shards: `finalize`** (`finalize.py`). Merges the shard indexes, removes parts present in
both sources (same ABC id **or** same geometry; the ABC copy wins because DeepCAD sometimes drops
features), and assigns train/val/test **by part**, so all 5 views of a part land in the same split.

**Visual QA:** `contact_sheet.py` draws 50 random kept parts × 5 views.

## Outputs

```
<out>/<source>/<id>/view_<view>.svg    clean drawing, one <path> per edge, y pointing down
<out>/<source>/<id>/view_<view>.json   answer key for that SVG
<out>/<source>/<id>/view_<view>.constraints.json   constraint labels, checked in 3D (2026-12-21)
<out>/<source>/index_<shard>.csv       one row per part: status, geometry hash, edges per view, seconds
<out>/parts.csv                        after finalize: kept parts and their split
<out>/contact_<source>.png             visual QA sheet
```

## The labels

`edges[i]` in the JSON describes the i-th `<path>` in the SVG.

**Type: one of 6 primitives**

| `type` | Fields | When it shows up |
|---|---|---|
| `line` | `p0`, `p1` | Straight edges |
| `circle` | `center`, `radius` | A round edge seen straight on |
| `arc` | `center`, `radius`, `start_deg`, `end_deg` | Part of a circle seen straight on |
| `ellipse` | `center`, `radii`, `rotation_deg` | A circle seen at an angle: every hole and round edge in an oblique view |
| `ellipse_arc` | the same + `start_deg`, `end_deg` | Part of a circle seen at an angle |
| `bspline` | `degree`, `poles`, `knots` (+ `approx`) | Anything else: outlines of revolved or free-form surfaces, spline edges |

Arc angles grow clockwise on screen (y-down frame); ellipse angles are parametric, from the major axis.

**Kind:** `sharp` (a real model edge, where faces meet at an angle) or `outline` (a silhouette; no
edge exists on the model there).

**Junctions:** `corner` (endpoints meet) or `T` (an endpoint lies on another edge's interior).

**Camera:** view direction, up vector, azimuth, elevation.

**Not stored:** constraints (parallel, tangent, concentric, equal). They can be computed later from
the exact geometry. Known quirk: when a cylinder's seam lies exactly on its silhouette (axis-aligned
cylinders in front/top/right), that side line is labelled `sharp` instead of `outline`; the line itself
is correct.

## A worked example

DeepCAD part **00717314, "M5 Spacer"**: a short tube. Recipe (DeepCAD JSON): sketch two concentric
circles, r = 2.65 mm and 5 mm; extrude the ring 6 mm.

![Labelled views](../assets/example_labels_deepcad_00717314.png)
*Black = sharp, orange = outline, green = corner, red = T.*

`view_top.json` holds two circles: center (0, 0), radius 0.5 and 0.27 (normalized units). `view_obl0.json`:

```
0: ellipse_arc  center (0, 0.25)   radii (0.5, 0.27)  0°→180°   sharp     bottom rim, front half only
1: ellipse      center (0, -0.25)  radii (0.5, 0.27)            sharp     top rim
2: ellipse      center (0, -0.25)  radii (0.27, 0.15)           sharp     hole
3: line         (-0.5, -0.25) → (-0.5, 0.25)                    outline   left side
4: line         ( 0.5, -0.25) → ( 0.5, 0.25)                    outline   right side
junctions: corner[0,3] corner[0,4] T[1,3] T[1,4]
```

The side lines end *on* the top ellipse, which continues past them: hence `T`.

## Two kinds of answer from one part

- **2D answer** = what one drawing contains: the edge JSON. Different for each of the 5 views. This
  is the target for cadification.
- **3D answer** = the object: the STEP solid (every source), and for DeepCAD parts also the
  construction sequence. One per part, shared by all 5 views. The 2D answer is the 3D answer
  projected through a camera, which is exactly what this exporter computes. The source id is kept, so
  a possible 3D branch can use the same drawings.

## Pilot results (cluster, 2026-12-14)

ABC chunk 0000 (10,000 parts) and a fixed random 10,000 DeepCAD files (seed 0), 32-shard array jobs on
the CPU partition.

| Status | ABC | DeepCAD (of 9,840 converted) |
|---|---|---|
| ok | 5,618 (56%) | 6,614 (67%) |
| multi_body | 3,409 | 554 |
| trivial | 424 | 2,517 |
| too_dense | 262 | 34 |
| no_solid | 126 | 0 |
| timeout | 78 | 2 |
| empty_view | 31 | 0 |
| duplicate (within shard) | 17 | 103 |
| other errors (construction, inconsistent, load, crash) | 35 | 16 |

**After finalize: 11,232 unique parts**: 10,061 train, 583 val, 588 test (89.6 / 5.2 / 5.2%). 1,000
more dropped as cross-source duplicates. About 7 s per ABC part on a Mac; ABC yields about 3,500
usable parts per 1.6 GB chunk.

| ABC sample | DeepCAD sample |
|---|---|
| ![](../assets/export_sample_abc.png) | ![](../assets/export_sample_deepcad.png) |

**What the contact sheets show.** Technical-drawing style: no seam lines, no tangent lines, holes and
threads where expected. ABC: motors with shafts, threaded hex nuts, pulleys, bellows, an extrusion
profile, brackets, clamps; a few far busier than any CADSketchNet sketch (e.g. 00005603). DeepCAD:
simpler, prismatic (plates with holes, blocks with pockets, brackets), same style. Thin parts seen
edge-on are nearly a single line; `make_rough.py` drops those (short/long side < 0.1).

## Decisions log

- **2026-12-14:** multi-body parts skipped (often several separate parts laid side by side). Revisit
  if data runs short, e.g. keep bodies that touch.
- **2026-12-14:** no hidden lines in any view (CADSketchNet never shows them; `make_rough.py` has no
  dashed style).
- **2026-12-14:** splits by part, never by view; cross-source duplicates matched by id and by geometry.
- **2026-12-14:** run notes: one ABC shard needed 32 GB for one large part; a start-up race on
  `nshards.txt` was fixed; group storage was over quota, so output is in `/home/ariero/cad-trials`.

- **2026-12-21:** constraint labels added to every drawing (`view_<view>.constraints.json`): each
  drawn edge is linked back to its 3D model edge, and relations are labelled only when they also hold
  on the part (or come from occlusion or a silhouette). Definitions and format:
  [vocabulary.md](vocabulary.md). Default timeout raised from 60 s to 90 s.

## Next steps

- Re-export the pilot on the cluster so every drawing gets its constraint labels.
- Compare 20 of our DeepCAD drawings with CAD-VGDrawing's for the same ids (style check).
- Decide whether to export more ABC chunks (about 3,500 usable parts each).
- Use the edge JSON as ground truth when designing cadification.
