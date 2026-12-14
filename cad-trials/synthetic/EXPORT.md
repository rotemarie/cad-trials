# Exporting clean 2D drawings from ABC and DeepCAD

Code: `cad_trials/drawings/`. Design: `docs/superpowers/specs/2026-12-14-cad-to-2d-drawing-export-design.md`.

Each STEP part becomes 5 clean line drawings, `front`, `top`, `right` and two oblique views
(`obl0`, `obl1`, a random 3/4 view from above, seeded by the part id). Each drawing is an SVG that
`make_rough.py` reads as-is, plus a JSON file with the exact geometry of every edge.

## What is drawn

- Visible edges and the outlines of curved surfaces (the side lines of a cylinder, the rim of a sphere).
- Not drawn: hidden edges, seam lines, and lines where two faces meet smoothly (e.g. where a fillet
  meets a flat face). This is technical-drawing convention. A part rounded on every edge therefore
  shows only its silhouette in oblique views.
- Parts are scaled so the longest side of their bounding box is 1 and centered at the origin.

## Outputs

```
<out>/<source>/<id>/view_<view>.svg    clean drawing, one <path> per edge, y down
<out>/<source>/<id>/view_<view>.json   edge ground truth (below)
<out>/<source>/index_<shard>.csv       one row per part: status, geometry hash, edges per view, seconds
<out>/parts.csv                        after finalize: kept parts and their train/val/test split
<out>/contact_<source>.png             visual QA sheet
```

Edge JSON: `edges[i]` matches the i-th `<path>` in the SVG. Each edge has a `type`
(`line`, `circle`, `arc`, `ellipse`, `ellipse_arc`, `bspline`) with its exact parameters, and a `kind`
(`sharp` for a model edge, `outline` for a silhouette). Arc angles grow clockwise on screen (the y-down
frame); ellipse angles are parametric, from the major axis. `junctions` lists where edges meet:
`corner` (endpoints meet) or `T` (an endpoint lies on another edge). `bspline` edges with
`"approx": true` were fitted to an unusual curve type.

Part statuses: `ok`, or `skipped:` + `load_failed`, `no_solid`, `multi_body`, `trivial` (plain box or
≤ 3 faces), `duplicate` (same geometry earlier in the shard), `empty_view`, `too_dense` (> 400 edges
in a view), `timeout` (> 60 s), `crash`, `error:<type>`. After finalize also `duplicate_cross`
(same ABC id or geometry as a part kept from another shard or source; ABC wins).

## Running

On the cluster, `probe-common` environment, from the repo root:

```bash
# 1. export (32-shard array job; rerunning resumes)
sbatch cad-trials/slurm/export_drawings.sbatch <abc_step_dir>     <out> abc
sbatch cad-trials/slurm/export_drawings.sbatch <deepcad_step_dir> <out> deepcad

# 2. merge indexes, dedupe across sources, assign splits
python -m cad_trials.drawings.finalize <out>

# 3. look at 50 random parts per source
python -m cad_trials.drawings.contact_sheet <out> --source abc
python -m cad_trials.drawings.contact_sheet <out> --source deepcad

# 4. rough sketches for fine-tuning (see README.md); e.g. oblique views only:
python cad-trials/synthetic/make_rough.py <out> <repo>/data/full --exclude-views front,top,right
```

Note: the exporter runs parts in a separate "spawn" worker process, so call it via
`python -m cad_trials.drawings.export` or from a script file; running it from code fed to Python on
stdin makes every part fail with `skipped:crash`.

## Pilot results

Not run yet: waiting for ABC chunk 0000 and the DeepCAD STEP files on the cluster.

To fill in after the pilot:
- **DeepCAD id = ABC id?** For 20 parts present in both, do both sources give the same geometry hash?
  (`finalize` assumes they share ids; if not, splits must be keyed by hash.)
- Parts kept / skipped by reason, per source.
- Edges per view (median, 90th percentile), per source.
- Seconds per part.
- Contact sheets, and 20 of our DeepCAD drawings next to CAD-VGDrawing's for the same ids.
