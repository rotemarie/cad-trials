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
`"approx": true` were fitted to an unusual curve type. B-splines of degree > 3 are exact in the JSON
and fitted with cubics (≤ 1e-6) in the SVG, since SVG only has cubic curves.

Known label quirk: when a cylinder's seam lies exactly on its silhouette (an axis-aligned cylinder in
the front/top/right views), that one side line is labelled `sharp` instead of `outline`. The line
itself is correct.

Part statuses: `ok`, or `skipped:` + `load_failed`, `no_solid`, `multi_body`, `trivial` (plain box or
≤ 3 faces), `duplicate` (same geometry earlier in the shard), `empty_view`, `too_dense` (> 400 edges
in a view), `inconsistent` (an SVG did not trace its JSON edges within 1e-4), `timeout` (> 60 s),
`crash`, `error:<type>`. After finalize also `duplicate_cross`
(same ABC id or geometry as a part kept from another shard or source; ABC wins).

## Preparing the data (once, on the cluster)

Copy the downloads (in `data/` locally, which git ignores) to the cluster, then from the repo root
in `probe-common`:

```bash
pip install py7zr    # 7-zip reader, if the cluster has no 7z command

# ABC chunk 0000, STEP format (the NYU download is named "retrieve"): 10,000 parts, one folder each
python -c "import py7zr; py7zr.SevenZipFile('data/abc/retrieve').extractall('data/abc/step_0000')"

# DeepCAD construction sequences (~178k JSON files under cad_json/<4 digits>/)
tar -xzf data/deepcad/cad_json.tar.gz -C data/deepcad

# DeepCAD JSON -> STEP for a fixed random 10,000 (32-shard array job; rerunning resumes)
sbatch cad-trials/slurm/deepcad_to_step.sbatch data/deepcad/cad_json data/deepcad/step 10000
```

The converter (`cad_trials/drawings/deepcad_step.py`) is DeepCAD's own solid builder, ported from
pythonOCC to OCP so it runs in `probe-common`; DeepCAD's parsing code is copied unchanged into
`cad_trials/drawings/deepcad_cadlib/` (MIT license). `data/deepcad/step/convert_<shard>.csv` logs
each file: `ok`, `failed:empty_sequence` (DeepCAD's parser finds no extrusions; DeepCAD's own export
fails on these too), `failed:invalid` (the built solid fails Open Cascade's validity check), or
`failed:<error>`.

## Running

On the cluster, `probe-common` environment, from the repo root:

```bash
# 1. export (32-shard array jobs; rerunning resumes). Start the DeepCAD one after the
#    conversion job above has finished.
sbatch cad-trials/slurm/export_drawings.sbatch data/abc/step_0000 data/drawings abc
sbatch cad-trials/slurm/export_drawings.sbatch data/deepcad/step  data/drawings deepcad

# 2. merge indexes, dedupe across sources, assign splits
python -m cad_trials.drawings.finalize data/drawings

# 3. look at 50 random parts per source (writes data/drawings/contact_<source>.png)
python -m cad_trials.drawings.contact_sheet data/drawings --source abc
python -m cad_trials.drawings.contact_sheet data/drawings --source deepcad

# 4. rough sketches for fine-tuning (see README.md), one split at a time, kept parts only.
#    <dsv> = the Deep Sketch Vectorization repo; e.g. oblique views only:
python cad-trials/synthetic/make_rough.py data/drawings <dsv>/data/train \
    --parts data/drawings/parts.csv --split train --exclude-views front,top,right
```

The job uses 32 shards (`NSHARDS` in the script, matching `--array 0-31`). To rerun only some
tasks, `sbatch --array=5,17 ...` keeps the shard count at 32. The exporter records the shard count in
`data/drawings/<source>/nshards.txt` and refuses to run into the same folder with a different count.

Without `--parts`, `make_rough.py` takes every SVG under the folder, including duplicates removed by
`finalize`, all splits mixed together, and any `<id>.tmp` folder left by a killed shard.

Note: the exporter runs parts in a separate "spawn" worker process, so call it via
`python -m cad_trials.drawings.export` or from a script file; running it from code fed to Python on
stdin makes every part fail with `skipped:crash`.

## Decisions

- **Multi-body parts are skipped** (2026-12-14). In the first 50 ABC parts, 22 (44%) hold more than
  one solid. They are often several separate parts laid out side by side, or overlapping copies,
  so drawing them together would not look like a sketch of one part. Skipping them leaves about a
  third of each ABC chunk; more chunks add volume (about 3,500 usable parts per 1.6 GB chunk).
  Revisit if data runs short: e.g. keep multi-body parts whose bodies touch.

## Local checks so far (2026-12-14)

**First 50 ABC parts** (chunk 0000, ids 00000000-00000049), on a Mac, one process:

| Status | Parts |
|---|---|
| ok | 18 |
| skipped: multi_body | 22 |
| skipped: too_dense | 5 |
| skipped: trivial | 3 |
| skipped: timeout | 2 |

About 7 s per part. Drawings checked by eye on a contact sheet (bolts with threads, a knurled knob,
brackets, a clamp, a bone plate). One part has the word "Onshape" engraved on it, drawn as text.
These 50 parts exposed two bugs (a degree-10 spline drawn 0.007 off in the SVG; the SVG/JSON check
sampling too sparsely), both fixed before the table above.

**DeepCAD id = ABC id: yes.** The first 30 DeepCAD files of folder `0000` and the ABC parts with
the same ids were exported and compared. Every pair that exported from both is visibly the same
part. Only 6 of those 15 pairs have equal geometry hashes, because:
- DeepCAD sequences sometimes leave features out. E.g. 00000168 has 2 sketches but 1 extrusion, so
  its holes are missing; 00000272 lost a recess and 00000330 its slots. The ABC version is complete.
- DeepCAD fuses "new body" extrusions into one solid, so some parts that ABC stores as several
  bodies (skipped as multi_body) come out of DeepCAD as one (00000062, 00000069, 00000137).
- Face splits differ between Onshape and Open Cascade, which changes the face counts in the hash.

So `finalize` matching parts by id (not only by hash) is needed, and keeping the ABC copy is right.
4 of the 30 DeepCAD files have empty sequences (`failed:empty_sequence`).

## Pilot results

Not run yet on the cluster.

To fill in after the pilot:
- Parts kept / skipped by reason, per source.
- Edges per view (median, 90th percentile), per source.
- Seconds per part.
- Contact sheets, and 20 of our DeepCAD drawings next to CAD-VGDrawing's for the same ids.
