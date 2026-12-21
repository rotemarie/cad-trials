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
<out>/<source>/<id>/view_<view>.constraints.json   constraint labels, checked in 3D (since 2026-12-21)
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

Constraint JSON (since 2026-12-21; definitions in `encyclopedia/pieces/vocabulary.md`): `view_type`
(`orthographic` / `oblique`), `frontal` (edges in a plane parallel to the drawing), `src3d` (the model
edges each drawn edge came from), `constraints` (each with `type`, `refs` = [[edge, start|end|center|whole],
…], `class` = `core` / `view_dependent`, `basis` = `intent` / `visibility` / `silhouette`), and the
counts of relations true in 2D but not labelled (`accidental`, `unverified`). Code:
`cad_trials/drawings/link3d.py` (2D→3D link), `constraints.py` (labeler). Summary and review sheet:
`python -m cad_trials.drawings.constraint_stats <out>`. Labelling adds about 20% to a part's export
time, so the default `--timeout` is now 90 s (was 60 s).

Known label quirk: when a cylinder's seam lies exactly on its silhouette (an axis-aligned cylinder in
the front/top/right views), that one side line is labelled `sharp` instead of `outline`. The line
itself is correct.

Part statuses: `ok`, or `skipped:` + `load_failed`, `no_solid`, `multi_body`, `trivial` (plain box or
≤ 3 faces), `duplicate` (same geometry earlier in the shard), `empty_view`, `too_dense` (> 400 edges
in a view), `inconsistent` (an SVG did not trace its JSON edges within 1e-4), `timeout` (> 90 s; 60 s before 2026-12-21),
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

## Pilot results (cluster, 2026-12-14)

Inputs: ABC chunk 0000 (10,000 STEP parts) and a fixed random 10,000 DeepCAD JSON files
(`--sample 10000`, seed 0), 32-shard array jobs on the CPU partition.

**DeepCAD JSON → STEP:** 9,840 ok (98.4%); 101 `failed:empty_sequence`, 41 `failed:invalid`,
18 Open Cascade errors (`StdFail_NotDone` 15, `Standard_ConstructionError` 2,
`Standard_NullObject` 1).

**Export, per source:**

| Status | ABC | DeepCAD |
|---|---|---|
| ok | 5,618 (56%) | 6,614 (67% of 9,840) |
| multi_body | 3,409 | 554 |
| trivial | 424 | 2,517 |
| too_dense | 262 | 34 |
| no_solid | 126 | 0 |
| timeout | 78 | 2 |
| empty_view | 31 | 0 |
| duplicate (within shard) | 17 | 103 |
| error:Standard_ConstructionError | 16 | 0 |
| inconsistent | 14 | 7 |
| load_failed | 1 | 9 |
| crash | 4 | 0 |

**After `finalize`:** 11,232 unique parts: 10,061 train, 583 val, 588 test (89.6 / 5.2 / 5.2%).
1,000 more were dropped as `duplicate_cross` (same id or geometry as a part already kept from
another shard or source).

Run notes:
- ABC kept more than the first 50 parts suggested (56% vs 36%); multi-body parts are 34% of the
  chunk, not 44%.
- A quarter of DeepCAD is trivial (a plain box or cylinder), consistent with DeepCAD being simple.
- One ABC task ran out of its 8 GB on a single large part; rerunning it with `--mem=32G` finished
  it. Four tasks (2 per source) crashed on a race reading `nshards.txt` at start-up, since fixed.
- Group storage `/groups/asharf_group` was over quota, so jobs could not write there; the run used
  `/home/ariero/cad-trials`.

**Contact sheets** (50 random kept parts per source, all 5 views) look like technical drawings:
no seam lines, no tangent lines, holes and threads where expected.
- ABC: motors with shafts, hex nuts with threads, pulleys, bellows, an aluminium extrusion profile,
  brackets, clamps. A few parts are far busier than any CADSketchNet sketch (e.g. 00005603).
- DeepCAD: simpler and prismatic (plates with holes, blocks with pockets, brackets, a hook),
  in the same drawing style as ABC.
- Thin parts give near-degenerate views: a long profile or a thin plate seen edge-on is almost a
  single line (ABC 00002314, 00004039; DeepCAD 00457887, 00179186). `make_rough.py` drops drawings
  whose short side is under 10% of the long side, so most of these never reach training.

Still to do: compare 20 of our DeepCAD drawings with CAD-VGDrawing's for the same ids.
