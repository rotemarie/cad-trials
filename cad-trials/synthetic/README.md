# Synthetic rough sketches for fine-tuning Deep Sketch Vectorization

`make_rough.py` replaces the repo's Illustrator brush step (`dataset/AI_add_brushes.jsx`),
which needs an Adobe Illustrator license we don't have. Source drawings: CAD-VGDrawing
`svg_raw` (Drawing2CAD release, 157,591 DeepCAD models × 4 views, clean SVG).

## Datasets

Four datasets are involved. All 3D models in ABC, DeepCAD and CAD-VGDrawing come from the same
source, Onshape's public CAD documents, so each is a filtered or converted version of the one above it.

| Dataset | What it holds | Role here |
|---|---|---|
| ABC | ~1M 3D CAD models (B-rep) | fallback source of complex parts |
| DeepCAD | 178,238 sketch-and-extrude models from ABC | the 3D models behind CAD-VGDrawing |
| CAD-VGDrawing | 157,591 DeepCAD models × 4 clean SVG views | clean drawings for synthetic training pairs |
| CADSketchNet | 801 hand-drawn + 58,696 computer-generated sketches | real test sketches |

### How each was made

- **ABC** ([Koch et al., CVPR 2019](https://deep-geometry.github.io/abc-dataset)). About one million
  models downloaded through Onshape's public interface as STEP files (exact B-rep: faces, edges,
  curves). Open Cascade reads them, and Gmsh meshes them. The collection is not curated: it contains
  duplicates, broken models and trivial shapes (single boxes or cylinders).
- **DeepCAD** ([Wu et al., ICCV 2021](https://arxiv.org/abs/2105.09492)). Starts from ABC. For each
  model, Onshape's scripting language (FeatureScript) reads the construction history. Any model that
  uses an operation other than sketch and extrude (fillet, revolve, chamfer, shell, ...) is discarded.
  The rest are stored as command sequences. Split 90/5/5 into train/validation/test.
- **CAD-VGDrawing** ([Qin et al., ACM MM 2025](https://arxiv.org/abs/2508.18733)). Takes DeepCAD's
  STEP files and runs a FreeCAD script that uses FreeCAD's TechDraw module to make 4 views (front, top,
  right and an isometric front-top-right view) and export each as SVG (see below). CairoSVG then
  rasterizes them to PNG. Models where the export failed or looked wrong were removed (161,407 left),
  then only drawings with ≤ 100 SVG commands were kept (157,591).
- **CADSketchNet** ([Manda et al., C&G 2021](https://arxiv.org/abs/2107.06212)). Two parts:
  - *Hand-drawn:* about 50 people with CAD experience, mostly engineering students, each saw a 3D model
    and drew it on a tablet from a view of their choice. One sketch for each of the 801 models
    (42 classes) of the Engineering Shape Benchmark. The chosen view was checked against 20 standard
    views of the model, and wrong ones were redrawn. Sketches were cleaned in Autodesk Sketchbook
    and checked by experts.
  - *Computer-generated:* for each of the 58,696 models of the Mechanical Components Benchmark,
    20 views were rendered, about 70 volunteers picked one, and edge detection (a weighted
    Canny method) turned that image into a sketch.

### What an SVG export is

SVG (Scalable Vector Graphics) is a text file that lists shapes as drawing commands, not pixels.
For example, `<path d="M 10 10 L 90 10 C 95 10 100 15 100 20"/>` means "move to (10, 10), draw a line
to (90, 10), then a curve to (100, 20)" (illustrative, not taken from the dataset). It can be scaled to
any size without blurring, and every line's exact endpoints are known.

An *SVG export* of a 3D CAD model projects the model's edges onto a 2D view plane, as in a technical
drawing, and saves those edges as SVG commands. That is how a 3D part becomes a clean, exact 2D drawing,
and it is the "clean" half of each synthetic pair. CAD-VGDrawing's oblique (isometric) views,
on DeepCAD parts:

![CAD-VGDrawing isometric views](../envs/assets/cadvgdrawing_random.png)

### DeepCAD vs. ABC parts

DeepCAD: 20 random models from its test split, rendered here from
[the test meshes on Hugging Face](https://huggingface.co/datasets/maksimko123/deepcad_test_mesh):

![DeepCAD random parts](../envs/assets/deepcad_random.png)

ABC: Figure 2 of the ABC paper, "random examples from the dataset":

![ABC random parts](../envs/assets/abc_random.png)

For comparison, CADSketchNet sketches. Hand-drawn (the test set):

![CADSketchNet hand-drawn](../envs/assets/cadsketchnet_handdrawn.png)

Computer-generated, from the Mechanical Components Benchmark:

![CADSketchNet computer-generated](../envs/assets/cadsketchnet_compgen.png)

### Why ABC is the fallback

DeepCAD keeps only sketch-and-extrude parts, so its parts are mostly plates, blocks, cylinders and
holes. It has no fillets, revolved shapes, threads, gears or cast housings. CADSketchNet contains
all of these (elbows, motor bodies, gears, springs). ABC has them because it was never filtered by
operation.

It is a fallback, not the default, for three reasons:
1. **No drawings yet.** ABC has only 3D files. We would need to run our own SVG export, for
   example by reusing CAD-VGDrawing's FreeCAD/TechDraw approach on ABC's STEP files.
2. **Needs cleaning.** ABC is uncurated (duplicates, broken models, trivial boxes), so it needs
   filtering first.
3. **Not yet shown to matter.** We first check whether a model fine-tuned on simple DeepCAD drawings
   still fails on complex real sketches. Only then is the extra work worth it.

## What the original step does (checked in the repo source)

- Applies one of 7 brush styles with a random stroke width per path, then exports an
  anti-aliased RGBA PNG at the SVG's own pixel size. **Geometry is never changed.**
- Training (`dataset/s1_sketchy.py`) reads `svg/<name>.svg`, `gt/<name>.npz` and
  `png/<style>/<name>.png`, asserts PNG size == SVG `width`/`height`, crops 256 px patches,
  and adds paper texture, JPEG compression, flips and rotation itself.

## What ours does

- Fits each drawing so its long side fills 60–90% of a **768 px** canvas, the operating size
  chosen in the catalogue, with a random offset. Drops slivers (short/long side < 0.1) and drawings with
  fewer than 2 strokes.
- Writes the clean drawing to `svg/` at canvas coordinates (the training code ignores `viewBox`).
- Renders 9 styles to `png/00`–`png/08`:

| Folder | Style |
|---|---|
| 00 | clean pen |
| 01 | pencil, strong grain |
| 02 | tapered pen (pressure falls off at ends) |
| 03 | tablet: solid dark-grey ~1 px with light grain, matched to CADSketchNet at 768 px |
| 04 | tablet + wobble (≤2 px) + overshoot up to 8 px / undershoot up to 3 px at line ends |
| 05 | tablet + partially retraced (doubled) strokes, 0.6–2 px apart |
| 06 | tablet + small breaks (2–6 px) |
| 08 | Lee et al. 2019's line augmentation as the paper describes it (no code was released): strokes as quadratic Béziers, each curve cut into M_c pieces and drawn M_s times (both Poisson(3), 0 read as 1), Gaussian noise with std scale·α·log(length) on every control point, α ∈ {30, 40, 50}. `scale` (`--lee-scale`, default 0.01) is our rescaling: the paper doesn't give units. Their background/illumination changes and hatch fills are not included. |
| 07 | tablet sketch after Lee et al. 2019: wobble that grows with stroke length (a·log(1+length), a = 0.3–0.55, one value per drawing), long strokes drawn as 2+ overlapping pieces, random re-traces, lumpy closed loops that over- or under-close |

  Strokes are split at sharp corners with probability 0.6, mimicking pen lifts, so over- and
  undershoots also happen at corners.
- Style 07's offsets are taken along the clean curve's normals and clipped to 3.6 px, so its ink
  stays inside the ~4.5 px band the training targets cover (overshoots past line ends excepted).
  Its roughness is tuned by eye against CADSketchNet, not yet measured.
- Ink outside the targets' 4.5 px band, mean over 7 ABC drawings: style 04 0.4%, style 07 0.1%,
  style 08 0.0% / 0.6% / 6.0% / 18.8% at `--lee-scale` 0.005 / 0.01 / 0.02 / 0.04. Style 08 looks
  like a multi-stroke pencil rough (Lee's domain), not like a CADSketchNet tablet sketch, which is
  closer to style 07 with `--sketch-geometry`. Its ellipses are hairier than in Lee's pipeline because
  our quadratic fit (0.4 px tolerance) cuts each ellipse into many short curves, each re-drawn M_c x M_s
  times.
- `--sketch-geometry` makes the drawing's large-scale geometry hand-drawn too, before the target SVG
  is written, so the target and all 8 styles share it (design:
  `docs/superpowers/specs/2026-12-18-sketched-geometry-design.md`). Per drawing: lines bow (up to 2%
  of their span, 8 px max), loops get 2–4 smooth lobes (3–6% of their radius) and a ±6% aspect
  change, each corner moves by its own offset (0.4–0.9% of the drawing's size, at most 12% of its
  shortest stroke), and a smooth global warp drifts proportions (1–2.5% of the size). Touching
  strokes stay touching: bows and lumps are pinned where another stroke ends on them, loops that
  share a centre distort together, and T-junction ends move with their host stroke. The target then
  shows what the person meant to draw; the exact geometry stays in the exporter's JSON, reachable
  through the index's canvas transform.
- `index_<shard>.csv` has a header: `name, source, scale, offset_x, offset_y, sketch_geometry,
  geo_seed`. Canvas px = source SVG units × scale + offset.
- Training targets always come from the target SVG, so styles 04–07 teach the model to snap back
  to the clean line: close small gaps, trim overshoots, merge doubled lines. These are the failures
  found in `../catalogue/README.md`.
- Output names are 7-digit integers, because the repo's `utils/ndc_tools.py` parses names with `int()`.
  `index_<shard>.csv` maps each number to its source SVG, as a path relative to the input folder
  (e.g. `abc/00000050/view_obl0.svg`). The per-drawing random seed comes from that path too, so files
  that share a name in different folders get different roughening.
- Deterministic: the same seed gives byte-identical output.

## Checks done (19 mixed-view drawings)

- Every style covers ≥ 99.7% of the clean drawing within 3 px, and at most 0.03% of the ink lies more
  than 4 px from it.
- Visual comparison with a real CADSketchNet sketch at 768 px:
  ![synthetic vs real](../envs/assets/synthetic_vs_real.png)
  (left: real CADSketchNet; then styles 03, 04, 05). Stroke appearance matches. Real sketches
  are still geometrically rougher overall (lumpier ellipses, larger wobble) than style 04.
- Cost: ~0.4 s and ~145 KB per drawing (all 7 styles).

## Usage

The input can be CAD-VGDrawing's `svg_raw` or the output of our own exporter
(`python -m cad_trials.drawings.export`, see `../cad_trials/drawings/`), whose folders hold
`view_{front,top,right,obl0,obl1}.svg` per part. `--exclude-views front,top,right` keeps only the
oblique views.

```bash
python make_rough.py <svg_raw dir> <repo>/data/full --n 40000 --shard K --nshards N
```

Then, from the repo, the ground-truth steps as in its README (paths are fixed relative to `utils/`):

```bash
python dataset/junction_detection.py data/full/svg -o data/full/keypt -x
cd utils && python ndc_tools.py          # writes data/full/gt, uses 32 processes
```
