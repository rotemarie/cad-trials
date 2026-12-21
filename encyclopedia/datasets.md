# Datasets

*Last updated: 2026-12-19*

Every dataset we use or checked, how they relate, what one item looks like, what we did with it, and
where the files are. Sources merged here: `cad-trials/synthetic/README.md`, `cad-trials/synthetic/EXPORT.md`,
the archived `PROJECT_SUMMARY.md`, the December advisor update, and our own checks.

## The family tree

```
Onshape (online CAD tool; millions of public user models)
  └─ ABC            ~1M 3D models as STEP files. Uncurated.
       └─ DeepCAD   178,238 of ABC's models: only those built purely with sketch + extrude.
                    Stored as construction sequences (JSON), not solids. Same ids as ABC.
            └─ CAD-VGDrawing   157,591 DeepCAD models × 4 clean SVG views (released with Drawing2CAD)

Engineering Shape Benchmark (ESB, 801 parts) ──► CADSketchNet Dataset-B: 801 real hand-drawn sketches
                                             └─► SketchCleanNet: clean hand traces of the same parts
Mechanical Components Benchmark (MCB) ─────────► CADSketchNet Dataset-A: 58,696 computer-generated sketches

Ours, derived from the above:
  ABC + DeepCAD ──drawing exporter──► 11,232 parts × 5 labelled clean views   (pilot)
  clean SVGs ─────make_rough.py─────► rough synthetic sketches, 7 styles      (built, not yet at scale)
  CADSketchNet B ─stratified sample─► 84 real sketches for the vectorizer catalogue
```

## The core problem the data has to solve

Training needs **pairs**: an input plus the correct answer. For the vectorizer that is (rough sketch,
clean drawing); for cadification (drawing, exact primitives and junctions); for a possible 3D branch
(drawing, 3D model). **No public dataset pairs a real hand-drawn sketch with its clean or CAD
counterpart.** So we follow the SketchCleanNet precedent: **train on synthetic pairs made from CAD
models, test on real sketches.** Every derived dataset below exists to make those pairs.

## Summary table

| Dataset | One item | Size | Role for us | Main weakness |
|---|---|---|---|---|
| [ABC](#abc) | One 3D part, STEP file | ~1M (we use chunk 0000: 10,000) | Source of complex parts for training drawings | Uncurated; a third of parts are multi-body |
| [DeepCAD](#deepcad) | One construction sequence, JSON | 178,238 | Simple parts; the only source of build recipes | Sketch + extrude only; a quarter are trivial |
| [CAD-VGDrawing](#cad-vgdrawing) | 4 clean SVG views of a DeepCAD part | 157,591 | First clean-drawing source; style reference | Simple parts; SVG has no primitive labels |
| [CADSketchNet B](#cadsketchnet) | A real tablet sketch, PNG | 801 | **The test set** (real sketches) | No clean or CAD answer for the sketch itself |
| [CADSketchNet A](#cadsketchnet) | An edge-detected render, PNG | 58,696 | Not used yet | Not hand-drawn |
| [SketchCleanNet](#sketchcleannet) | A clean hand trace, PNG | ~801 | Checked; no pairing to B | No mapping to the rough sketches |
| [Our exported drawings](#our-exported-drawings) | 5 views (SVG + label JSON) of one part | 11,232 parts (pilot) | Training data for vectorizer and cadification | Pilot size only |
| [Our synthetic rough sketches](#our-synthetic-rough-sketches) | 9 roughened PNGs of one clean SVG | 19,750 drawings (2026-12-18) | Cadification's realistic input (through the released vectorizer); fine-tuning pairs if ever needed | Real sketches are still rougher |

---

## ABC

**Paper:** Koch et al., "ABC: A Big CAD Model Dataset for Geometric Deep Learning", CVPR 2019.
[deep-geometry.github.io/abc-dataset](https://deep-geometry.github.io/abc-dataset)

**What it is.** About one million CAD models downloaded from Onshape's public documents. Each part
comes as an exact **STEP** file (B-rep: every face, edge and curve). ABC also releases meshes, curve
and surface type labels, and Onshape's raw feature lists, which we have not downloaded. Released in
chunks of 10,000 models (chunk 0000 is ~1.6 GB of 7z).

**Why we use it.** It was never filtered by operation, so it has what real mechanical sketches show:
fillets, revolved shapes, threads, holes, housings, gears.

**Weaknesses.** Uncurated: duplicates, broken files, plain boxes. 34% of chunk 0000 are multi-body
files (several separate parts side by side), which we skip.

**Does it have a 3D answer?** Yes, the finished solid (STEP). No usable recipe: the Onshape feature
lists are in Onshape's internal format and cannot be run directly. Parts that are also in DeepCAD get
DeepCAD's recipe through the shared id.

![ABC random parts](../cad-trials/envs/assets/abc_random.png)
*Figure 2 of the ABC paper: random examples.*

**What we did.** Downloaded chunk 0000 (STEP), exported every part to 5 labelled 2D views: 5,618 of
10,000 kept. See [Our exported drawings](#our-exported-drawings).

**Files.** Local: `data/abc/retrieve` (the 7z download), `data/abc/step_0000/<id>/…step` (extracted).
Cluster: the same layout under the repo on `/home/ariero/cad-trials`.

## DeepCAD

**Paper:** Wu, Xiao, Zheng, "DeepCAD: A Deep Generative Network for Computer-Aided Design Models",
ICCV 2021. [arXiv 2105.09492](https://arxiv.org/abs/2105.09492)

**What it is.** The authors took ABC models and used Onshape's scripting language to read each one's
construction history. Any model using an operation other than sketch and extrude (fillet, revolve,
chamfer, shell, …) was dropped. The remaining 178,238 are stored as **construction sequences**: JSON
files listing sketches (profiles of lines, arcs, circles) and extrudes (distance, direction, add/cut).
Split 90/5/5 into train/validation/test. Also released as `.h5` arrays for training.

**Same ids as ABC.** Checked on 30 parts: the same id is the same part. But DeepCAD sequences
sometimes leave features out (e.g. 00000168 lost its holes, 00000272 a recess, 00000330 its slots),
and DeepCAD fuses separate bodies into one solid. So when a part is in both, we keep the ABC copy.

**Does it have a 3D answer?** Yes, both: the recipe (JSON) and the solid we build from it (STEP).

![DeepCAD random parts](../cad-trials/envs/assets/deepcad_random.png)
*20 random DeepCAD test parts, rendered from the test meshes on Hugging Face.*

**What we did.** Ported DeepCAD's own JSON → solid builder to our environment
([`deepcad_step.py`](../cad-trials/cad_trials/drawings/deepcad_step.py)) and converted a fixed random
10,000: 9,840 OK (98.4%), 101 empty sequences, 41 invalid solids, 18 Open Cascade errors. Then
exported them like ABC: 6,614 kept. A quarter were trivial (plain box or cylinder).

**Example.** Part 00717314, "M5 Spacer". Recipe: sketch two concentric circles (r = 2.65 mm and 5 mm),
extrude the ring 6 mm. Its labelled drawings are shown in
[the exporter page](pieces/drawing-exporter.md#a-worked-example).

**Files.** Local: `data/deepcad/cad_json.tar.gz` (unpacks to `cad_json/<4 digits>/<id>.json`). Test
fixtures: [`cad-trials/tests/data/deepcad_json/`](../cad-trials/tests/data/deepcad_json/).

## CAD-VGDrawing

**Paper:** Qin et al., "Drawing2CAD: Sequence-to-Sequence Learning for CAD Generation from Vector
Drawings", ACM MM 2025. [arXiv 2508.18733](https://arxiv.org/abs/2508.18733)

**What it is.** DeepCAD's parts drawn as clean technical drawings. FreeCAD's TechDraw module projected
each STEP file into 4 views (front, top, right, and an isometric front-top-right view) and saved each
as SVG; CairoSVG rasterized them to PNG. Failed or wrong exports were removed (161,407 left), then only
drawings with ≤ 100 SVG commands were kept: 157,591. Each drawing is paired with its DeepCAD sequence,
because Drawing2CAD learns drawing → sequence.

![CAD-VGDrawing isometric views](../cad-trials/envs/assets/cadvgdrawing_random.png)
*Random isometric views.*

![CAD-VGDrawing complexity range](../cad-trials/envs/assets/cadvgdrawing_complexity.png)
*Isometric views from simple to complex.*

**Role.** Our first source of clean drawings for synthetic pairs (`svg_raw` folder), and the style
reference for our own exporter. **Limits:** simple sketch-and-extrude parts only, at most ~100 segments
per drawing, and plain SVG paths with no primitive types or connectivity. Those limits are why we
built the exporter.

**Still to do.** Compare 20 of our DeepCAD drawings with CAD-VGDrawing's for the same ids.

## CADSketchNet

**Paper:** Manda et al., "CADSketchNet – An Annotated Sketch Dataset for 3D CAD Model Retrieval with
Deep Neural Networks", Computers & Graphics 2021. [arXiv 2107.06212](https://arxiv.org/abs/2107.06212),
repo `bharadwaj-manda/CADSketchNet`, licence CC BY-NC-SA 4.0 (non-commercial).

Built for **retrieval** (find the 3D model matching a sketch), not for CAD reconstruction. Two parts:

- **Dataset-B (hand-drawn), our test set.** About 50 people with CAD experience, mostly engineering
  students, each looked at a 3D model and drew it on a tablet from a view of their choice. One sketch
  for each of the 801 models (42 categories) of the Engineering Shape Benchmark (ESB). The chosen view
  was checked against 20 standard views and wrong ones were redrawn; sketches were cleaned in
  Autodesk Sketchbook and checked by experts.
- **Dataset-A (computer-generated).** For each of the 58,696 models (68 categories) of the Mechanical
  Components Benchmark (MCB), 20 views were rendered, ~70 volunteers picked one, and a weighted Canny
  edge detector turned the image into a "sketch".

| Dataset-B (real hand-drawn) | Dataset-A (computer-generated) |
|---|---|
| ![B](../cad-trials/envs/assets/cadsketchnet_handdrawn.png) | ![A](../cad-trials/envs/assets/cadsketchnet_compgen.png) |

![Random Dataset-B sketches](../cad-trials/envs/assets/cadsketchnet_b_random.png)
*Random Dataset-B sketches.*

**What the download actually contains (checked 2026-11-18).** `datasetB.zip` → `ESB_Sketches/`, one
folder per category (`Nuts`, `Handles`, `90 degree elbows`, …), files like `001_1.png`. 800 files
found, one short of the documented 801. Image size: 82 of our 84 sampled sketches are 2048×1536; the 2
Nuts are 1920×976. Strokes are ~2.4 px wide at 2048 px, mid-grey with a grainy texture.

**What the sketches are like.** 3D parts drawn from an oblique view, so circles appear as ellipses and
parallel edges may converge. No hidden lines. More complex than DeepCAD parts: elbows, motor bodies,
gears, springs.

**What we did.** Sampled 84 sketches (2 per category, fixed seed) and ran the vectorizer on them: the
[failure catalogue](pieces/vectorizer.md#what-we-found-the-failure-catalogue-rq1). They are the real test
set for cadification.

## SketchCleanNet

**Papers:** Manda et al., "SketchCleanNet", 2022; Kosalaraman et al., "SketchCleanGAN", Computers &
Graphics 2024. Repo `bharadwaj-manda/SketchCleanNet`, CC BY-NC-SA 4.0.

**What it is.** Clean sketches traced by hand for the ESB CAD models, intended to go with
CADSketchNet's rough sketches of the same models.

**What we found.** `sketchcleannet_gt.zip` → `SketchCleanNet_Data/{Train Data, Validation Data}/`,
flat files numbered globally (`88.png`, `162.png`), no category folders. **Neither release maps a
hand-drawn sketch to its clean trace**, and the numbering schemes don't correspond. Reading the papers
confirmed the authors never used such a pairing: they trained on *computer-generated* rough sketches
and used hand-drawn ones only for testing. This is the precedent for our synthetic-pair approach.

| Dataset-B example ("Nuts/001_1.png") | SketchCleanNet example ("88.png") |
|---|---|
| ![rough](../cad-trials/envs/assets/cadsketchnet_b_example.png) | ![clean](../cad-trials/envs/assets/sketchcleannet_gt_example.png) |

*Not a matched pair: shown for style only (one is a nut, the other a bolt).*

## Our exported drawings

**What.** Every kept ABC and DeepCAD part drawn as 5 clean views (front, top, right, two random 3/4
views), each as an SVG plus a JSON answer key: the type and exact parameters of every edge, and where
edges meet. How it's made: [pieces/drawing-exporter.md](pieces/drawing-exporter.md).

**Pilot (2026-12-14):** ABC chunk 0000 + 10,000 random DeepCAD parts → **11,232 unique parts**
(10,061 train / 583 val / 588 test), ≈ 56,000 labelled drawings. Splits are by part, so no test part
was seen from another angle in training.

| ABC sample (rows = parts; columns = front, top, right, obl0, obl1) | DeepCAD sample |
|---|---|
| ![ABC](assets/export_sample_abc.png) | ![DeepCAD](assets/export_sample_deepcad.png) |

*Black = sharp edges, blue = outlines (silhouettes of curved surfaces).*

**Files.** Cluster: `/home/ariero/cad-trials/data/drawings/<source>/<id>/view_<view>.{svg,json}`,
`parts.csv`. (Group storage `/groups/asharf_group` was over quota at the time.) Local: only the
contact sheets in `data/drawings/`.

## Our synthetic rough sketches

**What.** Each exported clean drawing rendered as a fake hand sketch in 9 styles on a 768 px canvas,
in the layout the vectorizer's training code reads. With `--sketch-geometry` the drawing's
large-scale geometry is made hand-drawn first (bowed lines, lumpy holes, shifted corners), for the
target and every style alike; the exact geometry stays in the exporter's JSON, reachable through the
index's canvas transform. How it's made and checked:
[pieces/vectorizer.md](pieces/vectorizer.md#fine-tuning-data-the-synthetic-rough-sketch-generator).

![Clean vs fully sketched](assets/sketch_geometry_examples.png)

**Status (2026-12-18).** Generated on the cluster for the **training split, oblique views only, with
`--sketch-geometry`**: **19,750 drawings** (10,061 parts × 2 views, minus ~2% slivers), 9 styles each,
in `/home/ariero/Deep-Sketch-Vectorization/data/full`. Validation split not generated yet.

---

## Checked and ruled out

- **UniSketch** (Lin, He, Fan, AAAI 2026; `skylark1003/UniSketch`; Hugging Face
  `unisketch/unisketch-subset`, `-full`). 3.8M sketches, but they are **precise parametric sketches**
  (7 primitive types, 23 constraint types, the SketchGraphs/Vitruvion lineage), not freehand. Its image
  files are literally `image_clean.tar.gz`. Possibly useful later as clean 2D CAD sketch data.
- **Liao et al., "Freehand Sketch Generation from Mechanical Components"** (ACM MM 2024). A generator
  of freehand-looking sketches from CAD parts. Releases code only: no weights, no dataset. Replaced by
  our own `make_rough.py`.
- **cad2sketch** (Hähnlein et al., SIGGRAPH Asia 2022). Needs a live Onshape account and the
  commercial Gurobi solver, and the authors warn against bulk dataset generation (accounts may be
  blocked).

## Known but not downloaded

- **SketchGraphs** (Seff et al., 2020): ~15M parametric 2D CAD sketches from Onshape, stored as graphs
  of primitives and constraints. The training set behind Vitruvion, PICASSO, DAVINCI and SketchDNN.
  Likely relevant for learned cadification (RQ2).
- **OrthoCAD-322K** (Mahajan et al., 2025): ~322k vector orthographic drawings (DXF) paired with 3D
  models. Precise CAD exports, not sketches.
- **OpenSketch** (Gryaditskaya et al., SIGGRAPH Asia 2019): real product-design sketches with
  registered 3D models. Was the planned benchmark for the archived 3D plan.
