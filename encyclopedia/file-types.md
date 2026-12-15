# File types and representations

*Last updated: 2026-12-15*

What each format actually contains, not just its name, and where it shows up in this project.

## The big distinctions first

**Raster vs. vector (2D)**
- **Raster** = a grid of pixels, each with a colour. A photo, a scan, a PNG. It has no idea what a
  "line" is; a line is just dark pixels next to each other. Real sketches are raster.
- **Vector** = a list of shapes with exact coordinates: "a line from (10, 10) to (90, 10)". It can be
  scaled to any size without blurring, and every endpoint is known. Clean drawings are vector.
- **Vectorization** turns raster into vector (stage 1 of the pipeline). **Rasterization/rendering**
  turns vector into raster (what `make_rough.py` does to make fake sketches).

**Plain vector vs. labelled primitives (2D)**
- An SVG path says *how to draw* something, e.g. as cubic curves. It does not say "this is a circle of
  radius 5". Our edge JSON files add that label. A CAD drawing additionally has **constraints**
  (parallel, tangent, coincident), which no file in the project stores yet.

**Four ways to store a 3D shape**

| Representation | What it is | Exact? | Editable? | Formats here |
|---|---|---|---|---|
| **Construction history** ("recipe") | The steps that build the part: sketch a profile, extrude 6 mm, cut a hole | Yes | **Yes**: change a number, rebuild | DeepCAD JSON, `.h5`, native CAD files, CadQuery code |
| **B-rep** (boundary representation) | The finished solid: every face, edge and corner as exact math, and how they connect | Yes | Only by hand in a CAD tool | `.step` |
| **Mesh** | The surface as many small triangles | No (approximate) | No | `.stl`, `.obj` |
| **Point cloud** | Just points sampled on the surface | No | No | `.ply` |

A recipe can be run to get a B-rep; a B-rep can be triangulated into a mesh; a mesh can be sampled
into a point cloud. Going the other way (mesh → B-rep → recipe) is the hard "reverse engineering"
problem.

## Formats

### 2D images and drawings

| Extension | What's inside | In this project |
|---|---|---|
| `.png` | Raster image, lossless. Can have transparency (RGBA) | Real CADSketchNet sketches, synthetic rough sketches (`png/00`–`png/06`), figures, contact sheets |
| `.jpg` / `.jpeg` | Raster image, lossy compression (small artifacts around edges) | Phone photos in the archive. The vectorizer's training adds JPEG artifacts on purpose |
| `.svg` | Vector drawing as XML text. Each `<path d="M 10 10 L 90 10 C …">` is a list of drawing commands: `M` move, `L` line, `C` cubic Bézier curve, `A` elliptical arc | Clean drawings from CAD-VGDrawing and our exporter; vectorizer output |
| `.dxf` | AutoCAD's 2D/3D drawing exchange format (lines, arcs, layers, dimensions) | Only in the literature (OrthoCAD-322K) |

### Our own label files

| File | What's inside |
|---|---|
| `view_<view>.json` (exporter) | The answer key for one SVG. `edges[i]` describes the i-th `<path>`: its `type` (`line`, `circle`, `arc`, `ellipse`, `ellipse_arc`, `bspline`), its exact parameters, and its `kind` (`sharp` = a real edge, `outline` = a silhouette). `junctions` lists where edges meet (`corner` or `T`). `camera` records the view direction. See [pieces/drawing-exporter.md](pieces/drawing-exporter.md#the-labels). |
| `index_<shard>.csv` (exporter) | One row per part: status (`ok` or why it was skipped), geometry hash, edges per view, seconds taken |
| `parts.csv` (exporter `finalize`) | The kept parts and their train/val/test split |
| `index_<shard>.csv` (`make_rough.py`) | Maps each 7-digit training sample name back to its source SVG |
| `sample.csv`, `metrics_*.csv`, `gaps_*.csv` (catalogue) | The 84-sketch sample and per-sketch measurements of the vectorizer |

### 3D

| Extension | What's inside | In this project |
|---|---|---|
| `.step` / `.stp` | The ISO standard exchange format for exact solids (B-rep). Every CAD program reads it | ABC parts; DeepCAD parts after we convert them |
| `.json` (DeepCAD) | A construction sequence: `entities` holds every sketch (profiles of lines, arcs, circles) and every extrude (distance, direction, add/cut); `sequence` gives the order. Example: [`00717314.json`](../cad-trials/tests/data/deepcad_json/00717314.json) | `data/deepcad/cad_json/<4 digits>/<id>.json` |
| `.h5` (DeepCAD `cad_vec`) | The same sequences encoded as arrays of numbers for training a network | Not used |
| `.stl` | Triangle mesh. No colour, no units, no "this is a cylinder" | Archived 3D probe |
| `.obj` | Triangle mesh, can carry more attributes | ABC offers it; not used |
| `.ply` | Point cloud (or mesh) | Archived 3D probe |
| `.sldprt` | SolidWorks' native part file (proprietary; includes the feature history) | Archived reference part |
| CadQuery code (`.py`) | A 3D part written as Python code using the CadQuery library; running it builds the solid | Output of cadrille / CAD-Recode in the archived probe |

### Data, archives, models

| Extension | What's inside | In this project |
|---|---|---|
| `.csv` | A table as plain text, one row per line | Indexes, metrics |
| `.jsonl` | One JSON object per line, used as an append-only log | Run ledger of the archived harness |
| `.npz` | Several NumPy arrays saved in one file | The vectorizer's training targets (`gt/*.npz`: distance fields and contouring targets) |
| `.7z` | 7-Zip compressed archive | ABC chunks (the NYU download of chunk 0000 is a 7z file named `retrieve`) |
| `.tar.gz` | Compressed tar archive | DeepCAD's `cad_json.tar.gz` |
| `.zip` | Zip archive | CADSketchNet / SketchCleanNet downloads |
| `.pth`, `.ckpt`, `.safetensors` | Trained network weights | Vectorizer checkpoints (`udf_full`, `ndc_full`); never committed |
| `.t7` | Old Torch7 (Lua) weights | Why Sketch Simplification was a dead end (see vectorizer page) |

### Code, jobs, documents

| Extension | What's inside |
|---|---|
| `.py` | Python code |
| `.ipynb` | Jupyter notebook: code cells plus their outputs |
| `.sbatch` | A **Slurm** job script for the BGU cluster: the `#SBATCH` lines request resources (GPU, memory, time, array of shards), the rest is the shell commands to run. Submitted with `sbatch file.sbatch …` |
| `.md` | Markdown text, like these pages |
| `.tex` | LaTeX source of a document |
| `.bib` | LaTeX bibliography: one entry per paper |
| `.pdf` | The compiled document |
| `.aux`, `.bbl`, `.log`, `.toc`, … | LaTeX build by-products; ignored by git |
| `.html` | A web page (old reports and status pages) |
