# Literature

*Last updated: 2026-12-21*

Every paper the thesis builds on or positions against, explained plainly. Sources: the
"Literature Review: Sketch-to-CAD" doc (<https://claude.ai/artifact/LG284rkXMShVBMZ5oo2vGF>, 13 papers,
2026-12-07) and the proposal's related work ([`proposal/proposal.tex`](../proposal/proposal.tex),
bibliography [`proposal/references.bib`](../proposal/references.bib)). The bracketed key after each
title is its BibTeX key.

## Start here: what each paper is *for us*

| Role for us | Papers | In one line |
|---|---|---|
| **We use it** (stage 1) | [Deep Sketch Vectorization](#12-deep-sketch-vectorization-2024) | The vectorizer we run, measured and plan to fine-tune |
| **We use its data** | [DeepCAD](#1-deepcad-2021), [Drawing2CAD](#6-drawing2cad-2025) (CAD-VGDrawing), [CADSketchNet](#8-cadsketchnet-2021) | 3D parts and recipes; clean drawings; real test sketches |
| **Precedent we follow** | [SketchCleanNet](#9-sketchcleannet-2022), [SketchCleanGAN](#10-sketchcleangan-2024), [Lee et al. 2019](#19-lee-et-al-2019) | They had no real pairs either and trained on synthetic rough sketches; Lee et al.'s roughening is our style 08 |
| **Direct competitors for 2D cadification** (RQ2) | [Vitruvion](#15-vitruvion-2022), [PICASSO](#16-picasso-2025), [DAVINCI](#17-davinci-2024), [CAD as Language](#14-computer-aided-design-as-language-2021), [PpaCAD](#20-ppacad-parametric-primitive-analysis-with-vit-2024), [PPI-Net](#21-ppi-net-2023), [Sketch2CAD GAN](#22-sketch2cad-gan-2026) | Image → 2D CAD sketch, all on flat profiles without ellipses. Only Vitruvion has code: it and a DAVINCI reimplementation are the planned baselines. Deep dives: [Vitruvion](deep-dives/vitruvion.md), [DAVINCI & PICASSO](deep-dives/davinci-picasso.md), [newer methods](deep-dives/image-to-cad-2024-25.md) |
| **Interactive ancestors** (RQ3) | [Interactive beautification](#26-interactive-beautification-pegasus-1997), [ShipShape](#27-shipshape-2016), [Sketch2CAD (Li et al.)](#28-sketch2cad-li-et-al-2020) | Stroke-by-stroke cleanup with constraints; sketching CAD operations in context. [Deep dives](deep-dives/interactive-beautification.md) |
| **Raster interactive alternative** | [DoodleAssist](#23-doodleassist-2025), [SketchAssist](#24-sketchassist-2026), [CoProSketch](#25-coprosketch-2025) | Local, accumulative editing of line-art images; no geometry. Why we chose explicit primitives: [deep dive](deep-dives/interactive-diffusion.md) |
| **2D CAD data and generation** | [SketchGraphs](#13-sketchgraphs-2020), [SketchDNN](#4-sketchdnn-2025) | The big parametric-sketch dataset; a generator trained on it |
| **Idea we borrow** | [CLR-Wire](#3-clr-wire-2025) | Store a drawing as curves + "which curves meet", which handles the vectorizer's missing connectivity |
| **Drawing → 3D CAD** (context, possible 3D branch) | [Free2CAD](#5-free2cad-2022), [Drawing2CAD](#6-drawing2cad-2025), [Sketch2CAD](#7-sketch2cad-2023) | None takes a raster hand sketch of a mechanical part |
| **Contrast / background** | [BrepGen](#2-brepgen-2024), [OrthoCAD-322K](#11-orthocad-322k-2025), [SwiftSketch](#18-swiftsketch-2025) | Another 3D representation; retrieval instead of creation; artistic rather than technical sketches |

## The gap, in the proposal's words

Existing CAD-sketch methods are trained and tested on clean profiles or synthetic perturbations of
them, while real sketches of mechanical parts are drawn as views of 3D objects. Vectorization methods
produce clean curves but stop short of CAD primitives and constraints. Drawing-to-CAD methods assume
exact vector drawings or ordered pen strokes, and target 3D models. No work connects these and
evaluates the result on real hand-drawn mechanical sketches.

## Key terms

| Term | Meaning |
|---|---|
| CAD model | A precise, editable part made in engineering software such as SolidWorks or Onshape |
| Sketch → extrude | The usual CAD workflow: draw a 2D profile (lines, arcs, circles), then pull it into 3D |
| B-rep | The standard form of a finished CAD solid: faces, edges, corners, and how they connect |
| Primitive / constraint | An exact shape (line, arc, circle…) / a relation between shapes (parallel, tangent, coincident…) |
| Raster vs. vector | A grid of pixels vs. a list of exact shapes |
| Transformer | A neural network that reads and writes sequences, like text |
| Diffusion model | A network that starts from random noise and removes it step by step until a realistic sample appears |
| Flow matching | A cousin of diffusion that learns a smooth path from noise to data |
| VAE | A network that compresses data into a compact code and can rebuild the data from it |
| GAN | Two networks trained against each other: a generator, and a critic that tries to spot fakes |
| Contrastive learning | Training two encoders so that matching items (a drawing and its model) end up close together |
| Retrieval | Searching a library for the existing item that best matches a query |
| Unconditional generation | Generating samples from nothing (no input), just "make a plausible X" |

See also [file-types.md](file-types.md) for the 2D and 3D representations.

---

## A. Generating CAD from scratch

These teach a network to invent new CAD shapes, with no drawing as input (or with an optional hint).

### 1. DeepCAD (2021)
*Wu, Xiao, Zheng. "DeepCAD: A Deep Generative Network for Computer-Aided Design Models." ICCV 2021.* [`wu2021deepcad`]
- **Goal:** the first network that generates CAD models as construction steps ("draw this sketch,
  extrude it"), not as meshes or point clouds.
- **Method:** treats CAD commands like words in a sentence; a transformer learns to compress and
  rebuild command sequences.
- **Benchmark:** introduces the DeepCAD dataset, 178,238 Onshape models, reused by many later papers.
  Scored on command and parameter accuracy, and how realistic and varied new shapes are.
- **Results:** rebuilds shapes accurately and generates plausible new parts.
- **Limitations:** only lines, arcs, circles and extrude; no fillets. Some outputs are invalid solids,
  especially long sequences.
- **For us:** its dataset is the source of simple parts and of the only construction recipes we
  have. See [datasets](datasets.md#deepcad).

### 2. BrepGen (2024)
*Xu, Lambourne, Jayaraman, Wang, Willis, Furukawa. "BrepGen: A B-rep Generative Diffusion Model with Structured Latent Geometry." ACM TOG (SIGGRAPH) 2024.* [`xu2024brepgen`]
- **Goal:** generate the finished B-rep directly, not the construction steps.
- **Method:** stores a solid as a tree (solid → faces → edges → corners); a diffusion model fills it in
  level by level. Shared edges appear twice; merging duplicates recovers connectivity.
- **Benchmark:** DeepCAD, ABC, and a new furniture dataset.
- **Results:** beats earlier methods; first to generate free-form curved surfaces; supports
  "autocomplete" of partial designs.
- **Limitations:** one solid only; very close faces/edges get merged; output not always watertight;
  rule-based cleanup.
- **For us:** background on 3D representations. Was the backbone of an archived 3D plan (ran on the
  cluster: 142 valid solids from noise).

### 3. CLR-Wire (2025)
*Ma, Liu, Gao, Huang, Huang. "CLR-Wire: Towards Continuous Latent Representations for 3D Curve Wireframe Generation." SIGGRAPH 2025.* [`ma2025clrwire`]
- **Goal:** generate 3D wireframes, the "skeleton" curves of a CAD shape.
- **Method:** a VAE turns the curves and their connections (an adjacency list of shared endpoints)
  into one fixed-size code; flow matching turns noise into such codes. Unconditional, or from a point
  cloud or image.
- **Benchmark:** ~130,000 cleaned ABC shapes, against earlier wireframe methods.
- **Results:** more accurate, novel and diverse wireframes; smooth blending between wireframes even
  when connected differently.
- **Limitations:** ~18% of samples have connection errors (crossing, extra or misaligned curves).
  Curves only, no faces. Sketch input is reduced to one global image feature, which loses local detail,
  and those sketches are computer renders, not hand drawings.
- **For us:** its **curves + adjacency list** representation is the model for the learned cadification
  option, because it predicts geometry and connectivity together, and missing connectivity is the
  vectorizer's main failure. Its weak sketch conditioning supports working in 2D directly.

### 4. SketchDNN (2025)
*Chereddy, Femiani. "SketchDNN: Joint Continuous-Discrete Diffusion for CAD Sketch Generation." ICML 2025.* [`chereddy2025sketchdnn`]
- **Goal:** generate 2D CAD sketches of lines, arcs, circles and points.
- **Method:** a diffusion model that generates each primitive's type (a category) and its numbers
  (position, size) together, all at once, so primitive order doesn't matter.
- **Benchmark:** SketchGraphs.
- **Results:** new state of the art: FID 16.04 → 7.80, NLL 84.8 → 81.33 (lower is better).
- **Limitations:** 2D only; unconditional (no input); no constraints.
- **For us:** shows how to predict primitive type and parameters jointly; but it has no input sketch
  and no constraints, which are our two requirements.

## B. Drawings → 3D CAD

These take a drawing as input and produce a new, editable 3D CAD model.

### 5. Free2CAD (2022)
*Li, Pan, Bousseau, Mitra. "Free2CAD: Parsing Freehand Drawings into CAD Commands." ACM TOG (SIGGRAPH) 2022.* [`li2022free2cad`]
- **Goal:** let a beginner freehand-draw an object and get back the CAD commands that build it.
- **Method:** a transformer reads pen strokes in drawing order and groups them; each group becomes one
  CAD operation ("add cylinder", "cut box"). Geometric fitting corrects each group before the next.
- **Benchmark:** trained on ~123,000 synthetic drawings rendered from CAD sequences; tested on drawings
  of real CAD models and by real beginners.
- **Results:** groups strokes better than sketch-segmentation methods; works on real drawings.
- **Limitations:** assumes large-to-small drawing order; needs the stroke order and a known camera;
  small command set.
- **For us:** closest in spirit (freehand → CAD), but needs pen-stroke order and a known camera, which
  a raster sketch doesn't have, and outputs 3D.

### 6. Drawing2CAD (2025)
*Qin, Lu, Hou, Wang, Fang, Liu. "Drawing2CAD: Sequence-to-Sequence Learning for CAD Generation from Vector Drawings." ACM MM 2025.* [`qin2025drawing2cad`]
- **Goal:** turn 2D vector engineering drawings (SVG) into editable CAD models.
- **Method:** sequence to sequence: drawing commands in, CAD commands out. One decoder predicts the
  command type, another its parameters; the loss also rewards near-correct parameters.
- **Benchmark:** CAD-VGDrawing, 157,591 drawing–CAD pairs built from DeepCAD. Input: one view, three
  orthographic views, or all four.
- **Results:** beats baselines on command accuracy, parameter accuracy and share of valid models.
- **Limitations:** complex models filtered out; ≤ 100 commands; sketch-and-extrude only; exact
  projections as input, not sketches.
- **For us:** its dataset, CAD-VGDrawing, is our first clean-drawing source. As a method it was the
  backbone of an archived 3D plan.

### 7. Sketch2CAD (2023)
*Hong-Bin Yang. "Sketch2CAD: 3D CAD Model Reconstruction from 2D Sketch using Visual Transformer." 2023.* [`yang2023sketch2cad`]
- **Goal:** rebuild an editable 3D scene from a single wireframe image, for architecture.
- **Method:** a vision transformer predicts each object's type, position, rotation and size; Rhino
  (via Grasshopper scripting) builds the solid model.
- **Benchmark:** two synthetic datasets of its own, simple and complex.
- **Results:** accurate on simple scenes; much worse on complex ones and without axis hints.
- **Limitations:** simple shapes only; early-stage work.
- **Note:** not the well-known Sketch2CAD by Li et al. (2020), despite the name.

## C. Finding an existing CAD model from a drawing (retrieval)

These search a library for the existing part that best matches a drawing. They don't create anything.

### 8. CADSketchNet (2021)
*Manda et al. "CADSketchNet – An Annotated Sketch Dataset for 3D CAD Model Retrieval with Deep Neural Networks." Computers & Graphics 2021.* [`manda2021cadsketchnet`]
- **Goal:** a dataset and baseline for searching a CAD library with a sketch.
- **Method:** generates sketches from 3D parts with a tuned edge-detection pipeline, adds hand-drawn
  sketches, trains several deep search models.
- **Benchmark:** built on the MCB and ESB mechanical-part collections.
- **Results:** per-category precision around 0.98 on computer-generated sketches.
- **Limitations:** few hand-drawn sketches; generated sketches have artifacts; searches meshes only.
- **For us:** its 801 hand-drawn sketches are **our test set**. See [datasets](datasets.md#cadsketchnet).

### 9. SketchCleanNet (2022)
*Manda, Kendre, Dey, Muthuganapathy. "SketchCleanNet – A Deep Learning Approach to the Enhancement and Correction of Query Sketches for a 3D CAD Model Retrieval System." 2022.* [`manda2022sketchcleannet`]
- **Goal:** clean messy sketch queries (gaps, over-drawn lines) before searching, to improve results.
- **Method:** an hourglass encoder–decoder with skip connections, trained on (messy, clean) pairs.
- **Benchmark:** CADSketchNet sketches; image similarity (SSIM ≈ 0.92) and search improvement.
- **Results:** cleaned sketches give better search results.
- **Limitations:** engineering parts, one viewing angle, defect types not treated separately.
- **For us:** the precedent for synthetic training. Its messy training inputs are computer-generated;
  real hand-drawn sketches only appear in testing, and no hand-drawn ↔ clean mapping was released.

### 10. SketchCleanGAN (2024)
*Kosalaraman, Kendre, et al. "SketchCleanGAN: A Generative Network to Enhance and Correct Query Sketches for Improving 3D CAD Model Retrieval Systems." Computers & Graphics 2024.* [`kosalaraman2024sketchcleangan`]
- **Goal:** SketchCleanNet's job, done better.
- **Method:** a GAN whose generator splits the cleaning into three branches.
- **Benchmark:** 534 hand-traced sketches; compared with SketchCleanNet and CADSketchNet.
- **Results:** top-k retrieval accuracy 97.4% (vs. 96.4% SketchCleanNet, 94.2% raw). Releases ~58,000
  cleaned sketches.
- **Limitations:** very small training set (434 images).
- **For us:** same precedent as SketchCleanNet.

### 11. OrthoCAD-322K (2025)
*Mahajan, Krishna M., Muthuganapathy. "OrthoCAD-322K: A Cross-Modal Approach for Retrieving 3D CAD Models from Orthographic Views Using a Graph…" Computers & Graphics 2025.* [`mahajan2025orthocad`]
- **Goal:** find the 3D model matching a 2D engineering drawing (DXF).
- **Method:** contrastive learning; a graph transformer (Graphormer) reads the drawing, PointNet reads
  the model; a new spatial encoding records which drawn elements are near each other.
- **Benchmark:** OrthoCAD-322K, ~322,000 drawing–model pairs (~283,000 after filtering).
- **Results:** 94.5% top-1 with front, top and side views; robust to missing parts of the drawing.
- **Limitations:** weaker with a single view; retrieval only.
- **For us:** contrast. Its drawings are precise CAD exports, and it returns an existing model rather
  than an editable drawing of the input.

## D. Images → sketches or vector lines

### 12. Deep Sketch Vectorization (2024)
*Yan, Li, Aneja, Fisher, Simo-Serra, Gingold. "Deep Sketch Vectorization via Implicit Surface Extraction." ACM TOG (SIGGRAPH) 2024.* [`yan2024deepsketch`]
- **Goal:** convert a raster line drawing, including rough ones, into accurate vector lines.
- **Method:** one network predicts a "distance to the nearest line" map; a second traces lines with
  neural dual contouring; predicted keypoints and finer sampling fix junctions and corners.
- **Benchmark:** 369 professionally cleaned rough sketches, against earlier vectorization methods.
- **Results:** more accurate on complex drawings, and fast; an interactive tool for fixing connections.
- **Limitations:** very thick, noisy or ambiguous lines can become several parallel lines.
- **For us:** stage 1 of the pipeline. Full explanation and our results:
  [pieces/vectorizer.md](pieces/vectorizer.md).

### 18. SwiftSketch (2025)
*Arar, Frenkel, Cohen-Or, Shamir, et al. "SwiftSketch: A Diffusion Model for Image-to-Vector Sketch Generation." 2025.* [`arar2025swiftsketch`]
- **Goal:** turn a photo into an artist-quality vector sketch in under a second.
- **Method:** a diffusion model that denoises stroke points; trained on sketches from ControlSketch, a
  slower per-sketch optimization method.
- **Benchmark:** image–sketch pairs, seen and unseen categories; scored by CLIP recognition and visual
  similarity.
- **Results:** close to the slow method's quality in ~0.5 s instead of ~10 min.
- **Limitations:** worse on unseen categories; always exactly 32 strokes; artistic, not engineering.
- **For us:** contrast. It summarizes an image rather than tracing precise geometry.

### 19. Lee et al. (2019)
*Lee, Kim, Yoo, Han, Ha, Chang. "Unpaired Sketch-to-Line Translation via Synthesis of Sketches." SIGGRAPH Asia 2019 Technical Briefs.* [`lee2019sketchtoline`]
- **Goal:** clean up rough illustration sketches (anime, comics) into line drawings without any real
  (rough, clean) pairs.
- **Method:** two steps to *make* pairs. (1) Rule-based roughening of clean line drawings: vectorize
  into quadratic Béziers, add Gaussian noise of std α·log(length) to each curve's control points
  (α ∈ {30, 40, 50}), cut each curve into M_c pieces and draw it M_s times (both Poisson(3)), plus
  background/lighting changes and hatch-filled regions. (2) MUNIT (unpaired image translation),
  trained on 20,000 real sketches, gives the synthetic sketches real paper and pencil texture. Then a
  supervised model (modified SPADE) learns rough → clean on these pairs.
- **Benchmark:** 130 line images × 10 synthetic sketches; real Danbooru sketches for testing; FID and a
  20-person user study.
- **Results:** lowest FID among Mastering Sketching, Inker, CycleGAN and MUNIT. Unpaired models
  (CycleGAN, MUNIT) keep the noisy strokes because cycle consistency makes them reconstruct the noise.
- **Limitations:** illustration domain; no code released; the units of α·log(length) aren't given.
- **For us:** the precedent for training on synthetic pairs instead of unpaired translation, and the
  source of our roughening: style 08 implements their step 1 as described, style 07 is our milder
  version, their step 2 (MUNIT texture) is not used. See
  [the generator](pieces/vectorizer.md#fine-tuning-data-the-synthetic-rough-sketch-generator).

## E. Parametric 2D CAD sketches

*Not in the literature doc yet. Summaries below are from the proposal's related work; read the papers
before relying on details.*

### 13. SketchGraphs (2020)
*Seff, Ovadia, Zhou, Adams. "SketchGraphs: A Large-Scale Dataset for Modeling Relational Geometry in Computer-Aided Design." 2020.* [`seff2020sketchgraphs`]
- About 15 million parametric CAD sketches from Onshape, each stored as a **graph**: primitives are
  nodes, constraints are edges. The dataset behind most learned 2D CAD-sketch models.
- **For us:** the reference format for "2D CAD drawing" (primitives + constraints), and a possible
  training source for learned cadification. Its sketches are flat 2D profiles, not views of 3D parts.

### 14. Computer-Aided Design as Language (2021)
*Ganin, Bartunov, Li, Keller, Saliceti. "Computer-Aided Design as Language." NeurIPS 2021.* [`ganin2021cadlanguage`]
- Models CAD sketches as sequences (like sentences) and translates images into sketches.
- **For us:** an early image → 2D CAD sketch method.

### 15. Vitruvion (2022)
*Seff, Zhou, Richardson, Adams. "Vitruvion: A Generative Model of Parametric CAD Sketches." ICLR 2022.* [`seff2022vitruvion`]
- Generates primitives first, then constraints between them; can be conditioned on images of
  hand-drawn sketches.
- **For us:** the "learned constraint model" option in cadification approach 1 follows its style.
  Its hand-drawn inputs are mostly synthetic perturbations of CAD sketches.
- **Details (read 2026-12-20, arXiv HTML v2):** 4 primitive types (line, arc, circle, point; no
  ellipses), 13 constraint types, 6-bit quantization, at most 16 primitives, 1.7M filtered SketchGraphs
  sketches. Hand-drawn images are Gaussian-process (Matérn-3/2) perturbations plus affine augmentation;
  real tablet drawings are used for testing only (75.9% primitive token accuracy on them). The
  constraint model p(C|P) takes **primitives only**, trained with noised primitives (90.6% token
  accuracy on noisy input), so it can sit after our own fitting step if fed its format. Code and
  weights: <https://lips.cs.princeton.edu/vitruvion> (not checked).

### 16. PICASSO (2025)
*Karadeniz, Mallis, Mejri, Cherenkova, Kacem, Aouada. "PICASSO: A Feed-Forward Framework for Parametric Inference of CAD Sketches via Rendering Self-Supervision." WACV 2025.* [`karadeniz2025picasso`]
- Infers primitives from precise or hand-drawn sketch images, trained with a rendering-based
  self-supervised loss (render the prediction, compare with the image).
- **For us:** a planned **image-based baseline** for RQ2: run it on the raster sketch directly,
  skipping vectorization, to test whether vectorization helps.
- **Details (read 2026-12-20, arXiv 2407.13394v2):** DETR-style feed-forward network (SPN) plus a
  learned differentiable renderer (SRN) that lets it train from images without parameter labels
  (zero-shot) or with few labels (16k-shot). **No constraints**; paired with Vitruvion's constraint
  model it reaches 0.62 next-token constraint accuracy on hand-drawn input. Same 4 primitives, 128×128,
  at most 16 primitives. Hand-drawn inputs are Vitruvion's synthetic ones; no real sketches evaluated.
  About 10× faster than Vitruvion. No code link found.

### 17. DAVINCI (2024)
*Karadeniz, Mallis, Mejri, Cherenkova, Kacem, Aouada. "DAVINCI: A Single-Stage Architecture for Constrained CAD Sketch Inference." BMVC 2024.* [`karadeniz2024davinci`]
- Predicts primitives **and** constraints jointly from a sketch image, in one stage.
- **For us:** the other planned image-based baseline, and the closest existing method to our 2D
  output (primitives + constraints).
- **Details (read 2026-12-20, arXiv 2410.22857):** U-Net/ResNet34 + DETR transformer; constraints are
  classified per pair of primitive sub-references (start/end/mid/whole) from per-node embeddings
  (Relationformer idea). Same 4 primitives and 13 constraints as Vitruvion. Constraint F1 0.63 vs 0.19
  (precise) and 0.63 vs 0.24 (synthetic hand-drawn) for Vitruvion; most of the gain comes from joint
  prediction. **Constraint-Preserving Transformations**: FreeCAD moves points and re-solves, giving new
  sketches with the same constraints (CPTSketchGraphs, 80M sketches,
  <https://github.com/cvi2snt/CPTSketchGraphs>). No real hand drawings; no model code link found.

### 20. PpaCAD: Parametric Primitive Analysis with ViT (2024)
*Xiaogang Wang, Liang Wang, Hongyu Wu, Guoqiang Xiao, Kai Xu. "Parametric Primitive Analysis of CAD Sketches with Vision Transformer." IEEE Trans. Industrial Informatics 2024.* (arXiv 2407.00410; PICASSO calls it PpaCAD.) Read 2026-12-20.
- Two separate set-prediction networks: a ViT + DETR primitive network, and a constraint network
  whose **only input is a set of primitives** (pointer module picks the referenced primitives).
- Reported constraint accuracy about 96% on noisy primitives vs about 58% for Vitruvion; applying the
  predicted constraints improves primitive accuracy (87.3% → 89.3%).
- Same 4 primitives, 6-bit quantization; dataset sizes and how its "hand-drawn" images are made are
  not stated; no real hand drawings; no code.
- **For us:** structurally the closest to our fitting option (primitives first, then a constraint
  network on primitives alone), but not released.

### 21. PPI-Net (2023)
*Liang Wang, Xiaogang Wang. "PPI-Net: End-to-End Parametric Primitive Inference." arXiv 2308.01521, 2023.* Read 2026-12-20.
- DETR-style primitive detector with DN-DETR denoising queries; continuous parameters with L1 +
  Chamfer losses. **No constraints**: in its demo the user adds them by hand in Onshape.
- Tested on real tablet drawings (Vitruvion's protocol): 93.2% type accuracy vs 91.0% Vitruvion,
  about 2.5× fewer FLOPs. No venue, no code.
- **For us:** a primitive-only reference point; same group as PpaCAD.

### 22. Sketch2CAD (GAN, 2026)
*Xiaogang Wang, Yuncong Liu, Yu Zhang. "Sketch2CAD: Generative Adversarial Network for Automated Conversion of Hand-Drawn Sketches to Parametric CAD Models." ICRA 2026* (from the Papers with Code listing; not confirmed in the ICRA programme). Abstract only, 2026-12-20.
- GAN cleans the freehand sketch → semantic segmentation into lines, circles, arcs, points →
  post-processing extracts primitives and infers constraints. Claims 94.56% primitive accuracy.
- Networks, data, whether constraints are rule-based, and code are all unknown. Not the same as
  Li et al. 2020 or [Yang 2023](#7-sketch2cad-2023).
- **For us:** the closest published version of "clean up, then fit" (our fitting option), working on
  a raster image rather than vector strokes.

## F. Interactive sketch-guided generation (for Andrei's draft, 2026-12-21)

Andrei's draft proposal (interactive, accumulative diffusion for engineering illustrations) is compared
with ours in [proposals/three-directions.md](proposals/three-directions.md). Its closest prior work:

### 23. DoodleAssist (2025)
*Mo, Shen, Simo-Serra, Wang. "DoodleAssist: Progressive Interactive Line Art Generation with Latent Distribution Alignment." IEEE TVCG 2025.* [Project](https://markmohr.github.io/DoodleAssist), [code](https://github.com/MarkMoHR/DoodleAssist)
- **Goal:** interactive, progressive line-art generation from sketches and text prompts.
- **Method:** the user draws, edits or deletes strokes in an SVG editor over many rounds; a mask is
  computed from the changed strokes; only that region is regenerated (Stable Diffusion 1.5 for line art,
  plus ControlNeXt), and the rest is copied from the previous result's latent. "Latent distribution
  alignment" smooths the seam between the two.
- **Domain:** anime, characters, animals, objects, scenes; no technical drawings.
- **Evaluation:** comparisons with iterative sketch-to-image methods and a user study (details not read).
- **For us:** the direct competitor to Andrei's draft, with public code; a ready baseline.

### 24. SketchAssist (2026)
*Zou et al. (Baidu). "SketchAssist: A Practical Assistant for Semantic Edits and Precise Local Redrawing." CVPR 2026.* [arXiv 2512.14140](https://arxiv.org/abs/2512.14140)
- **Goal:** edit line-art sketches by text instruction (add / remove / replace attributes) or by
  redrawing a masked region along user guidance lines, keeping the rest intact.
- **Method:** FLUX.1-Kontext fine-tuned with LoRA; sketch, mask and guidance lines packed into the RGB
  channels; a task-guided mixture of LoRA experts; training data from synthetic multi-step edit chains.
- **Evaluation:** 200-sketch test sets per task; CLIP/DINO, VIEScore, LPIPS, PSNR/SSIM; user study.
  Beats ICEdit, FLUX.1 Kontext, Step1X-Edit, Qwen-Image-Edit, SketchEdit, BrushNet, MagicQuill.
- **Limitations:** stateless per call (no memory of user vs. generated content); character line art
  only; no code found.
- **For us:** shows local sketch editing with diffusion is well covered for illustration.

### 25. CoProSketch (2025)
*Zhan, Li, et al. (Zhejiang University, Alibaba). "CoProSketch: Controllable and Progressive Sketch Generation with Diffusion Model." arXiv 2504.08259.*
- **Goal:** text + bounding box → rough sketch → (optional manual edit) → detailed sketch.
- **Method:** fine-tuned SDXL that generates sketches as unsigned distance fields (raw binary sketches
  trained badly), then decodes them to line images.
- **Evaluation:** aesthetic and CLIP scores on ~100 prompts; user study with 33 people.
- **For us:** another raster, general-domain sketch generator; its distance-field representation echoes
  Deep Sketch Vectorization.

Also cited in Andrei's draft and not yet read: ControlNet (Zhang et al., ICCV 2023), SketchRefiner
(TVCG 2025), SketchEvo (ICLR 2026), Smart Inker (Simo-Serra et al., SIGGRAPH 2018), layer-wise memory
editing (Kim et al., CVPR 2025), multi-turn consistent editing (Zhou et al., ICCV 2025).

## G. Interactive beautification and sketch-based CAD (direction C, 2026-12-21)

The interactive ancestors of interactive cadification. Detailed notes:
[deep-dives/interactive-beautification.md](deep-dives/interactive-beautification.md),
[deep-dives/sketch2cad-free2cad.md](deep-dives/sketch2cad-free2cad.md).

### 26. Interactive beautification: Pegasus (1997)
*Igarashi, Matsuoka, Kawachiya, Tanaka. "Interactive Beautification: A Technique for Rapid Geometric Design." UIST 1997.* [`igarashi1997beautification`]
- Each freehand stroke becomes a line segment as it is drawn, satisfying relations with existing
  segments: connection, parallel, perpendicular, alignment, congruence, symmetry, equal spacing.
- Ambiguity → several candidates; earlier segments never change; scribble to erase.
- 18-person study: all tasks finished, ≥ 48% faster than a drawing program and CAD, more precise.
- **For us:** the interaction model and a rule catalogue for the fitting baseline. Lines only.

### 27. ShipShape (2016)
*Fišer, Asente, Schiller, Sýkora. "Advanced Drawing Beautification with ShipShape." Computers & Graphics 2016 (SBIM 2015).* [`fiser2016shipshape`]
- Extends beautification to arcs, circles and Bézier paths with independent rules (snapping,
  tangents, parallel, equal length, centre snapping, path identity, symmetry, offsets) scored by
  likelihood and combined by best-first search; ≤ 10 suggestions; Adobe Illustrator plugin.
- Stated limitation: editing a resolved path does not update the paths related to it.
- **For us:** rules and tolerances for fitting; its limitation is our RQ3.

### 28. Sketch2CAD, Li et al. (2020)
*Li, Pan, Bousseau, Mitra. "Sketch2CAD: Sequential CAD Modeling by Sketching in Context." ACM TOG 2020.* [`li2020sketch2cad`]
- The user sketches one operation at a time on the current 3D model; the model's depth and normal
  maps are given to the network as context (without it, face finding collapses: 92% → 3% IoU).
- Network classifies and segments; geometric fitting gives exact parameters. 6-user study.
- **For us:** context-conditioned incremental interpretation, and network + fitting. Outputs 3D.
  Not the same as [Yang 2023](#7-sketch2cad-2023) or the 2026 GAN paper.

### 29. PHT-CAD (2025)
*Niu, Chen, Yu, Chen, Que, Li, Xue. "PHT-CAD: Efficient CAD Parametric Primitive Analysis with Progressive Hierarchical Tuning." arXiv 2503.18147.* [`niu2025phtcad`]
- A vision-language model (from the 0.5B OCR model GOT) fine-tuned in three stages to read 2D
  engineering drawings into primitives, constraints and dimensions; ParaCAD dataset (10M synthetic,
  3,000 real industrial drawings).
- Beats PICASSO and Vitruvion on SketchGraphs images; no code or weights released.
- **For us:** curriculum training; flat profiles only. [Deep dive](deep-dives/image-to-cad-2024-25.md).

## Considered earlier (archived 3D plans)

Kept for context; details in [`archive/3d-pipeline/`](../archive/3d-pipeline/README.md).

- **GIFT** (Giannone et al., ICML 2026): bootstrapping image-to-CAD program synthesis with geometric
  feedback. Planned as a Drawing2CAD training fix; **not part of the current plan**.
- **StrokeFusion** (Zhou et al., AAAI 2026): vector sketch encoder; ran on 16 TU-Berlin sketches.
- **OpenSketch** (Gryaditskaya et al., SIGGRAPH Asia 2019): real product-design sketches with 3D
  models; was the planned 3D benchmark.
- **Liao et al.** (ACM MM 2024): freehand sketch generation from mechanical components; code only.
- **cadrille**, **CAD-Recode**: image/point cloud → CadQuery code; run in the first 3D probe.

## Recurring themes

- **Common goal:** turning human drawings into precise, editable CAD.
- **Recurring problem:** very little real paired data, so most papers build synthetic datasets. We do
  too.
- **Recurring weaknesses:** invalid or non-watertight outputs; only simple operations
  (sketch-and-extrude); poor results on messy real sketches; evaluation mostly on synthetic data.
