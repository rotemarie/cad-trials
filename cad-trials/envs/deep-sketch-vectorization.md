# `deepsketch` environment (sketch front-end — CHOSEN)

Cluster setup for **Deep Sketch Vectorization** (`Nauhcnay/Deep-Sketch-Vectorization`,
SIGGRAPH 2024, Chuan Yan, Yong Li, Deepali Aneja, Matthew Fisher, Edgar Simo-Serra,
Yotam Gingold — https://cragl.cs.gmu.edu/sketchvector/). This is the front-end of
the thesis pipeline: rough/freehand geometric sketch → clean precise vector line
drawing, feeding into cadification. **This is the version that actually works** —
see `virtual_sketching.md`-equivalent notes below for the two earlier candidates
that didn't (kept for the record, not for reuse).

MIT licensed. Modern stack (PyTorch, CUDA 12.4) — dramatically less friction than
the two older candidates tried first.

## Why this one, not the other two tried first

1. **Sketch Simplification** (Simo-Serra, 2016/2018) — dead end. Uses
   `torch.utils.serialization.load_lua`, an API removed from PyTorch years ago;
   needs PyTorch 0.4.1 specifically to load its `.t7` Torch7-format models.
2. **Deep Vectorization of Technical Drawings** (Egiazarian et al., ECCV 2020) —
   archived/unmaintained, and its own README admits the cleaning-stage model
   ("rough sketch → clean lines") isn't included in the release, only
   vectorization of already-clean input. Doesn't solve our actual problem.
3. **General Virtual Sketching Framework** (Mo et al., SIGGRAPH 2021,
   `virtual_sketching`) — got a full TF1.15/CUDA10/cuDNN7 environment working
   (real effort: protobuf, numpy, and cuDNN version fights, all solved), and it
   *ran* without crashing, but produced consistently blank/degenerate output on
   every test — same failure on GPU and on confirmed CPU-only execution, ruling
   out a GPU-architecture mismatch and pointing to a real numerical bug (a NaN
   warming up on `stroke_acc = intersection_sum / gt_sum`) somewhere in six
   bodies of a six-year-old recurrent TF1 model. Abandoned rather than debugged
   further — not worth the time against a 2024 alternative that just works.

Deep Sketch Vectorization (2024) uses a completely different, non-recurrent
architecture (distance-field prediction + dual contouring, not an RNN drawing
policy), which sidesteps whatever class of bug `virtual_sketching` hit.

## Create the env

```bash
conda create -n deepsketch python=3.10 -y
conda activate deepsketch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# -> 2.6.0+cu124 True
```

```bash
git clone https://github.com/Nauhcnay/Deep-Sketch-Vectorization ~/Deep-Sketch-Vectorization
cd ~/Deep-Sketch-Vectorization
pip install opencv-python svgpathtools tqdm scikit-learn rdp scikit-image matplotlib \
            aabbtree edge_distance_aabb ndjson eel
pip install colorama   # imported by utils/ndc_tools.py, missing from the README's list
```

### The one system dependency not in the README

`dataset/preprocess.py`'s SVG→PNG rasterization step needs **either** `inkscape`
**or** ImageMagick's `magick` CLI on `PATH`. Neither is on the cluster by
default and we have no root — install via conda instead of fighting for a
system package:

```bash
conda install -c conda-forge imagemagick -y
which magick   # confirm it resolved inside the env
```

## Pretrained checkpoints (Hugging Face — reliable, unlike the other two repos' Drive/Yandex links)

```bash
cd ~/Deep-Sketch-Vectorization
git clone https://huggingface.co/waterheater/deepsketch pretrained
```

**Important:** this clone alone only gets tiny Git-LFS *pointer* files (~130
bytes each) if `git-lfs` isn't installed — exactly what happened on the first
attempt. Fix:

```bash
conda install -c conda-forge git-lfs -y
git lfs install
cd pretrained && git lfs pull
```

Real file sizes after `git lfs pull`: `udf_full.pth` 177MB, `netG.pth` (Anime2Sketch,
bundled) 217MB, `udf_light.pth` 28.8MB, `ndc_full.pth`/`ndc_light.pth` 13.8MB each,
`line_thin.pth.tar` 1MB.

- `ndc_full.pth` + `udf_full.pth`: full-size model, 8GB+ VRAM, best quality.
- `ndc_light.pth` + `udf_light.pth`: light model, <4GB VRAM.

## First real run (2026-11-18, confirmed working)

```bash
cd ~/Deep-Sketch-Vectorization
mkdir -p test_input test_output
cp ~/virtual_sketching/sample_inputs/rough_sketches/rocket.png test_input/
python predict_s1.py --input test_input --output test_output --refine --rdp
```

Output lands in `test_output/svg_full/`: `rocket_raw.svg` (785KB, unrefined),
`rocket_refine.svg` (506KB), `rocket_final.svg` (102KB, the one to use),
`rocket_vis.svg` (debug visualization), plus the resized input PNG.

**Result: a clean, accurate vector line drawing of the same rough pencil rocket
sketch — nose cone, circular window, body panel lines, fin, and the jagged
flame trail all faithfully preserved.**

| Input (rough pencil sketch) | Output (`rocket_final.svg`, rasterized) |
|---|---|
| ![input](assets/deepsketch_rocket_input.png) | ![output](assets/deepsketch_rocket_final.png) |

Full write-up: `../../encyclopedia/pieces/vectorizer.md`.

Ran in CPU mode (`log: work mode is set to cpu` — the script's default unless a
GPU flag is passed explicitly; didn't block a successful real-size run for one
image, worth revisiting `--help` for a GPU flag once batch-processing many
images for real).

## Batch usage (for generating many front-end outputs later)

```bash
python predict_s1.py --input path_to_input_folder --output path_to_output_folder --refine --rdp
python predict_s1.py --help   # full option list
```

There's also an interactive web UI (`python server.py`, then
`http://localhost:8888/main.html`) with refinement support — useful for
spot-checking individual results, not for batch generation.

## Where this fits

This is the first stage of the pipeline: **freehand sketch → (this tool) → clean
vector strokes → cadification (2D CAD)**. See `../../encyclopedia/README.md` for the
current plan. (The earlier Drawing2CAD + GIFT plan is archived in
`../../archive/3d-pipeline/`.)
