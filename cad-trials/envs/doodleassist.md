# `doodleassist` environment (interactive line-art diffusion, for comparison)

DoodleAssist (Mo, Shen, Simo-Serra, Wang, IEEE TVCG 2025/26; <https://github.com/MarkMoHR/DoodleAssist>)
regenerates only the regions of a line drawing where strokes were added or changed, keeping the rest
of the previous result. It's the closest prior work to Andrei's interactive-diffusion draft; we run
it on engineering sketches to see what raster interactive generation does to their geometry
(encyclopedia/proposals/three-directions.md). Needs a GPU with ~13 GB (RTX 3090 / 4090).

Our runner: `cad-trials/experiments/doodleassist/run_doodleassist.py` (no UI; `oneshot` and `edit`
modes). Edit tests with exact geometry: `cad-trials/experiments/doodleassist/make_edit_pairs.py`.

## Setup (cluster, once)

```bash
conda create -y -n doodleassist python=3.10.15
conda activate doodleassist
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.45.2 accelerate==1.0.1 diffusers==0.30.3 pillow==10.4.0 \
    opencv-python-headless==4.10.0.84 safetensors gdown numpy
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

cd cad-trials/vendor            # git-ignored
git clone https://github.com/MarkMoHR/DoodleAssist.git
cd DoodleAssist

# ControlNeXt checkpoint (14 MB, Google Drive id from the repo README)
mkdir -p checkpoint
gdown 1auWNemiIeChDxkUfPoGLBqdiF9AZhFM- -O checkpoint/controlnext-48000.bin

# Base model: SD 1.5 fine-tuned on line art ("FoolKat GOD of MONOCHROME v3", Civitai model 123631,
# version 142306; 4.2 GB), converted to the diffusers folder layout the code expects
mkdir -p backbone
wget -O backbone/foolkatGODOF_v3.safetensors "https://civitai.com/api/download/models/142306"
python - <<'EOF'
from diffusers import StableDiffusionPipeline
p = StableDiffusionPipeline.from_single_file("backbone/foolkatGODOF_v3.safetensors")
p.save_pretrained("backbone/foolkatGODOF_v3")
EOF
```

The repo's README converts with diffusers' `convert_original_stable_diffusion_to_diffusers.py`;
`from_single_file` + `save_pretrained` produces the same folder layout without cloning diffusers.
If Civitai asks for a login, download the file in a browser and copy it to the cluster.

## Running

```bash
# 1. one-shot on the real CADSketchNet sample (the catalogue's images/ folder, 84 sketches)
sbatch cad-trials/slurm/doodleassist.sbatch oneshot <catalogue_sample>/images results/doodleassist/oneshot

# 2. edit sessions with exact ground truth, from exported drawings
PYTHONPATH=cad-trials python cad-trials/experiments/doodleassist/make_edit_pairs.py \
    data/drawings results/doodleassist/pairs --n 30
sbatch cad-trials/slurm/doodleassist.sbatch edit results/doodleassist/pairs results/doodleassist/edit
```

Defaults: prompt "mechanical part, technical drawing, lineart, monochrome, white background, simple
background" (the repo's defaults are anime words), negative prompt against people and color, 2 samples
per input, 20 steps, ControlNeXt scale 0.9 (repo default), seed 0, regenerated region = added strokes
dilated by 25 px. All recorded in `<out>/run.json`.

## First results (2026-12-23)

One-shot on the 84 CADSketchNet sketches, technical-drawing prompt, strokes as drawn: 320 s on one RTX
3090; ink recall 0.871, precision 0.156. It keeps the overall outline but invents machinery that was
never drawn (a plain plate becomes a fan panel), adds grey backgrounds and guide lines, and changes the
proportions of what was drawn. Fairness check queued: strokes redrawn solid black 3 px
(`--ink-width 3`, like DoodleAssist's editor) and its own style-only prompt with stronger control.

## What to look at

- One-shot: does it keep the drawn lines where they are (fidelity to the input ink, measured as in the
  vectorizer catalogue), straighten lines and close ellipses, or invent and drop details?
- Edit: is everything outside the regenerated region unchanged (pixel difference outside the mask),
  and does the new feature match the exact geometry in `<name>.json` (distance to the true edges)?
