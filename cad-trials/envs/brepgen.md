# `brepgen` environment (frozen CAD-diffusion backbone candidate)

Cluster setup for **BrepGen** (https://github.com/samxuxiang/BrepGen, SIGGRAPH
2024) — a diffusion model that denoises directly to a CAD B-rep (faces,
edges, vertices as a structured latent hierarchy), output as both STEP (true
CAD boundary representation) and STL (mesh preview). This is the frozen
backbone candidate for **The Frozen Backbone** (Idea 1 —
https://claude.ai/artifact/H5KGCiqyaPcn6TMunJj7GX): the whole idea is to
freeze this network's weights and train a small ControlNet-style adapter on
top, never touching BrepGen itself.

Verified by cloning the upstream repo directly
(`cad-trials/vendor/BrepGen`, 2026-10-31) — README, `requirements.txt` and
`LICENSE` read in full, not taken from search results.

**This machine has no CUDA GPU — build this on the cluster**, same as
`cadrecode` and `cadrille`.

## License — read before running anything

`LICENSE` (top level of the repo): *"The code, data and the model weights in
this repository are not allowed for commercial usage. For research purposes,
the terms follow the GPL v3."* **Non-commercial research use only** — same
posture as cad-recode's CC BY-NC, stricter than cadrille. Fine for thesis
work; flag before any commercial framing.

## Create the env

```bash
conda create --name brepgen_env python=3.9 -y
conda activate brepgen_env

cd cad-trials/vendor/BrepGen   # already cloned; pip install -r from here
pip install -r requirements.txt   # pulls torch/torchvision/torchaudio from the cu118 wheel index
pip install chamferdist
```

`requirements.txt` pins `diffusers[torch]==0.27` and uses
`--extra-index-url https://download.pytorch.org/whl/cu118` — **CUDA 11.8**,
not 12.x. Match the cluster's CUDA module to this before installing, or
`chamferdist`'s build will fail on a `CUDA_HOME` mismatch (its own
troubleshooting note).

### OCCWL / pythonOCC (the fiddly part)

```bash
conda install -c conda-forge pythonocc-core
pip install git+https://github.com/AutodeskAILab/occwl
```

If conda hangs on "Solving environment…", the repo's own README suggests
`mamba` instead, or installing `pythonocc-core` and `occwl` as two separate
steps (as above) rather than through occwl's own conda environment file.
Budget real time for this step — it's the one dependency with no pip wheel.

## Pretrained checkpoints (no training needed to see output)

Two independently trained pairs (VAE + latent diffusion), Google Drive:

| Source dataset | VAE | Latent diffusion |
|---|---|---|
| DeepCAD | [folder](https://drive.google.com/drive/folders/1UZYqJ2EmTjzeTcNr_NL3bPpU4WrufvQa) | [folder](https://drive.google.com/drive/folders/1jonuCzoTBFOKKlnaoGlbmhT6YlnH0lma) |
| ABC | [folder](https://drive.google.com/drive/folders/18Ib9L0kpFf4ylZIRTCYFhXZB_GVIUm53) | [folder](https://drive.google.com/drive/folders/1hv7ZUcU-L3J0LiONK60-TEh7sAN0zfve) |

ABC is the broader-coverage one (free-form/curved surfaces, not just
prismatic shapes — the reason BrepGen was picked over DeepCAD itself as the
backbone candidate). Start there. Update the paths in `eval_config.yaml`
after downloading — `sample.py` reads checkpoint locations from that file,
not from CLI flags.

## First run: unconditional sampling (no sketch involved yet)

```bash
conda activate brepgen_env
cd cad-trials/vendor/BrepGen
python sample.py --mode abc
```

Saves both `.step` and `.stl` files. This is pure `Gaussian noise →
denoise → B-rep`, the same process shown in the BrepGen teaser figure
embedded in The Frozen Backbone — nothing sketch-conditioned about it yet.
The point of running this first is just to confirm the env works and to see
real BrepGen output before building anything on top of it.

## First real run (2026-11-04, `ise-pheno-12`, RTX 3090)

Ran end to end. Three bugs hit along the way, none specific to this
machine — worth knowing about before repeating this setup:

1. **`requirements.txt`'s `--extra-index-url` let pip fall back to a stale
   cached `torch==1.13.1+cu116`** instead of a real `cu118` build, and
   `torch.cuda.is_available()` silently returned `False` as a result. Fixed
   by forcing the index explicitly:
   ```bash
   pip uninstall -y torch torchvision torchaudio
   pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
       --index-url https://download.pytorch.org/whl/cu118
   ```
2. **NumPy 2.x / torch's NumPy-1.x-ABI mismatch** (`_ARRAY_API not found`) —
   `pip install "numpy<2"`.
3. **`diffusers==0.27`'s import of `cached_download` from `huggingface_hub`
   fails** on any current `huggingface_hub` (the symbol was removed; nothing
   in `requirements.txt` pins `huggingface_hub`, so pip grabs latest).
   `cached_download` is only used by a Hub-dynamic-pipeline-loading code path
   BrepGen never calls, so the safe fix is dropping it from the one import
   line in the installed package rather than fighting a version pin against
   whatever `transformers` also resolved to:
   ```bash
   sed -i 's/from huggingface_hub import cached_download, hf_hub_download, model_info/from huggingface_hub import hf_hub_download, model_info/' \
     $(python -c "import diffusers, os; print(os.path.dirname(diffusers.__file__))")/utils/dynamic_modules_utils.py
   ```

Also note: `cuda.is_available()` only returns `True` from the **compute
node** (`ise-pheno-12`), not the login node — the login node has no GPU
attached, so re-check from there if this ever looks like it regressed.

`python sample.py --mode abc` (ABC checkpoint) then ran clean, unattended,
for about 1.5 hours, generating well past one `batch_size: 16` pass — it
keeps batching to build up a larger pool (`eval.sh`'s JSD/MMD/COV metrics
want "at least 3,000 samples"). Result: **142 valid, watertight STEP/STL
pairs**. Some fraction of candidates fail BrepGen's own face/edge/vertex
topology-stitching step and get silently dropped — expected, not a bug; the
paper's own "valid ratio" metric exists because of this.

Pulled one sample down and rendered it locally
(`cad_trials.common.render.four_diagonal_tile`, 1048 vertices, 2092 faces,
watertight, volume 2.9 units³):

![BrepGen sample](assets/brepgen_sample_render.png)

A simple disc/puck solid — not visually complex, but a genuinely valid,
closed B-rep produced by the frozen network from pure noise, no sketch
conditioning involved yet.

## Status vs. the other backbone candidates

RECAD (AAAI 2025) has no confirmed public code as of the last check — would
mean reimplementing it from the paper, which defeats the point of "frozen,
already-trained" for a first probe. DeepCAD has public pretrained weights
but is an autoencoder, not a diffusion model. BrepGen is the only one of the
three with both public code *and* a public checkpoint *and* a diffusion
architecture — see the backbone comparison table in The Frozen Backbone for
the full reasoning.
