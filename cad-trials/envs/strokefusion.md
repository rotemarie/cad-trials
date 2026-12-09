# `strokefusion` environment (vector sketch encoder candidate)

Cluster setup for **StrokeFusion** (https://github.com/doudin404/StrokeFusion,
AAAI 2026, arXiv 2503.23752) — the one sketch-synthesis paper of the three
candidates that actually contains a genuine sketch **encoder**, not just a
generator. Its "Dual-Modal Stroke Encoding" network (`DualModalModel`) maps a
vector stroke sequence into a joint latent via a transformer over stroke
coordinates fused with a CNN over the stroke's distance field — exactly the
kind of fixed-size conditioning feature a ControlNet-style adapter would
need. The diffusion half of the repo (sketch *generation*) is not what we
want; the trained `DualModalModel` encoder is.

Verified by cloning the upstream repo directly
(`cad-trials/vendor/StrokeFusion`, 2026-10-31). **This machine has no CUDA
GPU — build this on the cluster**, same as `brepgen`.

## License — unresolved, flag before any real use

No `LICENSE` file in the repo as of this clone. That means **all rights
reserved by default** — more restrictive than BrepGen's explicit GPL/NC
terms or cad-recode's CC BY-NC. Fine to clone and inspect for research
understanding; contact the authors (Zhou, Zhou, Yang, Xu, Huang — AAAI 2026)
before relying on the checkpoints for anything beyond that, and definitely
before any thesis deliverable that redistributes derived weights.

## Repo state — a research codebase, not a packaged tool

Worth knowing going in: the repo has several near-duplicate training scripts
(`train copy.py`, `train copy 2.py`, `train_diff copy.py` through `copy 6.py`
alongside `train.py`/`train_diff.py`) and config is edited directly inside
the `.py` files (a `sample_configs` dict in `sample.py`), not passed via CLI
flags or a YAML like BrepGen's `eval_config.yaml`. Expect to read the script
before running it, not just call it.

## Create the env

The repo ships a full `environment.yml` (Linux, Python 3.11.13, CUDA 12.8
wheels — `torch==2.7.1+cu128`). This is a *training* environment export, not
a minimal inference one, but there's no slimmer version published:

```bash
conda env create -f cad-trials/vendor/StrokeFusion/environment.yml
conda activate stroke_fusion
```

If the cluster's CUDA module is older than 12.8, pin a compatible torch
build manually instead of using the pinned `+cu128` wheels verbatim — check
against whatever `brepgen_env`'s CUDA 11.8 constraint implies for running
both on the same node.

## Pretrained checkpoints

Hugging Face: **[doudin404/stroke_fusion](https://huggingface.co/doudin404/stroke_fusion)**
— includes checkpoints for both the reconstruction encoder (`DualModalModel`)
and the diffusion model, across several datasets (`tu_berlin`, `facex`,
`creative_birds`/`creative_creatures`, …). The README's own example path:
`checkpoints/ready/best_tu_berlin.ckpt`.

**Domain mismatch to flag honestly:** these datasets are TU-Berlin and
QuickDraw-style *consumer object* sketches (animals, everyday objects), not
mechanical/CAD sketches. There is no StrokeFusion checkpoint trained on
anything like OpenSketch or Liao et al.'s mechanical-component sketches. Any
first run is testing the encoder *architecture* on an off-domain checkpoint,
not validating it for this project's actual input distribution — same
caveat that applies to the raw CLIP probe in `sketch-raster.md`, for the
same underlying reason (no mechanical-sketch-specific pretrained encoder
exists yet, full stop).

## First run: load the encoder and reconstruct a sketch (not generation)

`sample.py`'s `mode: "recon"` is the relevant one — it runs a sketch through
the trained `DualModalModel` encoder and back out, which is the closest
thing to "see what the encoder actually produces" without training anything
new:

```python
# edit sample_configs in sample.py:
sample_configs = {
    "data_name": "tu_berlin",
    "mode": "recon",          # encode + decode an existing sketch, not random generation
    "device": "cuda:0",
    "num_samples": 8,
    ...
}
```

```bash
conda activate stroke_fusion
cd cad-trials/vendor/StrokeFusion
python sample.py
```

Outputs land in `sample/`. For a first real probe of the *encoder* alone
(rather than the full repo's sampling path), the more useful move is a small
standalone script that loads `DualModalModel.load_from_checkpoint(...)`,
feeds it one stroke sequence, and inspects the returned latent — closer to
what `cad_trials/envs/sketch_raster_probe.py` does for the CLIP tier. Not
written yet; worth building once this env exists on the cluster.

## First real run (2026-11-09, `ise-3090-04`, RTX 3090)

Ran end to end. `conda env create -f environment.yml` was skipped entirely —
its pinned `torch==2.7.1+cu128` has no `--index-url` pointing at PyTorch's
own wheel index, so plain pip/conda can't resolve that build tag from PyPI.
Installed the stack by hand instead:

```bash
conda create -n stroke_fusion python=3.11 -y
conda activate stroke_fusion
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu128
pip install diffusers==0.34.0 einops==0.8.1 huggingface-hub==0.33.2 \
    matplotlib==3.10.3 pytorch-lightning==2.5.2 pyyaml==6.0.2 \
    scikit-learn==1.7.1 scipy==1.16.0 svgpathtools==1.7.1 \
    svgwrite==1.4.3 tensorboard==2.19.0 tqdm==4.67.1
```

(Versions above are copied from `environment.yml`'s own pip section, minus
the torch/nvidia-cu12-*/triton lines that come bundled with the pip torch
wheel automatically.)

Three more things that didn't match the README exactly:

1. **The HF repo's actual checkpoint folder is `ready ckpt/` (with a
   space)**, not `checkpoints/ready/` as `sample.py` hardcodes. Downloaded
   via `hf_hub_download(repo_id='doudin404/stroke_fusion', filename='ready ckpt/best_tu_berlin.ckpt', ...)`,
   then `mv "checkpoints/ready ckpt" checkpoints/ready` to match what the
   script expects.
2. **`sample.py` unconditionally loads *both* the encoder checkpoint and a
   diffusion checkpoint at startup**, even in `recon` mode where the
   diffusion model isn't really exercised — so `ready ckpt/last_tu_berlin_diff_0.ckpt`
   (636MB) has to be downloaded too or the script crashes on the second
   `load_from_checkpoint` call.
3. **Both checkpoints were saved with `cuda:2` baked into their tensors**
   (the authors trained on a multi-GPU box) — loading on a single-GPU node
   fails with `Attempting to deserialize object on CUDA device 2 but
   torch.cuda.device_count() is 1` unless `map_location='cuda:0'` is passed
   explicitly to both `load_from_checkpoint` calls:
   ```bash
   sed -i "s/DualModalModel.load_from_checkpoint(encoder_ckpt)/DualModalModel.load_from_checkpoint(encoder_ckpt, map_location='cuda:0')/" sample.py
   sed -i "s/diff_ckpt,/diff_ckpt, map_location='cuda:0',/" sample.py
   ```

Also: the Slurm allocation the first attempt ran on ended mid-run and killed
the `nohup`'d process — `nohup` only survives a dropped *SSH connection*, not
the job's own cgroup being torn down when the allocation expires. Second
attempt, on a fresh allocation, completed in ~1 minute.

With `sample_configs["data_name"]="tu_berlin"`, `"mode"="recon"`,
`"num_samples"=16`: **16/16 real TU-Berlin sketches round-tripped through
`encode()` → latent → `decode()` cleanly**, each saved as both PNG and SVG,
plus one `encoding.npz` per batch holding the actual latents:

![16 reconstructed sketches](assets/strokefusion_recon_grid.png)

**The latent shape is richer than the architecture summary above implies.**
`encoding.npz`'s array is `(16, 32, 69)` — not one 64-dim vector per sketch,
but a *sequence of up to 32 per-stroke tokens*, each 69 numbers: 1 presence
flag (`1.0` real stroke / `-1.0` padding — visible directly in the array,
e.g. sketch 0 switches to all-`-1`/zero rows partway through, meaning it used
fewer than 32 strokes), 4 bounding-box params `[x, y, w, h]`, and the 64-dim
`DualModalModel.encode()` output itself. This matches the paper's own
`z_i` + `b^i` + `v^i` description exactly, and matters for the adapter
design: a per-stroke token sequence is a better match for a diffusion
backbone's own per-face/per-edge token structure than a single pooled vector
would be.

Domain-mismatch caveat from above holds as expected: these are consumer
sketches (TV, pumpkin, rabbit, bear, truck, grapes, tent, …), not mechanical
ones. The reconstructions are recognizable, confirming the *architecture*
works — not that this checkpoint is usable as-is for the real project domain.

## Where this fits

This is the "Vector (stroke transformer)" row in the encoder-options table
in [The Frozen Backbone](https://claude.ai/artifact/H5KGCiqyaPcn6TMunJj7GX) —
closer to how a sketch is actually drawn (preserves stroke identity and
order) than the raster tier, at the cost of needing vector stroke input
rather than a scanned raster image, and an off-domain checkpoint until/unless
it gets fine-tuned on mechanical sketches.
