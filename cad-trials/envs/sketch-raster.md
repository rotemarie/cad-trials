# `sketch-raster` environment (Tier 0 sketch encoder)

Local, CPU/MPS-only environment for the **simplest possible** sketch-encoder
candidate: an off-the-shelf pretrained OpenCLIP ViT-B/32 image encoder
(LAION-2B weights, `laion2b_s34b_b79k`), applied directly to a sketch image.
Nothing here is sketch-specific or CAD-specific — the point is to confirm the
cheapest tier of the encoder table actually runs end to end, on this machine,
with zero exotic dependencies, before investing in StrokeFusion or BrepGen.

This is **not** a vendored upstream repo — `open_clip_torch` is an installable
package, pretrained via `open_clip.create_model_and_transforms(...,
pretrained=...)`, which downloads weights from the HF Hub on first run.

## Create the env (local Mac, arm64, no CUDA)

```bash
cd /path/to/CAD
python3.12 -m venv .venv-sketch-raster
source .venv-sketch-raster/bin/activate
pip install torch torchvision open_clip_torch pillow
```

Runs on `mps` (Apple Silicon) if available, else falls back to `cpu` — see
`device = "mps" if torch.backends.mps.is_available() else "cpu"` in the probe
script. No CUDA, no conda, no cluster needed for this tier.

## Probe script

`cad-trials/envs/sketch_raster_probe.py` — loads the model, encodes one
sketch image, prints the embedding shape/norm, and runs a cheap zero-shot
sanity check against a handful of candidate labels (to see whether the raw,
untuned embedding space already separates "sketch of a mechanical/geometric
object" from unrelated classes).

```bash
source .venv-sketch-raster/bin/activate
python cad-trials/envs/sketch_raster_probe.py /path/to/a/sketch.png
```

## First real run (2026-10-31)

Input: a real freehand sketch from the mrCAD dataset
(`AutodeskAILab/mrCAD`, `img/task.png`).

```
device: mps
output embedding shape: (1, 512)
embedding L2 norm (post-normalize): 1.0000

zero-shot label similarities (cosine, untuned CLIP space):
  +0.2275  a hand-drawn sketch of a 3D mechanical object
  +0.2061  a technical line drawing of a geometric solid
  +0.1359  a photograph of a cat
  +0.1324  an abstract painting
  +0.0715  a photograph of a beach
```

Takeaway: even fully untuned, general-purpose CLIP space already ranks the
two sketch/technical-drawing labels above the unrelated ones for a real
freehand sketch. That's a weak but real signal that a raster encoder is a
viable *starting point* for the adapter's conditioning features — not proof
of anything beyond "the embedding space isn't nonsense for this input."

## Where this fits in the encoder comparison

This is the "Raster (CNN/ViT)" row from the encoder-options table in
[The Frozen Backbone](https://claude.ai/artifact/H5KGCiqyaPcn6TMunJj7GX):
simplest to implement, handles messy real strokes naturally, but has no
explicit stroke/stroke-order structure. It is the fallback/baseline encoder,
not the final choice — see `strokefusion.md` for the vector-encoder
candidate that actually learns from stroke sequences.
