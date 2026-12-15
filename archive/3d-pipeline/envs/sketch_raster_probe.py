#!/usr/bin/env python3
"""Quick-win probe: run an off-the-shelf pretrained raster encoder (OpenCLIP
ViT-B/32, LAION-2B weights) on a real freehand sketch and report what comes
out. This is the "Tier 0" sketch encoder candidate -- zero exotic deps, no
GPU required, nothing CAD-specific or sketch-specific about the weights.
Purpose: confirm the simplest possible encoder stage actually runs end to
end before investing in StrokeFusion / BrepGen setup.
"""
import sys
import time

import open_clip
import torch
from PIL import Image

IMG_PATH = sys.argv[1] if len(sys.argv) > 1 else "/private/tmp/sketch_test/mrcad_sketch.png"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {device}")

t0 = time.time()
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k"
)
model = model.to(device).eval()
print(f"model loaded in {time.time() - t0:.1f}s")

img = Image.open(IMG_PATH).convert("RGB")
print(f"input image: {IMG_PATH}  size={img.size}")

x = preprocess(img).unsqueeze(0).to(device)

t0 = time.time()
with torch.no_grad():
    feat = model.encode_image(x)
    feat = feat / feat.norm(dim=-1, keepdim=True)
print(f"encoded in {time.time() - t0:.2f}s")

print(f"output embedding shape: {tuple(feat.shape)}")
print(f"embedding dtype: {feat.dtype}")
print(f"embedding L2 norm (post-normalize, should be ~1): {feat.norm().item():.4f}")
print(f"first 8 dims: {feat[0, :8].tolist()}")

# sanity check: zero-shot classification against a handful of candidate
# labels, to see whether the raw pretrained (non-sketch-tuned) encoder
# already separates "a sketch of a 3D mechanical/geometric object" from
# unrelated classes -- a cheap signal of whether its embedding space is
# usable at all before we build anything on top of it.
tokenizer = open_clip.get_tokenizer("ViT-B-32")
labels = [
    "a hand-drawn sketch of a 3D mechanical object",
    "a photograph of a cat",
    "a photograph of a beach",
    "a technical line drawing of a geometric solid",
    "an abstract painting",
]
text = tokenizer(labels).to(device)
with torch.no_grad():
    text_feat = model.encode_text(text)
    text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
    sims = (feat @ text_feat.T).squeeze(0)

print("\nzero-shot label similarities (cosine, untuned CLIP space):")
for label, sim in sorted(zip(labels, sims.tolist()), key=lambda p: -p[1]):
    print(f"  {sim:+.4f}  {label}")
