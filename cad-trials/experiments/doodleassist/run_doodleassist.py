"""Run DoodleAssist (Mo et al., TVCG 2025) on our sketches, without its UI.

    python cad-trials/experiments/doodleassist/run_doodleassist.py oneshot <images_dir> <out_dir>
    python cad-trials/experiments/doodleassist/run_doodleassist.py edit <pairs_dir> <out_dir>

Run from anywhere; expects the DoodleAssist repo at cad-trials/vendor/DoodleAssist with its base model
in backbone/foolkatGODOF_v3/ and checkpoint/controlnext-48000.bin (see cad-trials/envs/doodleassist.md).

oneshot: each <name>.png (dark lines on white) is fitted onto a 512x512 white canvas and regenerated
  whole (mask = everything, previous result = blank). Writes <name>_input.png and <name>_s<k>.png.
edit: each pair <name>_a.png / <name>_b.png (the same drawing without and with some strokes, same
  canvas) is run as two steps of a session: step 1 generates from _a; step 2 regenerates only where _b
  added ink (dilated), keeping the rest of step 1's result, as the DoodleAssist UI does. Writes
  <name>_step1_s<k>.png, <name>_step2_s<k>.png and <name>_mask.png.

The prompt replaces DoodleAssist's anime defaults with a technical-drawing prompt (--prompt).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

REPO = Path(__file__).resolve().parents[2] / "vendor" / "DoodleAssist"
sys.path.insert(0, str(REPO))

SIZE = 512
PROMPT = "mechanical part, technical drawing, lineart, monochrome, white background, simple background"
NEGATIVE = "person, girl, boy, face, hair, color, shading, text"


def load_pipeline(base: Path, ckpt: Path, device: str, scale: float):
    from diffusers import AutoencoderKL, UniPCMultistepScheduler
    from transformers import AutoTokenizer, CLIPTextModel

    from models.controlnext import ControlNeXtModel
    from models.unet import UNet2DConditionModel
    from pipeline.pipeline_controlnext import StableDiffusionControlNeXtPipeline
    from safetensors.torch import load_file

    vae = AutoencoderKL.from_pretrained(base, subfolder="vae")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder")
    tokenizer = AutoTokenizer.from_pretrained(base, subfolder="tokenizer", use_fast=False)
    controlnext = ControlNeXtModel(controlnext_scale=scale)
    state = load_file(ckpt) if str(ckpt).endswith(".safetensors") else torch.load(ckpt, map_location="cpu")
    controlnext.load_state_dict(state, strict=True)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet")
    pipe = StableDiffusionControlNeXtPipeline.from_pretrained(
        base, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
        controlnext=controlnext, safety_checker=None)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


TO_TENSOR = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])


def fit_canvas(img: Image.Image, margin: float = 0.06, ink_width: int = 0) -> Image.Image:
    """Crop to the ink, scale the long side to fill the canvas minus a margin, center on white.
    ink_width > 0 redraws the strokes solid black, ink_width px wide (DoodleAssist's own editor draws
    solid black strokes; CADSketchNet's are thin and light grey)."""
    g = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(g < 200)
    if len(xs):
        g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = g.shape
    s = SIZE * (1 - 2 * margin) / max(h, w)
    g = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((SIZE, SIZE), 255, np.uint8)
    y0, x0 = (SIZE - g.shape[0]) // 2, (SIZE - g.shape[1]) // 2
    out[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g
    if ink_width > 0:
        ink = (out < 200).astype(np.uint8)
        if ink_width > 1:
            ink = cv2.dilate(ink, np.ones((ink_width, ink_width), np.uint8))
        out = np.where(ink > 0, 0, 255).astype(np.uint8)
    return Image.fromarray(out).convert("RGB")


def generate(pipe, sketch: Image.Image, bg: Image.Image, mask01: np.ndarray, n: int, seed: int, args):
    """mask01: (512, 512) in [0, 1], 1 = regenerate."""
    mask_s = cv2.resize(mask01.astype(np.float32), (64, 64), interpolation=cv2.INTER_LINEAR)
    mask_s = torch.tensor(mask_s)[None, None]
    bg_t = TO_TENSOR(bg.convert("RGB"))[None]
    g = torch.Generator(device=args.device).manual_seed(seed)
    with torch.autocast(args.device):
        imgs = pipe(args.prompt, sketch, mask=None, mask_s=mask_s, image_bg=bg_t,
                    num_images_per_prompt=n, num_inference_steps=args.steps, generator=g,
                    negative_prompt=args.negative).images
    return [Image.fromarray(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)) for im in imgs]


def run_oneshot(pipe, src: Path, out: Path, args):
    blank = Image.new("RGB", (SIZE, SIZE), "white")
    full = np.ones((SIZE, SIZE), np.float32)
    for p in sorted(src.glob("*.png")):
        sketch = fit_canvas(Image.open(p), ink_width=args.ink_width)
        sketch.save(out / f"{p.stem}_input.png")
        for k, im in enumerate(generate(pipe, sketch, blank, full, args.samples, args.seed, args)):
            im.save(out / f"{p.stem}_s{k}.png")
        print("oneshot", p.stem, flush=True)


def run_edit(pipe, src: Path, out: Path, args):
    blank = Image.new("RGB", (SIZE, SIZE), "white")
    full = np.ones((SIZE, SIZE), np.float32)
    for a in sorted(src.glob("*_a.png")):
        name = a.stem[:-2]
        sa = Image.open(a).convert("RGB")
        sb = Image.open(src / f"{name}_b.png").convert("RGB")
        added = (np.asarray(sb.convert("L")) < 200) & ~(np.asarray(sa.convert("L")) < 200)
        mask = cv2.dilate(added.astype(np.uint8), np.ones((args.dilate, args.dilate), np.uint8)).astype(np.float32)
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / f"{name}_mask.png")
        step1 = generate(pipe, sa, blank, full, args.samples, args.seed, args)
        for k, im1 in enumerate(step1):
            im1.save(out / f"{name}_step1_s{k}.png")
            im2 = generate(pipe, sb, im1, mask, 1, args.seed + k, args)[0]
            im2.save(out / f"{name}_step2_s{k}.png")
        print("edit", name, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["oneshot", "edit"])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--base", default=str(REPO / "backbone" / "foolkatGODOF_v3"))
    ap.add_argument("--ckpt", default=str(REPO / "checkpoint" / "controlnext-48000.bin"))
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--negative", default=NEGATIVE)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--scale", type=float, default=0.9, help="ControlNeXt control level (repo default)")
    ap.add_argument("--dilate", type=int, default=25, help="px, region around added strokes to regenerate")
    ap.add_argument("--ink-width", type=int, default=0,
                    help="oneshot: redraw input strokes solid black, this many px wide (0 = as drawn)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(vars(args), indent=1))
    pipe = load_pipeline(Path(args.base), Path(args.ckpt), args.device, args.scale)
    (run_oneshot if args.mode == "oneshot" else run_edit)(pipe, Path(args.src), out, args)


if __name__ == "__main__":
    main()
