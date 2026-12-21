# Newer image → CAD sketch methods: Wang et al. (2024) and PHT-CAD (2025)

*Last updated: 2026-12-21. Both read in full (arXiv HTML); PHT-CAD's GitHub repository checked.*

**Papers.**
- Wang, Wang, Wu, Xiao, Xu. "Parametric Primitive Analysis of CAD Sketches with Vision Transformer."
  IEEE Transactions on Industrial Informatics, 2024. [arXiv 2407.00410](https://arxiv.org/abs/2407.00410).
  Called "PpaCAD" by later papers. No code.
- Niu, Chen, Yu, Chen, Que, Li, Xue (Fudan). "PHT-CAD: Efficient CAD Parametric Primitive Analysis with
  Progressive Hierarchical Tuning." [arXiv 2503.18147](https://arxiv.org/abs/2503.18147) (venue not
  stated). Repo <https://github.com/yuwen-chen616/PHT-CAD> holds a README only — **no code or weights**.
  Dataset ParaCAD on ModelScope (not checked).

**Why they matter to us:** they are what a reviewer will cite as "image-to-CAD-sketch is solved".
Knowing exactly what they assume (flat profiles, synthetic noise, no ellipses, no released models)
lets us say why it isn't solved for our case.

## Wang et al. 2024 ("PpaCAD")

- **Task:** 128×128 sketch image (Vitruvion's synthetic hand-drawn renders) → primitives → constraints.
  Same 4 primitive types and 6-bit quantization as Vitruvion.
- **Model:** two DETR-style set predictors. Primitive model: ViT encoder (64 patches), 12 layers,
  learnable queries, separate heads for type, flag and parameters, Hungarian matching. Constraint
  model: primitives in, constraint queries out, a pointer module picks the referenced primitives.
- **Results (their numbers, noisy test):** primitive parameter accuracy 87% vs Vitruvion's 49%;
  constraint type/parameter accuracy 96%/97% vs Vitruvion's 58%/50%. (PICASSO's later
  reimplementation found much smaller gains — numbers depend heavily on setup.)
- **Ablations worth knowing:** predicting parameters as classes beats regression (CD 0.020 vs 0.062);
  applying the predicted constraints improves primitive accuracy (87 → 89%).
- **Limitations:** primitive and constraint stages separate; four primitive types; no real drawings.

## PHT-CAD 2025

- **Task:** 2D engineering drawings (profiles, with or without **dimension annotations**) → structured
  text listing primitives, constraints and dimensions.
- **Model:** a vision-language model (ViT + Qwen2.5 decoder, initialized from the 0.5B OCR model
  GOT) that writes the output as text; special tokens feed small regression heads so coordinates are
  numerically precise.
- **Training in three stages** ("progressive hierarchical tuning"): single primitives → whole
  sketches with constraints → dimensioned drawings. Each stage removed costs 12–15% accuracy.
- **ParaCAD dataset:** ~4M SketchGraphs / CAD-as-Language sketches converted to DXF with automatic
  dimensions (10M training images), plus **3,000 real industrial drawings** for testing (source and
  content undocumented). Constraints were re-derived with geometric heuristics.
- **Results:** on hand-drawn (synthetic) SketchGraphs images, accuracy 0.80 vs PICASSO 0.66 and
  Vitruvion 0.46; constraint F1 0.76. Some table inconsistencies (noted by our reader).
- **Limitations:** no limitations section; no code; flat 2D profiles only, no oblique views.

## What we take

- Classification over coordinate bins beats regression; pointer modules for references.
- **Curriculum training** (simple → complex) — a natural fit for us: clean flat profiles → our clean
  oblique drawings → rough sketches.
- A solid/dashed flag per line (PHT-CAD) — relevant if we ever handle hidden lines.
- Dimension reading is a separate, solved-ish problem for typed drawings; handwritten dimensions on
  sketches would be new.

## What doesn't transfer

Flat profiles, no ellipses, synthetic "hand-drawn" noise, no released models. Neither is usable as a
baseline without reimplementation; we cite their numbers and position against their assumptions.
