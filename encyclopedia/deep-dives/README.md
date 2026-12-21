# Deep dives: learning the field

*Last updated: 2026-12-21*

Detailed study notes on the work closest to the thesis, in the order to read them. Each page has:
what the paper does, how, the numbers that matter, its limits, **what we take**, **what doesn't
transfer**, and questions to think about. Shorter summaries of every cited paper are in
[../literature.md](../literature.md).

## Reading order

| # | Page | Read it for | Time |
|---|---|---|---|
| 0 | [concepts.md](concepts.md) | Constraint programs, solvers, what survives an oblique view, set prediction, metrics | 20 min |
| 1 | [../pieces/vectorizer.md](../pieces/vectorizer.md) | Stage 1 (Deep Sketch Vectorization) and what we found on real sketches | 20 min |
| 2 | [vitruvion.md](vitruvion.md) | The closest one-shot system (image → primitives → constraints → solver) and the SketchGraphs data | 30 min |
| 3 | [davinci-picasso.md](davinci-picasso.md) | State of the art; joint constraints; learning without labels | 30 min |
| 4 | [interactive-beautification.md](interactive-beautification.md) | The interactive ancestors (Pegasus, ShipShape) and our rule-based baseline | 25 min |
| 5 | [sketch2cad-free2cad.md](sketch2cad-free2cad.md) | Freehand → CAD, incrementally and all at once; network + fitting | 30 min |
| 6 | [image-to-cad-2024-25.md](image-to-cad-2024-25.md) | Newer image methods a reviewer will cite | 15 min |
| 7 | [interactive-diffusion.md](interactive-diffusion.md) | The raster alternative and why we chose explicit geometry | 10 min |

## The field on one page

```
                    one-shot                                   interactive
              ┌──────────────────────────────────┐   ┌───────────────────────────────────┐
 flat 2D      │ SketchGraphs, Vitruvion, DAVINCI,│   │ Pegasus (1997), ShipShape (2016)  │
 profiles     │ PICASSO, PpaCAD, PHT-CAD         │   │ rule-based, lines/arcs/Béziers    │
 (learned)    │ image → primitives (+constraints)│   │                                   │
              └──────────────────────────────────┘   └───────────────────────────────────┘
 3D parts,    ┌──────────────────────────────────┐   ┌───────────────────────────────────┐
 drawn in     │ Free2CAD (→ 3D operations)       │   │ Sketch2CAD (→ 3D operations)      │
 3/4 view     │ ** our one-shot cadification **  │   │ ** our interactive cadification **│
              │    (→ 2D primitives+constraints) │   │    (→ 2D primitives+constraints)  │
              └──────────────────────────────────┘   └───────────────────────────────────┘
 raster       DoodleAssist, SketchAssist, CoProSketch: interactive, but images, no geometry
```

Our thesis fills the two cells marked `**`: hand-drawn 3D-part sketches → editable 2D CAD drawings,
first one-shot, then interactive.

## Recurring lessons across these papers

1. **Synthetic training data is standard**, and how it's roughened decides how well real input works
   (Vitruvion: 47% → 76% on real drawings with synthetic hand-drawn training).
2. **Network + geometry beats network alone:** networks decide types and grouping; fitting or a
   solver gives exact numbers (Sketch2CAD, Vitruvion, PpaCAD).
3. **Constraint models must see noisy input in training** (Vitruvion: 91% → 69% otherwise).
4. **Context matters for incremental input** (Sketch2CAD: face IoU 92% → 3% without it).
5. **Ambiguity is handled by candidates** in interactive systems (Pegasus, ShipShape), but users may
   prefer to redraw.
6. **Almost nothing has released code** except Vitruvion, Sketch2CAD, Free2CAD and DoodleAssist.
