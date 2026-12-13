# Smoke Signals

> DRAFT — private. Copy to be reviewed before release.

Can an AI write with smoke? A smoke plume rises from a single source. Contestants may only place timed fans. When the fans stop, the smoke has to drift into a target shape on its own. Machine-scored, continuous, no answer key.

## Status
- `sim/smoke_v0.c` — 128×128 Stable Fluids (Stam 1999) reference simulator used for the first sample game (CPU, C).
- v1 (in progress): GPU simulator in PyTorch, higher resolution, vorticity confinement, differentiable, fan visualisation.

## Rules (v0)
See `sim/TASK_v0.zh.md` and the header of `sim/smoke_v0.c`.
