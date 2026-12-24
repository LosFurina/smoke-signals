# Smoke Signals

Can an AI write with smoke? A smoke plume rises from a single source. Contestants may only place timed fans. When the fans stop, the smoke has to drift into a target shape on its own. Machine-scored, continuous, no answer key.

## Status
- `sim/smoke_v0.c` — 128×128 Stable Fluids (Stam 1999) reference simulator used for the first sample game (CPU, C).
- v1 (in progress): GPU simulator in PyTorch, higher resolution, vorticity confinement, differentiable, fan visualisation.

## Rules (v0)
See `sim/TASK_v0.zh.md` and the header of `sim/smoke_v0.c`.

## Game data
`data/` holds every game shown in the video: the warm-up, the main event (GPT-6.3 vs GPT-6.2, 6 games), Claude's 7 games after the event, and the 3 codex reruns. That covers full transcripts, every saved answer, score curves, and the engine and targets the games were judged with. See `data/README.md`.

## License
Code (simulators, baselines, tools, and `data/engine/smoke.c`) is under the MIT License, see `LICENSE`. Game data in `data/` (transcripts, saved answers, scores, targets) is under CC BY 4.0, see `data/LICENSE`.
