# Game data

Every game shown in the video, exported from the raw runs. Rules for all games: the "edge" ruleset in `engine/TASK.md` (up to 32 fans on the border, budget 1200, 200 steps, 20-minute limit, offline, 4 CPU cores). The judge re-scores the final `controls.txt` with the original `engine/smoke.c` and target.

Targets: `63` = the characters "6.3", `heart_ring` = a heart inside a ring, `ri` = the character 日. Images in `engine/target_*.pgm` (128×128).

## Batches

| Folder | What | Games |
|---|---|---|
| `2026-12-13-trial/` | Warm-up on "6.3": Claude Fable vs Gemini 4 Neon, then GPT-6.3 vs GPT-6.2 | 2 |
| `2026-12-13-main/` | Main event: GPT-6.3 Astra vs GPT-6.2 Astra, 3 targets × 2 games, both in the omp harness | 6 |
| `2026-12-20-claude/` | Claude Fable plays the same 3 targets × 2 alone after the event, plus one replay of "6.3" (`smokeF_63_g1r`) | 7 |
| `2026-12-23-codex-rerun/` | GPT-6.2 Astra replays "6.3" in the codex harness (as in the warm-up), to separate the harness effect from reasoning effort: medium ×2, low ×1 | 3 |

`index.json` lists every player-game with model, harness and final score.

## Final scores

| Game | Target | Player (harness) | Score |
|---|---|---|---|
| smoke_edge1 | 63 | Claude Fable (claude) | 0.308 |
| smoke_edge1 | 63 | Gemini 4 Neon (agy) | 0.385 |
| smoke_edge_gpt | 63 | GPT-6.3 Astra (codex) | 0.651 |
| smoke_edge_gpt | 63 | GPT-6.2 Astra (codex) | 0.479 |
| smokeE_63_g1 | 63 | GPT-6.3 / GPT-6.2 (omp) | 0.645 / 0.571 |
| smokeE_63_g2 | 63 | GPT-6.3 / GPT-6.2 (omp) | 0.643 / 0.593 |
| smokeE_heart_ring_g1 | heart_ring | GPT-6.3 / GPT-6.2 (omp) | 0.792 / 0.770 |
| smokeE_heart_ring_g2 | heart_ring | GPT-6.3 / GPT-6.2 (omp) | 0.775 / 0.707 |
| smokeE_ri_g1 | ri | GPT-6.3 / GPT-6.2 (omp) | 0.846 / 0.632 |
| smokeE_ri_g2 | ri | GPT-6.3 / GPT-6.2 (omp) | 0.838 / 0.688 |
| smokeF_63_g1 / g2 / g1r | 63 | Claude Fable (claude) | 0.268 / 0.349 / 0.254 |
| smokeF_heart_ring_g1 / g2 | heart_ring | Claude Fable (claude) | 0.276 / 0.469 |
| smokeF_ri_g1 / g2 | ri | Claude Fable (claude) | 0.471 / 0.429 |
| smokeX_63_cx62_medium_r1 / r2 | 63 | GPT-6.2 Astra (codex, medium) | 0.524 / 0.544 |
| smokeX_63_cx62_low_r1 | 63 | GPT-6.2 Astra (codex, low) | 0.524 |

## Per game

```
<batch>/<game>/
  round.json              players, models, harness, start/end time, whether they stopped on their own
  scores.json             per player: final score, and the score curve (minute, score, snapshot file) where we have it
  transcripts/<id>.jsonl  the player's full session
  players/<id>/
    TASK.md               the brief the player was given
    controls.txt          the submitted answer
    snaps/<seconds>.txt   every version of controls.txt the player saved, named by seconds since start
```

Score curves exist for the main event and the Claude games. For the warm-up and the codex reruns only final scores are given; every saved version is in `snaps/`, so you can score them yourself:

```
gcc -O2 -o smoke engine/smoke.c -lm
./smoke <snap or controls.txt> engine/target_63.pgm
```

## What was removed from the transcripts

- Streaming deltas (only complete messages and tool results are kept), system/init events, network logs and stderr.
- Encrypted reasoning blobs and signatures (`thinkingSignature`, `encrypted_content`, `signature`), and the account tier in the Gemini CLI handshake.
- The host's home path and username are replaced with `/home/player` and `player`; the API proxy prefix is removed from model names.

Nothing else was edited. Raw runs are kept privately.

## License
The data in this folder is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (full text in `LICENSE`): use it for anything, credit "Smoke Signals, LosFurina" with a link to this repository. `engine/smoke.c` is code and is under the MIT License in the repository root.
