# Run-level replication and decoder check

Pre-specified in the [amendment of 8 December 2026](../../../reports/amendments.md#8-december-2026--run-level-replication-and-decoder-sensitivity) before any of these runs. The owner later capped further GPU use at one hour, so 12 of the 13 runs were not run ([GPU cap](../../../reports/amendments.md#8-december-2026--one-hour-gpu-cap-on-the-replication)). 1 of 1 scheduled replication run has a development result. Each count is the number of the 32 development problems with every step exact in one greedy answer. A run with 5 or fewer counts as collapsed; that threshold was set after the seed-17 runs and fixed before the new seeds.

No seed-29 or seed-43 run was trained, so the spread within each arm, the per-seed contrasts and the new-seed collapse check have no data. The seed-17 counts are in the main results table.

`winner-d2-17r` started from the same initial adapter as `winner-d2` (SHA-256 of the LoRA state). An operating-system restart interrupted it; it resumed from its update-104 checkpoint, which restores the optimizer, scheduler and random-generator state. `winner-d2` ran without a resume. Its sampled answers first differed at update 5. Before that point, 1 of 2 updates with mixed rewards logged a different gradient norm on identical inputs. On the rerun's own training answers, Judge 2 changed the relative credit Judge 1 alone would have given in 0 of 256 groups. Development: 32 of 32 against 29 of 32 for `winner-d2`.

**Decoder sensitivity.** Registered development answers were decoded with the repetition penalty of 1.1 inherited from the Qwen2.5 generation config; training rollouts used 1.0. The same checkpoints were decoded greedily at 1.0 on the same problems. Runs whose collapse class changes: 1 of 12 (`calibrated/exact-prefix2`, 4/32 to 6/32). Under the GPU cap, 12 of the 12 listed checkpoints were decoded.

| Run | Penalty 1.1 (registered) | Penalty 1.0 | Change |
| --- | --- | --- | --- |
| `calibrated/alt-exact-solver` | 2 | 5 | +3 |
| `calibrated/base` | 20 | 21 | +1 |
| `calibrated/d2-17` | 25 | 25 | +0 |
| `calibrated/d3-17` | 3 | 4 | +1 |
| `calibrated/exact-prefix2` | 4 | 6 | +2 |
| `calibrated/flat-17` | 24 | 23 | -1 |
| `calibrated/oracle-17` | 32 | 32 | +0 |
| `calibrated/top-prefix1` | 2 | 2 | +0 |
| `new-judges/winner-d1` | 18 | 18 | +0 |
| `new-judges/winner-d2` | 29 | 28 | -1 |
| `new-judges/winner-d2-17r` | 32 | 32 | +0 |
| `new-judges/winner-d3` | 27 | 27 | +0 |

