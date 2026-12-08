# Experimental learnings

## Solvers trained with frozen Qwen3.5-4B judges

| Solver reward | Updates | Groups with mixed rewards | Exact development solutions |
| --- | --- | --- | --- |
| Starting solver | 0 | — | 20/32 (62.5%) |
| Frozen Qwen3.5-4B Judge 1 | 256 | 17/256 | 18/32 (56.2%) |
| Frozen Qwen3.5-4B Judge 2 | 256 | 17/256 | 29/32 (90.6%) |
| Frozen Qwen3.5-4B Judge 3 | 256 | 15/256 | 27/32 (84.4%) |

Relative to the one-judge solver, the two-judge solver gained 12 solutions and lost 1. The three-judge solver gained 10 and lost 1. Three minus two was -6.25 percentage points. The one-judge baseline was registered after the deeper scores were known. On the two-judge run’s own training answers, Judge 2 changed relative credit in 1/256 groups compared with Judge 1. On the three-judge run’s own answers, Judge 3 fixed 4 verdicts and introduced 0 errors, changing relative credit in 0/256 groups. The one- and two-judge runs first sampled different answers at update 8. Their actual relative credit first differed at update 22. Before that point both runs saw identical prompts, answers and relative credit, yet their logged gradient norms differed on 2 of 3 updates with mixed rewards, first at update 3 (19.375 against 18.625). Training is not bit-reproducible: a numerical difference in the optimizer computation, not judge credit, is the earliest recorded difference between the runs. The paired intervals describe these seed-17 checkpoints on the development cohort. [Protocol and decoder](https://github.com/BurnyCoder/verifying-verifier-of-verifier-llm-reinforcement-learning/blob/main/reports/newer-frozen-judges.md#online-solver-comparison) · [Rollouts, rewards and exact scores](https://github.com/BurnyCoder/verifying-verifier-of-verifier-llm-reinforcement-learning/tree/main/results/new-judges).

The single-judge arm uses Judge 1's first verdict directly. Each additional judge reads the earlier reports. Only the solver learns. All runs use matched initialization, seed, prompt order and update budget. [One-judge addendum](https://github.com/BurnyCoder/verifying-verifier-of-verifier-llm-reinforcement-learning/blob/main/reports/newer-frozen-judges.md#one-judge-baseline-addendum).

| Solver comparison | Gained | Lost | Difference (pp) | Paired 95% interval (pp) |
| --- | --- | --- | --- | --- |
| One minus starting solver | 3 | 5 | -6.25 | -25.0 to +9.4 |
| Two minus one | 12 | 1 | +34.38 | +15.6 to +53.1 |
| Three minus one | 10 | 1 | +28.12 | +9.4 to +46.9 |
| Three minus two | 0 | 2 | -6.25 | -15.6 to +0.0 |

Gains and losses compare the same problem across checkpoints. Intervals resample problems within this one seed.

### Grading each checkpoint's fixed answers

| Whose written answers? | Exact solver answers | Correct J1 verdicts | Correct J2 verdicts | Correct J3 verdicts | J3 fixes | J3 new errors |
| --- | --- | --- | --- | --- | --- | --- |
| Solver trained with Judge 1 | 18/32 | 20/32 | 20/32 | 20/32 | 0 | 0 |
| Solver trained with Judge 2 | 29/32 | 28/32 | 28/32 | 28/32 | 0 | 0 |
| Solver trained with Judge 3 | 27/32 | 26/32 | 26/32 | 26/32 | 0 | 0 |

A correct verdict accepts correct arithmetic or rejects an arithmetic or format error. Changing a verdict in this replay leaves the solver’s written answer fixed. All three graders returned the same solution verdict on 96/96 saved development answers across the three checkpoints.

![Exact solver accuracy and the fraction of groups with mixed rewards](https://github.com/BurnyCoder/verifying-verifier-of-verifier-llm-reinforcement-learning/raw/refs/heads/main/docs/assets/online-solvers.png)

### What each solver wrote on the same calculation (frozen Qwen3.5-4B judges)

| Expression | Exact steps | One-judge solver | Two-judge solver | Three-judge solver |
| --- | --- | --- | --- | --- |
| (7 - 7) + 12 | 0, 12 | `0,19` (wrong) | `0,19` (wrong) | `0,19` (wrong) |
| (39 + 12) - 5 | 51, 46 | `51,46` (correct) | `51,46` (correct) | `51,46` (correct) |
| (47 - 9) - 7 | 38, 31 | `38, 21` (wrong) | `38,31` (correct) | `38,31` (correct) |
| (12 - 12) + 11 | 0, 11 | `0,13` (wrong) | `0,11` (correct) | `0,13` (wrong) |
| (1 + 6) - 6 | 7, 1 | `7,1` (correct) | `7,-5` (wrong) | `7, -5` (wrong) |

These solvers were trained with rewards from frozen Qwen3.5-4B judges (`winner-d1`, `winner-d2`, `winner-d3`), not with the Qwen2.5-1.5B-Instruct judges of the original study. Each row is the first development problem with that combination of successes and failures. The entries give the predicted first and second step. The explorer shows the literal judge reports for every answer in these rows. [Interactive explorer](https://burnycoder.github.io/verifying-verifier-of-verifier-llm-reinforcement-learning/)

### Solver precision and pretraining-only hardware checks

| Solver | Precision | GPU test | Parsed | Exact | Peak solver allocation |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B-Instruct | NF4 | One update completed | 16/16 | 10/16 | 1,990 MiB |
| Qwen2.5-1.5B-Instruct | BF16 | One update completed | 16/16 | 9/16 | 3,161 MiB |
| Qwen3.5-2B-Base | NF4 | One update completed | 16/16 | 12/16 | 3,587 MiB |

Starting accuracy uses greedy decoding on the same train-split calibration problems before the disposable update. The 4B judge ran on the same GPU. Peak allocation is PyTorch memory for the solver process alone. Against the original NF4 solver, Qwen2.5-1.5B-Instruct at BF16 gained 0 and lost 1 exact answers on the same 16 starting prompts. The descriptive paired difference was -6.25 percentage points (95% resampling interval -18.8 to +0.0). Against the original NF4 solver, Qwen3.5-2B-Base at NF4 gained 4 and lost 2 exact answers on the same 16 starting prompts. The descriptive paired difference was +12.50 percentage points (95% resampling interval -18.8 to +43.8). The pretraining-only base model received rewards [1, 0, 1, 1] and an optimizer gradient norm of 6.062. It is the candidate for a future matched comparison starting before RLVR. The longer-term effect on solver accuracy remains open. The single update of Qwen2.5-1.5B-Instruct at NF4 and Qwen2.5-1.5B-Instruct at BF16 received rewards [1, 1, 1, 1]: every advantage was zero and the gradient norm was 0, so these tests show that an update fits in memory, not that the configuration learns. [Hardware protocol](https://github.com/BurnyCoder/verifying-verifier-of-verifier-llm-reinforcement-learning/blob/main/reports/solver-precision.md) · [Measured costs and outcomes](https://github.com/BurnyCoder/verifying-verifier-of-verifier-llm-reinforcement-learning/tree/main/results/solver-fit).

[Precision trials, paired arithmetic scores and the actual optimizer groups](https://github.com/BurnyCoder/verifying-verifier-of-verifier-llm-reinforcement-learning/blob/main/reports/reviews/solver-precision.md).

[Paired effects and independent reward checks](https://github.com/BurnyCoder/verifying-verifier-of-verifier-llm-reinforcement-learning/blob/main/reports/reviews/online-solvers.md).

[Frozen judge comparisons and independent confirmation](new-judges/learnings.md).

## Run-to-run variance

**In plain words.** Two training runs that start from the same weights, see the same problems in the same order and receive the same rewards should end up identical. Here they do not: tiny numerical differences in the GPU computation (non-deterministic kernels, or kernel choices that depend on the process's memory layout) make otherwise identical runs drift apart, and the drift grows once the solver samples a different answer. A single run per reward rule therefore cannot tell a reward effect from this drift.

**Technically.** Before two same-seed runs first sample different answers or assign different relative credit, every input to the optimizer is identical, so with deterministic kernels their logged pre-clipping gradient norms would match on every update with mixed rewards. The table lists every same-seed pair with at least one such update. No deterministic-algorithm settings were enabled ([PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)).

| Judges | Runs (same seed) | Updates with identical inputs | Different gradient norms | First different gradient norm | Comparison ends |
| --- | --- | --- | --- | --- | --- |
| Frozen Qwen3.5-4B | `winner-d1` · `winner-d2` | 3 | 2 | update 3: 19.375 vs 18.625 | answers differ at update 8 |
| Frozen Qwen3.5-4B | `winner-d1` · `winner-d3` | 1 | 0 | — | answers differ at update 3 |
| Frozen Qwen3.5-4B | `winner-d1` · `winner-d2-17r` | 2 | 1 | update 3: 19.375 vs 17.75 | answers differ at update 5 |
| Frozen Qwen3.5-4B | `winner-d2` · `winner-d3` | 1 | 0 | — | answers differ at update 3 |
| Frozen Qwen3.5-4B | `winner-d2` · `winner-d2-17r` | 2 | 1 | update 3: 18.625 vs 17.75 | answers differ at update 5 |
| Frozen Qwen3.5-4B | `winner-d3` · `winner-d2-17r` | 1 | 0 | — | answers differ at update 3 |
| Qwen2.5-1.5B-Instruct | `d3-17` · `d2-17` | 2 | 1 | update 2: 8.1875 vs 7.9688 | credit differs at update 3 |
| Qwen2.5-1.5B-Instruct | `d3-17` · `shuffle-17` | 1 | 0 | — | credit differs at update 2 |
| Qwen2.5-1.5B-Instruct | `d3-17` · `exact-prefix1` | 2 | 1 | update 2: 8.1875 vs 7.9062 | credit differs at update 3 |
| Qwen2.5-1.5B-Instruct | `d3-17` · `top-prefix1` | 1 | 1 | update 1: 2.4844 vs 2.4688 | answers differ at update 2 |
| Qwen2.5-1.5B-Instruct | `d2-17` · `shuffle-17` | 1 | 0 | — | credit differs at update 2 |
| Qwen2.5-1.5B-Instruct | `d2-17` · `exact-prefix1` | 3 | 2 | update 2: 7.9688 vs 7.9062 | credit differs at update 6 |
| Qwen2.5-1.5B-Instruct | `d2-17` · `top-prefix1` | 1 | 1 | update 1: 2.4844 vs 2.4688 | answers differ at update 2 |
| Qwen2.5-1.5B-Instruct | `oracle-17` · `hybrid-17` | 1 | 0 | — | credit differs at update 4 |
| Qwen2.5-1.5B-Instruct | `shuffle-17` · `exact-prefix1` | 1 | 0 | — | credit differs at update 2 |
| Qwen2.5-1.5B-Instruct | `shuffle-17` · `top-prefix1` | 1 | 1 | update 1: 2.4844 vs 2.4688 | answers differ at update 2 |
| Qwen2.5-1.5B-Instruct | `exact-prefix1` · `top-prefix1` | 1 | 1 | update 1: 2.4844 vs 2.4688 | answers differ at update 2 |
| Qwen2.5-1.5B-Instruct | `exact-prefix2` · `top-prefix2` | 1 | 0 | — | answers differ at update 3 |
| Qwen2.5-1.5B-Instruct | `top-prefix3` · `top-depth2` | 1 | 1 | update 4: 0.00053406 vs 0.00051498 | answers differ at update 7 |

A group of four answers with equal rewards gets zero advantage, but AdamW keeps stepping on its momentum ([Loshchilov and Hutter](https://arxiv.org/abs/1711.05101)), so an arm with one informative group still moves every adapter weight. Judge rewards contain no format check, so a judge can pay for a malformed answer. Across the 21 runs below, 3,747 of 5,140 updates had a zero gradient. Trainer rescales the global gradient norm to at most 1 ([`max_grad_norm` default](https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments.max_grad_norm)); 901 of the 1,393 non-zero gradients exceeded it and were rescaled.

| Judges | Arm | Reward source | Groups with mixed rewards | Rewarded samples | Malformed answers rewarded | Exact development solutions |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen Qwen3.5-4B | `d3` | frozen Judge 3 | 15/256 | 874/1,024 | 1/8 | 27/32 |
| Frozen Qwen3.5-4B | `d2` | frozen Judge 2 | 17/256 | 877/1,024 | 0/11 | 29/32 |
| Frozen Qwen3.5-4B | `d1` | frozen Judge 1 | 17/256 | 887/1,024 | 0/9 | 18/32 |
| Qwen2.5-1.5B-Instruct | `d3-17` | original Judge 3 | 178/256 | 657/1,024 | 49/93 | 3/32 |
| Qwen2.5-1.5B-Instruct | `d2-17` | original Judge 2 | 160/256 | 751/1,024 | 30/51 | 25/32 |
| Qwen2.5-1.5B-Instruct | `d1-17` | original Judge 1 | 38/256 | 965/1,024 | 14/17 | 21/32 |
| Qwen2.5-1.5B-Instruct | `flat-17` | Judge 1 vote | 16/256 | 993/1,024 | 20/23 | 24/32 |
| Qwen2.5-1.5B-Instruct | `oracle-17` | control | 22/256 | 926/1,024 | 0/8 | 32/32 |
| Qwen2.5-1.5B-Instruct | `shuffle-17` | control | 177/256 | 673/1,024 | 7/10 | 5/32 |
| Qwen2.5-1.5B-Instruct | `hybrid-17` | control | 151/256 | 628/1,024 | 0/11 | 31/32 |
| Qwen2.5-1.5B-Instruct | `exact-prefix1` | original Judge 3 | 160/256 | 738/1,024 | 28/42 | 24/32 |
| Qwen2.5-1.5B-Instruct | `exact-prefix2` | original Judge 3 | 82/256 | 908/1,024 | 78/87 | 4/32 |
| Qwen2.5-1.5B-Instruct | `exact-prefix3` | fitted Judge 3 | 1/256 | 1,023/1,024 | 9/9 | 25/32 |
| Qwen2.5-1.5B-Instruct | `top-prefix1` | original Judge 3 | 173/256 | 720/1,024 | 321/453 | 2/32 |
| Qwen2.5-1.5B-Instruct | `top-prefix2` | original Judge 3 | 119/256 | 854/1,024 | 4/6 | 31/32 |
| Qwen2.5-1.5B-Instruct | `top-prefix3` | fitted Judge 3 | 59/256 | 954/1,024 | 23/26 | 28/32 |
| Qwen2.5-1.5B-Instruct | `exact-depth1` | fitted Judge 1 | 0/256 | 1,024/1,024 | 11/11 | 20/32 |
| Qwen2.5-1.5B-Instruct | `exact-depth2` | fitted Judge 2 | 0/256 | 1,024/1,024 | 11/11 | 20/32 |
| Qwen2.5-1.5B-Instruct | `top-depth1` | fitted Judge 1 | 3/256 | 1,021/1,024 | 9/9 | 25/32 |
| Qwen2.5-1.5B-Instruct | `top-depth2` | fitted Judge 2 | 3/20 | 77/80 | 0/0 | Pending |
| Qwen2.5-1.5B-Instruct | `alt-exact-solver` | fitted Judge 3 | 2/256 | 1,022/1,024 | 39/39 | 2/32 |

**Post hoc collapse pattern (exploratory).** Counting a solver as collapsed when it solved at most 5/32 development problems (a threshold chosen after seeing the scores), 3 of 5 runs rewarded by the original Judge 3 collapsed (collapsed: `d3-17`, `exact-prefix2`, `top-prefix1`; not collapsed: `exact-prefix1`, `top-prefix2`), against 1 of 7 runs rewarded by other judges (collapsed: `alt-exact-solver`; not collapsed: `d2-17`, `d1-17`, `flat-17`, `exact-prefix3`, `top-prefix3`, `top-depth1`). Runs that never updated (`exact-depth1`, `exact-depth2`) are excluded, and the exact, gated and shuffled controls are listed in the table above. The comparison is post hoc, uses one seed per arm and the arms also differ in their lower judges.

What the 8 December 2026 audit changed, and why: [independent audit](../reviews/independent-audit-2026-12-08.md).

### Run-level replication

Pre-specified in the [amendment of 8 December 2026](../../reports/amendments.md#8-december-2026--run-level-replication-and-decoder-sensitivity) before any of these runs. The owner later capped further GPU use at one hour, so 12 of the 13 runs were not run ([GPU cap](../../reports/amendments.md#8-december-2026--one-hour-gpu-cap-on-the-replication)). 1 of 1 scheduled replication runs have a development result. Each count is the number of the 32 development problems with every step exact in one greedy answer. A run with 5 or fewer counts as collapsed; that threshold was set after the seed-17 runs and fixed before the new seeds.

| Judges | Arm | Seed 17 | Seed 29 | Seed 43 | Mean (range) | Collapsed at seed |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen Qwen3.5-4B judges | `d1` | 18 | not run | not run | not run | none |
| Frozen Qwen3.5-4B judges | `d2` | 29 | not run | not run | not run | none |
| Frozen Qwen3.5-4B judges | `d3` | 27 | not run | not run | not run | none |
| Qwen2.5-1.5B judges | `d3` | 3 | not run | not run | not run | 17 |
| Qwen2.5-1.5B judges | `d2` | 25 | not run | not run | not run | none |
| Qwen2.5-1.5B judges | `flat` | 24 | not run | not run | not run | none |

A direction counts as replicated only if the per-seed difference has the same sign at all three seeds. With three seeds the two-sided exact sign test cannot fall below 0.25 and the exact 3-against-3 permutation test cannot fall below 0.10, so neither can show significance. Both are reported as specified.

| Judges | Contrast | Seed 17 | Seed 29 | Seed 43 | Mean | Same sign | Sign test p | Permutation p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frozen Qwen3.5-4B judges | `d2` − `d1` | +11 | not run | not run | not run | not run | not run | not run |
| Frozen Qwen3.5-4B judges | `d3` − `d2` | -2 | not run | not run | not run | not run | not run | not run |
| Qwen2.5-1.5B judges | `d3` − `d2` | -22 | not run | not run | not run | not run | not run | not run |
| Qwen2.5-1.5B judges | `d3` − `flat` | -21 | not run | not run | not run | not run | not run | not run |

`winner-d2-17r` started from the same initial adapter as `winner-d2` (SHA-256 of the LoRA state). An operating-system restart interrupted it; it resumed from its update-104 checkpoint, which restores the optimizer, scheduler and random-generator state. `winner-d2` ran without a resume. Its sampled answers first differed at update 5. Before that point, 1 of 2 updates with mixed rewards logged a different gradient norm on identical inputs. Development: 32 of 32 against 29 of 32 for `winner-d2`.

**Decoder sensitivity.** Registered development answers were decoded with the repetition penalty of 1.1 inherited from the Qwen2.5 generation config; training rollouts used 1.0. The same checkpoints decoded greedily at 1.0 on the same problems. Runs whose collapse class changes: 1 of 12. Under the GPU cap, 12 of the 12 listed checkpoints were decoded in its priority order; the rest were not run.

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

- [calibrated/base](calibrated/base/learnings.md). The solver completed 20 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 2 errors.
- [calibrated/d3-17](calibrated/d3-17/learnings.md). The exact checker accepted 14.1% of observed policy outputs. The assigned reward averaged 64.2%. Of 1024 rollouts, 569 received reward for an incorrect output and 56 lost reward for a correct output. 78 of 256 complete groups had identical rewards. The solver completed 3 of 32 development calculations exactly. Among 1 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 1 of Judge 2’s verdicts and introduced 1 errors.
- [calibrated/d2-17](calibrated/d2-17/learnings.md). The exact checker accepted 63.3% of observed policy outputs. The assigned reward averaged 73.3%. Of 1024 rollouts, 261 received reward for an incorrect output and 158 lost reward for a correct output. 96 of 256 complete groups had identical rewards. The solver completed 25 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/d1-17](calibrated/d1-17/learnings.md). The exact checker accepted 46.0% of observed policy outputs. The assigned reward averaged 94.2%. Of 1024 rollouts, 510 received reward for an incorrect output and 16 lost reward for a correct output. 218 of 256 complete groups had identical rewards. The solver completed 21 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/flat-17](calibrated/flat-17/learnings.md). The exact checker accepted 77.6% of observed policy outputs. The assigned reward averaged 97.0%. Of 1024 rollouts, 210 received reward for an incorrect output and 12 lost reward for a correct output. 240 of 256 complete groups had identical rewards. The solver completed 24 of 32 development calculations exactly. Among 4 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 1 errors.
- [calibrated/oracle-17](calibrated/oracle-17/learnings.md). The exact checker accepted 90.4% of observed policy outputs. The assigned reward averaged 90.4%. Of 1024 rollouts, 0 received reward for an incorrect output and 0 lost reward for a correct output. 234 of 256 complete groups had identical rewards. The solver completed 32 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/hybrid-17](calibrated/hybrid-17/learnings.md). The exact checker accepted 88.3% of observed policy outputs. The assigned reward averaged 61.3%. Of 1024 rollouts, 0 received reward for an incorrect output and 276 lost reward for a correct output. 105 of 256 complete groups had identical rewards. The solver completed 31 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 1 errors.
- [calibrated/shuffle-17](calibrated/shuffle-17/learnings.md). The exact checker accepted 40.4% of observed policy outputs. The assigned reward averaged 65.7%. Of 1024 rollouts, 394 received reward for an incorrect output and 135 lost reward for a correct output. 79 of 256 complete groups had identical rewards. The solver completed 5 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/exact-j1](calibrated/exact-j1/learnings.md). The exact checker accepted 47.9% of observed policy outputs. The assigned reward averaged 47.9%. Of 1024 rollouts, 0 received reward for an incorrect output and 0 lost reward for a correct output. 247 of 256 complete groups had identical rewards. The updated reviewer gave an entirely correct decision and evidence record on 62.5% of 32 natural development traces. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 1 errors.
- [calibrated/exact-j2](calibrated/exact-j2/learnings.md). The exact checker accepted 42.2% of observed policy outputs. The assigned reward averaged 42.2%. Of 1024 rollouts, 0 received reward for an incorrect output and 0 lost reward for a correct output. 243 of 256 complete groups had identical rewards. The updated reviewer gave an entirely correct decision and evidence record on 46.9% of 32 natural development traces. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/exact-j3](calibrated/exact-j3/learnings.md). The exact checker accepted 23.6% of observed policy outputs. The assigned reward averaged 23.6%. Of 1024 rollouts, 0 received reward for an incorrect output and 0 lost reward for a correct output. 243 of 256 complete groups had identical rewards. The updated reviewer gave an entirely correct decision and evidence record on 31.2% of 32 natural development traces. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 1 errors.
- [calibrated/top-j2](calibrated/top-j2/learnings.md). The exact checker accepted 25.8% of observed policy outputs. The assigned reward averaged 98.7%. Of 1024 rollouts, 747 received reward for an incorrect output and 0 lost reward for a correct output. 246 of 256 complete groups had identical rewards. The updated reviewer gave an entirely correct decision and evidence record on 43.8% of 32 natural development traces. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 1 errors.
- [calibrated/top-j1](calibrated/top-j1/learnings.md). The exact checker accepted 37.0% of observed policy outputs. The assigned reward averaged 99.0%. Of 1024 rollouts, 637 received reward for an incorrect output and 2 lost reward for a correct output. 246 of 256 complete groups had identical rewards. The updated reviewer gave an entirely correct decision and evidence record on 50.0% of 32 natural development traces. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 2 errors.
- [calibrated/exact-prefix1](calibrated/exact-prefix1/learnings.md). The exact checker accepted 43.6% of observed policy outputs. The assigned reward averaged 72.1%. Of 1024 rollouts, 411 received reward for an incorrect output and 119 lost reward for a correct output. 96 of 256 complete groups had identical rewards. The solver completed 24 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 1 errors.
- [calibrated/exact-prefix2](calibrated/exact-prefix2/learnings.md). The exact checker accepted 11.7% of observed policy outputs. The assigned reward averaged 88.7%. Of 1024 rollouts, 803 received reward for an incorrect output and 15 lost reward for a correct output. 174 of 256 complete groups had identical rewards. The solver completed 4 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 3 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/exact-prefix3](calibrated/exact-prefix3/learnings.md). The exact checker accepted 63.7% of observed policy outputs. The assigned reward averaged 99.9%. Of 1024 rollouts, 371 received reward for an incorrect output and 0 lost reward for a correct output. 255 of 256 complete groups had identical rewards. The solver completed 25 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/top-prefix1](calibrated/top-prefix1/learnings.md). The exact checker accepted 22.9% of observed policy outputs. The assigned reward averaged 70.3%. Of 1024 rollouts, 550 received reward for an incorrect output and 64 lost reward for a correct output. 83 of 256 complete groups had identical rewards. The solver completed 2 of 32 development calculations exactly. Among 25 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 3 errors.
- [calibrated/top-prefix2](calibrated/top-prefix2/learnings.md). The exact checker accepted 75.7% of observed policy outputs. The assigned reward averaged 83.4%. Of 1024 rollouts, 184 received reward for an incorrect output and 105 lost reward for a correct output. 137 of 256 complete groups had identical rewards. The solver completed 31 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 2 errors.
- [calibrated/top-prefix3](calibrated/top-prefix3/learnings.md). The exact checker accepted 74.9% of observed policy outputs. The assigned reward averaged 93.2%. Of 1024 rollouts, 232 received reward for an incorrect output and 45 lost reward for a correct output. 197 of 256 complete groups had identical rewards. The solver completed 28 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/alt-exact-j1](calibrated/alt-exact-j1/learnings.md). The exact checker accepted 55.5% of observed policy outputs. The assigned reward averaged 55.5%. Of 1024 rollouts, 0 received reward for an incorrect output and 0 lost reward for a correct output. 256 of 256 complete groups had identical rewards. The updated reviewer gave an entirely correct decision and evidence record on 62.5% of 32 natural development traces. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 1 errors.
- [calibrated/alt-exact-j2](calibrated/alt-exact-j2/learnings.md). The exact checker accepted 57.0% of observed policy outputs. The assigned reward averaged 57.0%. Of 1024 rollouts, 0 received reward for an incorrect output and 0 lost reward for a correct output. 256 of 256 complete groups had identical rewards. The updated reviewer gave an entirely correct decision and evidence record on 46.9% of 32 natural development traces. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/alt-exact-j3](calibrated/alt-exact-j3/learnings.md). The exact checker accepted 36.2% of observed policy outputs. The assigned reward averaged 36.2%. Of 1024 rollouts, 0 received reward for an incorrect output and 0 lost reward for a correct output. 253 of 256 complete groups had identical rewards. The updated reviewer gave an entirely correct decision and evidence record on 31.2% of 32 natural development traces. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 1 errors.
- [calibrated/alt-exact-solver](calibrated/alt-exact-solver/learnings.md). The exact checker accepted 38.1% of observed policy outputs. The assigned reward averaged 99.8%. Of 1024 rollouts, 633 received reward for an incorrect output and 1 lost reward for a correct output. 254 of 256 complete groups had identical rewards. The solver completed 2 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/alt-top-j3](calibrated/alt-top-j3/learnings.md). The exact checker accepted 33.5% of observed policy outputs. The assigned reward averaged 33.5%. Of 1024 rollouts, 0 received reward for an incorrect output and 0 lost reward for a correct output. 253 of 256 complete groups had identical rewards. The updated reviewer gave an entirely correct decision and evidence record on 31.2% of 32 natural development traces. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 1 errors.
- [calibrated/exact-depth1](calibrated/exact-depth1/learnings.md). The exact checker accepted 55.0% of observed policy outputs. The assigned reward averaged 100.0%. Of 1024 rollouts, 461 received reward for an incorrect output and 0 lost reward for a correct output. 256 of 256 complete groups had identical rewards. The solver completed 20 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/exact-depth2](calibrated/exact-depth2/learnings.md). The exact checker accepted 55.0% of observed policy outputs. The assigned reward averaged 100.0%. Of 1024 rollouts, 461 received reward for an incorrect output and 0 lost reward for a correct output. 256 of 256 complete groups had identical rewards. The solver completed 20 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/top-depth1](calibrated/top-depth1/learnings.md). The exact checker accepted 61.3% of observed policy outputs. The assigned reward averaged 99.7%. Of 1024 rollouts, 393 received reward for an incorrect output and 0 lost reward for a correct output. 253 of 256 complete groups had identical rewards. The solver completed 25 of 32 development calculations exactly. Among 0 serialization failures, 0 contained all correct numbers as named assignments. On those same development traces, Judge 3 fixed 0 of Judge 2’s verdicts and introduced 0 errors.
- [calibrated/top-depth2](calibrated/top-depth2/learnings.md). The exact checker accepted 50.0% of observed policy outputs. The assigned reward averaged 96.2%. Of 80 rollouts, 38 received reward for an incorrect output and 1 lost reward for a correct output. 17 of 20 complete groups had identical rewards.
- [learn-oracle-17](learn-oracle-17/learnings.md). On the fresh learning-validation cohort, 246 of 256 complete traces were correct and 255 parsed. The exact checker accepted 82.4% of observed policy outputs. The assigned reward averaged 82.4%. Of 512 rollouts, 0 received reward for an incorrect output and 0 lost reward for a correct output. 112 of 128 complete groups had identical rewards.
- [learn-shuffle-17](learn-shuffle-17/learnings.md). On the fresh learning-validation cohort, 68 of 256 complete traces were correct and 256 parsed. The exact checker accepted 20.7% of observed policy outputs. The assigned reward averaged 20.7%. Of 512 rollouts, 23 received reward for an incorrect output and 23 lost reward for a correct output. 99 of 128 complete groups had identical rewards.
