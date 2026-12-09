# Independent audit, 8 December 2026

A NeurIPS-style red-team review of the whole study: the paper, README, explorer, Hugging Face cards, code, mathematics and every development result. Earlier audits were not used as evidence. Every figure quoted below was recomputed from the raw files named next to it. The README regenerates the same figures from `results/` with `uv run study report`, and the commands in [Reproducing the findings](#reproducing-the-findings) re-derive them. The held-out test stayed sealed: no `test.jsonl` exists under `results/`, and no command run during the audit evaluated a test problem.

Reviewer: Claude Code (AI agent). Branch: `audit/independent-2026-12-08`.

## Summary of the submission

An NF4 Qwen2.5-1.5B-Instruct solver with a LoRA adapter is trained with TRL GRPO on two-step integer arithmetic. Its reward is the solution verdict of the last judge in a chain of one, two or three frozen LLM judges. Each upper judge audits the report below it in a fixed numeric format, and an exact checker labels every field. Two judge families were run: the solver's own Qwen2.5-1.5B-Instruct backbone (original study, many arms) and frozen Qwen3.5-4B GGUF judges (three arms). All solver results are single-seed scores on 32 development problems. The preregistered three-seed held-out comparison has not been run.

## Strengths

- Exact ground truth for every solver step and every judge field, so judge errors and reward quality are measured, not inferred.
- Complete raw logs: every sampled answer, judge report, reward and exact label per update, plus optimizer metrics. These logs made the findings below possible.
- Good controls: exact-checker reward, checker-gated reward, within-group shuffled reward and an untrained solver.
- Deterministic analysis: every table and figure is regenerated from `results/`, and the numeric transcription audit found no discrepancy (see [Verified as correct](#verified-as-correct)).
- Preregistration, dated amendments and a sealed test set.

## Weaknesses

### F1 (critical): "a second judge helped" was not attributable to the reward

The README and paper called the frozen Qwen3.5-4B result positive: two judges 29/32 against one judge 18/32 (paired interval +15.6 to +53.1 points).

- **The reward barely differed.** On the two-judge run's own 1,024 training answers, Judge 2 changed the relative GRPO credit Judge 1 would have given in 1 of 256 groups. On the three-judge run's answers, Judge 3 changed Judge 2's in 0 of 256. Source: `results/new-judges/three-depth-comparison.json`, `interventions`.
- **Identical inputs gave different gradients.**
  - The one- and two-judge runs sampled identical answers with identical credit through update 7. Their answers first differed at update 8, and their credit never differed before that point.
  - At update 3, with identical prompts, answers and advantages, they logged gradient norms 19.375 and 18.625, and 2 of the 3 updates with mixed rewards before update 8 differ.
  - Source: `results/new-judges/winner-d{1,2}/rollouts.jsonl` and `metrics.jsonl`.
- **The same holds in the original family.** 9 of the 16 same-seed pairs with comparable updates logged different gradient norms on identical inputs (README, *Run-to-run variance*). `top-prefix1` differs from four other runs already at update 1, from identical starting weights: 2.4844 against 2.4688, one bf16 step apart.
- **Cause.** Training is not bit-reproducible. `training.py` enables no deterministic algorithms ([PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)). A single run per reward rule therefore confounds the reward with run-to-run drift.
- **Problem-level statistics do not capture this.** An exact McNemar test on the d2 against d1 development outcomes (12 gains, 1 loss) gives p = 0.0034. Both the problem bootstrap and McNemar condition on the two checkpoints, so neither measures the run-level variance shown above.
- **Fix.**
  - The bullet now reads "Not attributable to the reward rule", and the labels in `overview.py` are data-driven.
  - The generators state the cause from the matched-input gradients. They used to say the divergence was "unresolved" (`online_report.py`) or that "the logs do not identify" it (`online_trajectory.py`).
  - A new module, `src/study/run_variance.py`, renders the *Run-to-run variance* section.
  - Replication runs are planned: a same-seed rerun of `winner-d2`, frozen d1, d2 and d3 at seeds 29 and 43, and Qwen2.5 d3, d2 and flat at seeds 29 and 43.

### F2 (major): several ablation arms had almost no reward signal

With binary rewards, a group of four equal rewards has zero advantage. Counts of groups with mixed rewards (equal to the count of non-zero gradient updates in every run):

| Arm | Groups with mixed rewards | Development exact | Note |
| --- | --- | --- | --- |
| `exact-prefix3` | 1/256 | 25/32 (base 20/32) | the judges rewarded 1,023 of 1,024 samples |
| `alt-exact-solver` | 2/256 | 2/32 | continues `exact-prefix3`, not a fresh adapter |
| `top-depth1` | 3/256 | 25/32 | |
| `exact-depth1`, `exact-depth2` | 0/256 | 20/32 | never updated; identical to the starting solver |

AdamW keeps stepping on its momentum after one informative group, so these arms still changed. Their scores are not evidence about their reward rules. The glance table listed them as "higher than three judges" without this caveat. **Fix:** a mixed-groups column, a "few informative updates" annotation in the glance text, and a separate "never updated" sentence for `exact-depth1` and `exact-depth2`.

### F3 (major): outcomes are bimodal and the Judge 3 pattern is post hoc

Development scores cluster at 2–5/32 or at 18–32/32. Using a post hoc threshold of at most 5/32:

- **Original Judge 3 arms:** 3 of 5 collapsed (`d3-17`, `exact-prefix2`, `top-prefix1`).
- **Other learning-capable judge arms:** 1 of 7 collapsed (`alt-exact-solver`).

This is suggestive of a Judge 3 effect, but the threshold was chosen after seeing the scores, each arm has one seed, and the arms also differ in their lower judges. **Fix:** the pattern is reported once, labelled exploratory, in *Run-to-run variance*.

### F4 (moderate): statistics

- **Before the audit.** The only between-arm test was a percentile paired bootstrap on 32 problems with no multiplicity control.
- **Added.** An exact two-sided McNemar test (binomial on the discordant problems, matching `statsmodels.stats.contingency_tables.mcnemar(exact=True)`) with Holm (1979) step-down adjustment within each judge family. It appears in the glance table of the README and the paper.
- **Qwen2.5 family, against d3-17.** All contrasts stay significant after Holm except `shuffle-17` (p = 0.625), `exact-prefix2`, `top-prefix1` and `alt-exact-solver` (each 1.0).
- **Frozen family, three minus two.** p = 0.50.
- **Scope of both tests.** Like the bootstrap, McNemar conditions on the checkpoints (see F1).

### F5 (moderate): wording and over-claims

- **"Collapsed training" and "the judge reward limits it".** These causal phrasings rested on one seed. Rewritten as an association, with the collapse pattern and the variance caveat.
- **"Approved every answer".** True only for the fitted exact-label stack. `exact-j3` alone approved 20 of 32. Now qualified.
- **"Every result … 32 problems".** This ignored the 64-pair evidence audit and the 1,024-answer training figures. Corrected in "Still open".
- **The heading "Could a code bug or a training seed explain it?"** Only code bugs were ruled out. Renamed to "Could a code bug explain it?", with an explicit seed caveat.
- **Unlabelled solver-output table.** The "What each solver wrote" table did not say it shows the frozen Qwen3.5-4B solvers. Now labelled.
- **"Same initialization for every arm".** False for `alt-exact-solver`, which starts from `exact-prefix3`. Corrected in the README, poster and paper.
- **Solver-fit trials.** The NF4 and BF16 trials had rewards [1, 1, 1, 1] and gradient norm 0, so they show only that an update fits in memory. Now stated.

### F6 (moderate): method descriptions

- **The clip never acted.** With `num_iterations=1`, TRL 1.19 sets the old log-probabilities to the detached current ones (`trl/trainer/grpo_trainer.py`, lines 3234–3240 of the installed 1.19.0). The ratio is therefore exactly 1 and ε = 0.2 never binds. The README and paper had described a "clipped surrogate".
- **The loss type was undisclosed.** `loss_type="grpo"` is not TRL 1.19's default (`"dapo"`), and TRL's own docstring and [Liu et al. (Dr. GRPO)](https://arxiv.org/abs/2503.20783) flag its length bias.
- **The shuffle control is an adaptation.** [Spurious Rewards](https://arxiv.org/abs/2506.10947) draws independent Bernoulli(γ) rewards (§2.2), not a within-group permutation. Its §4 attributes random-reward gains to clipping bias, which cannot act when the ratio is 1, as here. The shuffle is now described as adapted from that control.
- **Wen et al. was described incompletely.** The main evidence is human–human and human–AI; the AI–AI part uses reward models with best-of-N and finds limited AI self-critique.
- **The novelty claim was too broad.** [DeepSeekMath-V2 §2.2.2](https://arxiv.org/html/2511.22570v1) already puts a meta-verifier score into the generator's online reward (Eqs. 5–6). [OmniVerifier-M1](https://arxiv.org/abs/2605.28805), [MPO](https://arxiv.org/abs/2504.20157), [RaRE](https://arxiv.org/abs/2610.21179), [Optimistic Verifiers Get Hacked](https://arxiv.org/abs/2611.21538) and [AdvancedMathBench](https://arxiv.org/abs/2607.11849) were missing from the literature review. The claim is narrowed to a third-level terminal verdict as the online GRPO reward with every field checked by a program.
- **Citation details.**
  - The RLLM entry now carries its title and authors.
  - The `solver-precision.md` link now points at Qwen2.5 §4, covering §4.2 and §4.3, instead of §4.2 only.

### F7 (minor): paper, to-do list and cards

- **Paper.**
  - Lacked the affiliation and email.
  - Called fresh validation problems "held-out development".
  - Described the population as two to four operations; the amended family has two.
  - Claimed "other model families" and "seed-specific estimates" that the study does not have.
  - Had no role-labelled evaluation table and no figure caption.
  - Credited only Codex in the AI statement.
  - All fixed. The paper now renders the generated key results, glance table and variance section from the same code as the README.
- **To-do list.** The first two items could never tick: item 1's rule checked the whole registered matrix, including seeds 29 and 43, and item 2 waited on sealed held-out evaluations. The labels and rules now match.
- **`progress.md`.** Hard-coded time targets removed.
- **Rounding.** −6.25 was printed as −6.2 on the card and poster (round-half-even at one decimal) and as −6.25 in the README. Differences now use two decimals everywhere.
- **Hugging Face dataset card.** Repository-relative links resolved against the Hub repo root and returned 404. `publish.absolute_links` now rewrites them to GitHub, with a test.

### F8 (code review)

- **Decoder mismatch, undisclosed until now.**
  - `Backend.generate` never set `repetition_penalty`, so evaluations, Qwen2.5 judge calls and flat votes inherited 1.1 from the pinned `generation_config.json`. TRL rollouts use 1.0.
  - Arms stay matched, but the scored decoder differs from the trained sampler.
  - **Fix:** the penalty is now an explicit, tested argument (default 1.1, unchanged behaviour) and is disclosed. A penalty-1.0 re-evaluation is planned, to be written to separate files.
- **Development cohort reuse.** All 32 development problems were among the 48 used by the confirmation gate that accepted the arithmetic population, and the judge audit used the first 16 of them. **Disclosed** in the README, the paper and `planned-runs.md`.
- **Format exploitation (reward hacking).**
  - Judge rewards have no format gate.
  - In `top-prefix1` the judges rewarded 321 of 453 malformed answers. Malformed answers per training quarter rose from 17 to 109, 148 and 179.
  - In `d3-17` the judges rewarded 49 of 93.
  - **Reported** per arm in *Run-to-run variance* and in Key results. A gate was not added, because it would change the registered reward.
- **Gradient-norm clipping.** Trainer clips the global norm at 1.0 by default. My first draft of this review said it clipped every update. That was wrong. Across the 21 runs in the variance table, 3,747 of 5,140 updates had zero gradient and 901 of the 1,393 non-zero gradients exceeded 1.0. **Disclosed** with these generated counts.
- **Role labels assigned post hoc.** The method, baseline, control and ablation labels in `overview.py` are not in `planned-runs.md`, although an older comment claimed they were. **Fixed:** the comment is corrected and a dated note added.
- **Verdict agreement.** A malformed judge report counts as a rejection, so on an incorrect trace it scores as agreement. This matches the reward semantics, and malformed counts are printed beside agreement. Not changed.
- **llama-server binary not hashed.** The build tag b12807 is pinned. Hashing the binary is part of the replication amendment.

## Verified as correct

- Every count, Wilson interval and paired bootstrap interval in the README and paper matches the raw records.
- **TRL advantage.** (r − mean)/(std + 1e-4) with the sample standard deviation and `scale_rewards="group"`; one prompt × four completions per update; `trainer_state` passed to the reward function.
- **Reward semantics and parsers.** Consistent across training, evaluation and the regrader. Hybrid, flat and oracle rules are as described. The shuffle preserves reward counts in 256 of 256 groups.
- **Data.**
  - Splits are disjoint by canonical key, with no exemplar overlap.
  - The test split is never read.
  - Final checkpoints are used.
  - 48 new tokens suffice for the answers.
- **Pins and references.** Model repositories and revisions, GGUF hashes and llama.cpp b12807 are as stated. Every reference in the paper resolves to the cited work.
- **Resume logic** and the strict Higher/Lower rule. No result is hard-coded.

## Questions for the authors

1. Do the replications at seeds 29 and 43, and the same-seed rerun, reproduce the frozen 18/29/27 pattern, or scatter it?
2. Does the Judge 3 collapse pattern hold across seeds, and does it survive a format gate?
3. How much do development scores move under the training decoder (repetition penalty 1.0)?
4. Would `full_determinism` make same-seed runs bit-identical on this GPU, and at what speed cost?

## Scores

| Criterion | Score | Reason |
| --- | --- | --- |
| Soundness | 2 / 4 (fair) | Careful instrumentation, but every solver claim is single-seed on 32 reused development problems, and run-level variance is comparable to the effects. |
| Presentation | 3 / 4 (good) | After the fixes, claims carry their evidence type and denominators. |
| Contribution | 2 / 4 (fair) | A narrow but real combination: third-level terminal verdicts as GRPO rewards, with exact field-level audits. The negative findings (variance, format exploitation, the uninformative fitted stack) are useful. |
| Overall | 4 / 10 (borderline reject for a main track) | Reasonable as a workshop paper or preprint once the replications are in; the registered held-out primary is still missing. |
| Confidence | 4 / 5 | |

## Changes made in this audit

- Commit `395c772`: `run_variance.py` (matched-input gradients, reward signal, McNemar/Holm, collapse pattern), the glance-table columns, the explicit repetition penalty, and tests.
- Commit `a477124`: corrected generated claims, the gradient-based cause of divergence, method disclosures, and the paper (affiliation, key results, glance and variance sections, caption, limitations, AI statement). Also the run-variance takeaway on the visuals, two-decimal differences, absolute Hub links, the to-do rules and the solver-fit note.
- Commit `04226a1`: README method text, narrowed novelty, related work, references, the Spurious Rewards wording, the `planned-runs.md` note and the Qwen2.5 anchor.

## Remaining limitations

- Same-seed non-determinism is measured, not removed. The replications keep the original recipe so that they are true replicates.
- Judge rewards still have no format gate, because the registered reward rules are unchanged.
- The preregistered held-out comparison has not run.
- Both judge families are Qwen models.

## Addendum, later on 8 December 2026: the replication under a one-hour GPU cap

The replication was registered in [amendments.md](../amendments.md#8-december-2026--run-level-replication-and-decoder-sensitivity) before any of its runs started. The owner then capped further GPU use at one hour ([amendment](../amendments.md#8-december-2026--one-hour-gpu-cap-on-the-replication)). About 39 minutes were used: the same-seed rerun and one decoder-check pass. All twelve seed-29 and seed-43 runs were not run, so questions 1 and 2 above remain open. Every number below is in [`results/new-judges/winner-d2-17r/`](../../results/new-judges/winner-d2-17r/) and the `development-plain.json` files, and is regenerated into the README's "Run-level replication" section by `study report`.

**Same-seed rerun (answers question 1 in part).**
- `winner-d2-17r` repeated the frozen two-judge recipe with seed 17.
- It started from the same initial LoRA state as `winner-d2` (SHA-256 `ab387807…` for both; the training code refuses a mismatch).
- An operating-system restart interrupted it, and it resumed from its update-104 checkpoint.
- Its sampled answers first differed at update 5.
- Before that point, update 3 logged gradient norms of 18.625 and 17.75 on identical inputs.
- It solved 32/32 development problems against 29/32 for `winner-d2`.
- On its own 1,024 training answers (256 groups), Judge 2 changed the relative credit Judge 1 alone would have given in 0 groups. It therefore optimized effectively the one-judge reward, and still solved 14 more problems than the one-judge run `winner-d1` (18/32).
- This strengthens F1. Under essentially the same reward, outcomes ranged from 18 to 32 of 32. Run-to-run variance alone can therefore produce gaps as large as the 11-problem gap between `winner-d1` and `winner-d2`. The resume is a confound for the 29-versus-32 difference, but not for the 18-versus-32 one: `winner-d1` did not resume either.

**Decoder sensitivity (answers question 3).**
- Twelve headline checkpoints were decoded greedily at repetition penalty 1.0, the training decoder, in the pre-specified priority order.
- Counts changed by −1 to +3 problems. The largest change was `alt-exact-solver`, 2 → 5.
- Only `exact-prefix2` changed collapse class (4 → 6 against the threshold of 5 or fewer).
- Under the training decoder, the post hoc Judge 3 collapse count (F3) would be 2 of 5 rather than 3 of 5. That pattern therefore depends on a threshold that one decoder change moves. It should stay labelled exploratory, as it is.

**Not run under the cap.** The within-arm spread, the same-sign rule, the sign and permutation tests, and the new-seed collapse check all lack data. The README and the paper say so rather than showing empty tables.

**Updated scores.** Soundness stays at 2 / 4: the rerun makes the variance diagnosis more concrete but does not add seeds. Overall stays at 4 / 10, and confidence at 4 / 5.

**Changes in this addendum.**
- `replication.py` produces the replication section, the rerun credit audit and the decoder table.
- The paper's limitations sentence now reports the rerun and the decoder range from the result files.
- The two replication items on the to-do list are reworded to match what was run.

**Plan-completion check, 9 December 2026.** A pass over every item of the audit plan found three gaps, now closed without GPU use:
- The Pages explorer showed the frozen one-, two- and three-judge contrasts with no run-variance caveat (F1). It also had no view of the role-labelled table, the training signal (F2), the same-seed gradient comparisons or the replication. A new "Baselines, controls and run-to-run variance" section renders them from `study.json`, and the frozen-judge paragraph now cites the rerun.
- The explorer rounded exact ties upward with `toFixed`. "Three minus one" therefore read 28.13 where the README reads +28.12 (F7). It now rounds half to even, as Python's `format` does.
- `reports/experiments/` had no record of the rerun. `study report` now writes `reports/experiments/replication/` and links it from the experiment index.

## Reproducing the findings

```sh
uv run study report        # regenerates every number above into README.md, reports/ and the paper
uv run python -c "from pathlib import Path; from study.online_report import same_input_gradients as g; print(g(Path('results'), 'new-judges/winner-d1', 'new-judges/winner-d2'))"
uv run python -c "from study.run_variance import mcnemar_exact; print(mcnemar_exact(12, 1))"
uv run python -c "from pathlib import Path; from study.run_variance import folder_signal as f; s = f(Path('results/calibrated/top-prefix1')); print(s['malformed_rewarded'], s['malformed'], [q['malformed'] for q in s['quarters']])"
uv run pytest tests/test_run_variance.py tests/test_overview.py tests/test_publish_links.py
```
