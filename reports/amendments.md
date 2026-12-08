# Dated analysis amendments

## 26 November 2026 · secondary output-format diagnostic

While inspecting the first frozen-solver development replay we observed a correct calculation written with a named assignment on each line. Other responses copied the step names. This motivated a post-hoc development diagnostic. The same diagnostic was specified before any held-out evaluation.

Count otherwise malformed solver responses that give exactly one integer assignment per line, with the original step IDs in order, and all values correct. Reject extra prose, missing steps, repeated IDs and expressions on the right-hand side. Publish the count alongside the strict parse rate and the sample size. The registered reward, primary endpoint, checkpoint choices and held-out decision rule retain their original definitions. The supplemental count describes recoverable serialization errors and cannot establish general mathematical ability.

## 26 November 2026 · presentation of secondary contrasts

After examining the frozen development replay and disposable timing run, and before any final evaluation, we specified an additional natural-review replay for the base and first three-judge solver on the first 128 IDs of the sealed test set. Reuse the solver responses from the primary evaluation. Judge-only arms use the same frozen base traces. Compare fixes and harms on identical traces, and show each false-accept and false-reject count with its actual population at risk. Count malformed flat-panel ballots over individual calls. This replay is descriptive and overlaps the main held-out problem sample.

Report seed-specific paired problem intervals and the secondary three-judge versus flat-vote contrast with the same resampled IDs as the primary. Only the registered three-judge versus two-judge solver contrast receives a practical-threshold decision. The trial fixes the unit of resampling at an arithmetic problem. Descriptive single-arm proportion plots use Wilson score intervals. [Paired percentile bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) · [Wilson](https://doi.org/10.1080/01621459.1927.10502953)

Before any transfer evaluation, an invariant test on development fixtures showed that simple negation preserved absolute magnitude. The transfer implementation now reverses the sign and adds three to the absolute magnitude. Zero maps to minus three and is an explicit exception to sign reversal. For the same fixed problem IDs, cross the familiar and novel error with familiar and reserved layouts. These descriptive controls separate the two shifts. Method-level evidence results with the identical frozen Judge 3, input cohort and greedy decoder reuse a single observation set and name its source.

The field-level breakdown counts syntactically complete reports, correct solver bits, correct audit bits and altered reviews correctly rejected with the exact field and replacement. All reports remain in their corresponding denominator, including malformed output. These counts describe the registered whole-pair failures after inspection of the frozen development examples. They leave the whole-pair success criterion intact.

## 27 November 2026 · exploratory diagnosis of the solver depth gap

The seed-17 solver development results prompted a question about whether the third judge had directly changed the verdict on many already-written answers. Before subsequent solver seeds or held-out evaluations, we specified repeating the same diagnostic for each available matched depth-two and depth-three seed. Regrade saved responses by executing their numbered arithmetic and compare each reconstructed reward with the trainer’s group mean. Count verdict changes on identical three-judge solver responses, within-question preferences when completions differ in correctness, and groups whose normalized advantages would change if rewarded at depth two. Classify arithmetic errors by whether the second operation correctly follows the solver’s own incorrect intermediate number. Compare first and last training quarters descriptively. These measurements condition on the sampled trajectories. [Diagnostic implementation](../src/study/depth_review.py) · [TRL advantages](https://huggingface.co/docs/trl/grpo_trainer#computing-the-advantage)
## Recovery of the first solver's development replay

A mathematical minus sign interrupted the Windows redirected terminal while a replay batch was generating. The original prompt and partial output are present in its UTF-8 journal. The restarted evaluation reuses completed problem IDs, the same checkpoint, batch ordering and seeds. Terminal output now uses UTF-8 as well. Reported generation cost includes every completed call across attempts, including repeated work. Each unfinished batch is counted separately because its complete time and output-token count are unavailable. [Recovery tests](../tests/test_storage.py) · [Evaluation implementation](../src/study/evaluate.py)

## 8 December 2026 · run-level replication and decoder sensitivity

Written and published before any of the runs below started. The held-out test stays sealed. The registered primary contrast, its practical threshold and the checkpoints already recorded do not change.

**Why.** The [independent audit](reviews/independent-audit-2026-12-08.md) found that solvers trained with the same seed and recipe logged different gradient norms on identical inputs (9 of 16 same-seed pairs). It also found that development outcomes split into collapsed runs (2–5 of 32) and learning runs (18–32 of 32). Every interval reported so far resamples problems for one trained checkpoint per arm. None measures how much a second training run of the same arm would differ. On 8 December 2026 the owner approved the replications below, which un-defer the registered seeds 29 and 43.

**Runs.** Each run copies its parent arm's recipe exactly, including the frozen judge, the 256 updates of one problem with four sampled answers, the optimizer, the decoder and the repetition penalty of 1.1 in Qwen2.5 judge calls. Only the seed or the results folder differs.

| Family | Runs | Parent |
| --- | --- | --- |
| Frozen Qwen3.5-4B judges | `new-judges/winner-d1-29`, `winner-d2-29`, `winner-d3-29`, `winner-d1-43`, `winner-d2-43`, `winner-d3-43` | `new-judges/winner-d1`, `winner-d2`, `winner-d3` (seed 17) |
| Frozen Qwen3.5-4B judges, same seed | `new-judges/winner-d2-17r` | `new-judges/winner-d2`; the run must start from the same initial adapter digest |
| Qwen2.5-1.5B judges (calibrated track) | `d3-29`, `d2-29`, `flat-29`, `d3-43`, `d2-43`, `flat-43`, as already listed in the [run matrix](planned-runs.md) | `d3-17`, `d2-17`, `flat-17` |

A seed sets the LoRA initialization (`torch.manual_seed` before the adapter is created), the order of the fixed 256 training problems ([TRL `RepeatSampler`](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/grpo_trainer.py) shuffles with `GRPOConfig.seed`), rollout sampling and the seeded reward streams. The training problems themselves and the 32 development problems are the same for every seed.

**Order.** The same-seed rerun goes first. Next comes the seed-29 block (frozen d1, d2 and d3, then Qwen2.5 d3, d2 and flat), then the seed-43 block in the same order, then the decoder check. If compute runs out, complete seed blocks remain.

**Outcome.** The development exact count is the number of the 32 calibrated development problems on which one greedy response gets every step exactly right, decoded as registered (repetition penalty 1.1). It is descriptive. It does not replace the registered held-out primary.

**Pre-specified analyses.** All of these are descriptive. No run-level result is declared significant.

1. **Same-seed rerun.** Compare `winner-d2-17r` with `winner-d2` on the first update where sampled answers differ, the first update where credit differs, gradient-norm mismatches on identical inputs, and the development counts. The audit predicts the two runs drift apart before update 256. The prediction fails if the rerun reproduces every sampled answer and every logged gradient norm of `winner-d2`; the audit's non-determinism finding would then be withdrawn. The rerun is reported on its own and is not pooled into the seed comparisons.
2. **Spread within an arm.** For seeds 17, 29 and 43: each count, the minimum, maximum and mean.
3. **Contrasts between arms per seed.** Frozen judges: d2 − d1 and d3 − d2. Qwen2.5 judges: d3 − d2 and d3 − flat.
   - A direction is called replicated only if the per-seed difference has the same sign at all three seeds.
   - Report the mean difference next to the spread within each arm.
   - With three seeds, a two-sided exact sign test cannot fall below p = 0.25, and an exact permutation test of three runs against three cannot fall below a two-sided p = 0.10. Both are reported, but neither can reach 0.05.
4. **Collapse.** A run counts as collapsed when its development count is 5 of 32 or fewer. The audit set this threshold after seeing the seed-17 runs; it is now fixed before any new outcome. The audit's post hoc pattern predicts that Qwen2.5 d3 runs, whose terminal judge is the original Judge 3, collapse more often than d2 and flat runs. Runs at the new seeds are reported apart from the seed-17 runs that suggested the pattern.
5. **Training signal and format.** Mixed-reward groups, non-zero gradient updates, malformed samples and malformed samples that were rewarded, for each run.

**Decoder sensitivity check.** The registered greedy evaluations inherited a repetition penalty of 1.1 from the pinned Qwen2.5 generation config. GRPO rollouts used 1.0. After the replications, each solver checkpoint evaluated on the 32 calibrated development problems is decoded greedily again with repetition penalty 1.0 and graded exactly. That covers the calibrated base, every finished calibrated solver arm, every frozen-judge solver and every new replicate. The output goes to `development-plain.jsonl` and `development-plain.json` beside the registered files, which stay unchanged. The two decoders are reported side by side, together with the number of runs whose collapse class changes. The registered metric is not replaced. The original-track `d3-17` and the learnability pilots are excluded because they use a different problem family and development population.

**Provenance.** Each new frozen-judge attempt records the SHA-256 of the llama-server binary in its `placement.json`. [Machine-readable plan](../results/new-judges/replication-plan.json)

## 8 December 2026 · one-hour GPU cap on the replication

Written while the same-seed rerun was still training and before any replication run had a development result. An operating-system restart stopped the rerun after 104 of 256 updates. Its folder kept the saved checkpoint and the logged groups. The campaign restarted on its own once the GPU was free. The owner then capped further GPU use at one hour in total, to be spent only where it is really needed to double-check the audit. What follows replaces the run list of the amendment above. The analyses keep their pre-specified definitions.

- **Kept:** the same-seed rerun `new-judges/winner-d2-17r`. It resumes from its update-104 checkpoint, which restores the optimizer, scheduler and random-generator state. It is the only run that tests directly whether the frozen two-judge outcome of 29 of 32 recurs under an identical recipe. The seed-17 originals ran without a resume, so the resume is an additional difference between the rerun and `winner-d2`. The first divergence it records happens before the resume.
- **Not run:** all twelve seed-29 and seed-43 runs, both frozen-judge and Qwen2.5-judge. Pre-specified analyses 2 and 3 (spread within an arm and contrasts per seed) and the new-seed part of analysis 4 therefore have no data. They are reported as not run. The registered Qwen2.5 seeds 29 and 43 return to deferred.
- **Decoder check:** limited to the checkpoints behind the headline comparisons and the collapse pattern. They are decoded in this priority order until the hour is used up; any not reached are reported as not run:
  1. calibrated `base`, `d3-17` and `d2-17`;
  2. frozen-judge `winner-d1`, `winner-d2`, `winner-d3` and `winner-d2-17r`;
  3. calibrated `flat-17`, `exact-prefix2`, `top-prefix1`, `alt-exact-solver` and `oracle-17`.
- **Disclosure:** before this cap, the audit author looked at the rerun's first 104 logged updates. Its answers first differed from `winner-d2` at update 5. At update 3, with identical inputs, the logged gradient norm was 18.625 for `winner-d2` and 17.75 for the rerun. The rerun's development result was not known.

GPU time is counted from the restart of the campaign at 14:38 UTC on 8 December. [Machine-readable cap](../results/new-judges/replication-plan.json)
