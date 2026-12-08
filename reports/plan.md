# Study plan

The current frozen-judge comparison includes a later-requested direct-judge baseline for the same original solver. Its training and evaluation use the parent experiment's fixed settings. [One-judge addendum](newer-frozen-judges.md#one-judge-baseline-addendum) · [Run inventory](run-inventory.md)

The [run inventory](run-inventory.md) records each treatment and its endpoint. The [newer frozen Qwen experiment](newer-frozen-judges.md) tests fixed responses before allocating solver-training time to a selected judge. The original matched-depth comparison has its own deferred sealed evaluation.

On 27 November the owner deferred the unfinished top-down two-judge solver, subsequent original optimization blocks and sealed evaluations. Its saved checkpoint is retained. After independent confirmation, the owner authorized two fresh solvers rewarded by frozen Qwen3.5-4B judges, followed by short GPU trials of the original solver at higher precision and a pretrained Qwen3.5 base checkpoint. [Online comparison](newer-frozen-judges.md#online-solver-comparison) · [Hardware trials](solver-precision.md)

On 8 December, after the [independent audit](reviews/independent-audit-2026-12-08.md), the owner approved 13 replication runs that measure run-to-run variance. These are seeds 29 and 43 of the one-, two- and three-judge frozen Qwen3.5-4B solvers, a same-seed rerun of the two-judge solver, and the registered seed-29 and seed-43 Qwen2.5 `d3`, `d2` and `flat` solvers. A repetition-penalty sensitivity check on the development problems follows them. Expected cost is about 8 GPU-hours. The sealed test stays closed. [Amendment](amendments.md#8-december-2026--run-level-replication-and-decoder-sensitivity)

Later on 8 December, after an operating-system restart, the owner capped further GPU use at one hour. Only the same-seed rerun and a prioritized repetition-penalty check run. The seed-29 and seed-43 replicates return to deferred. [GPU cap](amendments.md#8-december-2026--one-hour-gpu-cap-on-the-replication)

When training resumes, the interrupted arm can recover its optimizer, scheduler, random-generator state, solver adapter and frozen judge adapters from the archived checkpoint. The study retains the logged groups after the checkpoint as evidence of the interrupted attempt. The training command discards those groups from the active history before replaying them from the saved state. [Checkpoint manifest](../results/calibrated/top-depth2/resume-checkpoint.json) · [Restoring a paused run](../docs/usage.md#restoring-the-paused-solver).

Publish the literature reviews, preregistration and run matrix before inference. Publish implementation, tests, protocol paper and website before the first model call. Run the study in the [registered order](planned-runs.md). Use one organization of raw results keyed by run, phase and checkpoint. Keep the final test sealed until model recipes and checkpoints for the comparison are fixed.

Monitor runs lasting 10–30 minutes every five minutes, runs lasting over 30–60 minutes every 15 minutes, and runs over an hour every 30 minutes. Save resumable state and stream the full model I/O. Inspect only development metrics during training. After each training and evaluation milestone, regenerate figures and reports, publish changes and record the checkpoint in one Hugging Face collection.

The final release includes the dated paper, a plain-language summary, a Pages explorer, raw observations, a table of architectures and objectives, per-experiment methods and learnings, and a scientific review. All reported empirical numbers come from machine-readable observations. [Preregistration](preregistration.md) · [Literature](literature-review.md)

The [learnability amendment](learnability-preregistration.md) adds a frozen-model difficulty screen and a true-versus-shuffled exact-reward training check before scaling further comparisons. It preserves the first solver's original recipe and sealed evaluation.
