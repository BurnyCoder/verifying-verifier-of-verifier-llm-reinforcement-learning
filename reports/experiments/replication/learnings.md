# Learnings from the same-seed rerun

`winner-d2-17r` started from the same initial adapter as `winner-d2` (SHA-256 of the LoRA state). An operating-system restart interrupted it; it resumed from its update-104 checkpoint, which restores the optimizer, scheduler and random-generator state. `winner-d2` ran without a resume. Its sampled answers first differed at update 5. Before that point, 1 of 2 updates with mixed rewards logged a different gradient norm on identical inputs. On the rerun's own training answers, Judge 2 changed the relative credit Judge 1 alone would have given in 0 of 256 groups. Development: 32 of 32 against 29 of 32 for `winner-d2`.

Because Judge 2 changed Judge 1's credit in 0 of 256 groups, the rerun optimized essentially the one-judge reward. It still solved 14 more problems than the one-judge run `winner-d1` (18/32). Under effectively the same reward, development outcomes ranged from 18 to 32 of 32, so a gap between two single runs, such as the 11-problem gap between `winner-d2` and `winner-d1`, can arise from run-to-run variance alone.

[Full record](experiment.md) · [Amendments](../../amendments.md) · [Independent audit](../../reviews/independent-audit-2026-12-08.md)
