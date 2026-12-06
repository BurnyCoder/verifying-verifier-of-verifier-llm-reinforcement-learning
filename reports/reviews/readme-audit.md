# README restructuring audit

6 December 2026 · Independent check of the README rewritten to the project's README format, against the README at commit `aaaca45`.

## What changed

- The title is now "Verifying a verifier of a verifier", with the subtitle and the owner's three introductory paragraphs kept word for word. A source row links the closest prior work. The former opening paragraph and the (4 + 3) × 2 example remain verbatim under "At a glance".
- A second generated region (`<!-- HIGHLIGHTS:START/END -->`) holds Key results, the social-media card, the poster, the animated walkthrough and the architecture figure. All of them are built by `uv run study report` from `results/` ([`src/study/overview.py`](../../src/study/overview.py), [`src/study/visual_summary.py`](../../src/study/visual_summary.py)).
- The results region now opens with a role-labelled table, "Results at a glance", followed by "Concrete inputs and outputs". Every earlier section follows in its original order with its original heading. Long detail is collapsed in `<details>`: solver precision trials, the run table, the run inventory, and per-model token and time costs.
- The hand-written tail replaces "Experiment", "Reproduction" and "Milestones" with Methodology, What happens when you run it, Features, Technologies, Installation and usage, Repository layout, Run matrix, To-do and References.

## Checks and outcomes

| Check | Method | Outcome |
| --- | --- | --- |
| Nothing removed | Script comparing headings, image files, table header rows and long lines between `git show aaaca45:README.md` and the new README | All old headings remain except the four renamed ones above. All 7 old images, plus 4 new media files, are present. Every old table header is present. The remaining differences are intended: image links became absolute URLs, two text glitches were fixed, and the Experiment and Reproduction prose was absorbed into Methodology, Installation and usage, and Run matrix. The stage-order paragraph is kept verbatim under Run matrix. |
| Generated numbers | Independent script reading the raw files without the report code | Solver scores for `winner-d1/d2/d3` (18, 29, 27 of 32) and ten calibrated arms match `solutions.jsonl` / `replay.jsonl`. The frozen contrasts and intervention counts match `results/new-judges/three-depth-comparison.json`. Judge 3's reward rates on the three-judge run's training answers (88/144 = 61.1% correct, 569/880 = 64.7% wrong) match `results/calibrated/d3-17/rollouts.jsonl`. |
| Hand-written text has no result numbers | Read-through | Only design facts (e.g. three judges, seeds 17/29/43, CUDA 13.2) appear outside the generated regions. Each points to the code or protocol that defines it. |
| Design claims match code | `training.py` (reward rules, `GRPOConfig`), `backend.py` (NF4, LoRA targets), `prompts.py` (report fields), `judging.py` (flat majority), `design.py` (run manifest), `cli.py` (commands), `frozen_gpu.py` (llama.cpp build) | Consistent. `flat` uses three Judge 1 calls, the same count as the three-judge chain. `hybrid` multiplies Judge 3's verdict by the exact label. `shuffle` permutes Judge 3's rewards within each group. |
| GRPO advantage formula | Installed TRL 1.19 source: `(r − mean) / (nanstd + 1e-4)`, where `nanstd` applies Bessel's correction | `overview.group_advantages` matches. `tests/test_overview.py` pins the value for rewards [1, 1, 0, 0]. |
| References | arXiv and PMLR pages fetched on 6 December 2026 | Titles and first authors verified for Wen et al., DeepSeekMath-V2, Huang et al., Wu et al., Shao et al. (Spurious Rewards), ProcessBench and Reasoning Gym. DeepSeekMath-V2 §2.1.2 is "Introducing Meta-Verification to Review Proof Analyses", and its Eq. 3 multiplies the verifier reward by the meta-verifier score. The Wilson (1927) DOI publisher page refused automated access, so that link was not fetched. |
| Rendering targets | `tests/test_release.py` | README images use absolute `raw/refs/heads/main` URLs, which the Hugging Face dataset card also renders. A media file is referenced only if this build drew it. An empty results directory removes the card, poster and animation. |
| Idempotence | `uv run study report` twice | README.md and reports/summary.md are byte-identical across runs. |
| Pages | Local HTTP server and browser pane | The overview video loads (1280×720 MP4, with the summary card as its poster frame). The card, poster and architecture figures load. Each figure hides itself if its file is missing. |

## Statistical presentation

- "Results at a glance" compares each arm with the same family's three-judge solver on identical development problems. It uses Wilson intervals per arm and the seeded paired bootstrap of `learnability_analysis.paired_change` for differences. An arm is called higher or lower only if the whole interval excludes zero. The table states that this is single-seed, descriptive, uncorrected for multiple comparisons, and separate from the pending preregistered held-out primary.
- Key results label their evidence type. The one-judge frozen arm was registered after the two- and three-judge scores were known. The original-judge reward-rate comparison is a post hoc diagnosis. The controls are interventions on the reward.
- Bars in the card, poster and `outcomes.png` start at zero and show Wilson intervals. Colours encode role (method, baseline, control, ablation) consistently across these figures.

## Plan completeness check

A second pass checked every item of the approved restructuring plan against the repository. Gaps it found and closed:

| Plan item | Gap | Fix |
| --- | --- | --- |
| Each Key results bullet states its interval and evidence type | The controls bullet had no intervals. Several bullets did not name their evidence type. | Paired differences from Judge 3 alone, with 95% intervals, for the exact, gated and shuffled arms. Each bullet now names its evidence: single seed, reward swap on logged answers, fixed-answer replay, post hoc diagnosis, or a confirmation cohort specified before inference. |
| Collapse bullet reports late-quarter reward rates | It reported only whole-run rates on the same answers | Added the last training quarter: 15/256 exact samples in the three-judge run against 186/256 in the two-judge run, with 169 of 241 wrong samples rewarded by Judge 3. These were re-counted from `results/calibrated/*/rollouts.jsonl`. |
| Glance table labelled descriptive and post hoc | "Post hoc" was missing | Added to the table note |
| Conversion comparisons collapsed | Only the token and time lines were collapsed | The exploratory conversion comparison is collapsed in the markdown outputs. The PDF keeps plain sentences, because ReportLab would print the HTML tag. |
| Data-driven to-do items for seeds 29 and 43, alternating top-down arms and sealed held-out evaluation | Only the `top-depth2` item was added | Three items added, each ticked from `results/` by `study report`. The Qwen3.5-2B-Base item stays manual because no matched run exists yet. |
| Tests draw the card, poster, GIF and MP4 on synthetic data | The release fixture has no starting-solver replay, so these were never drawn in tests | `tests/test_overview.py` draws all five outputs from synthetic outcomes and one synthetic logged group. It checks the GIF's seven stages and that missing evidence removes everything except the architecture figure. |
| Paper text | The paper still printed "No accuracy estimate.." | Fixed |

Deviation kept on purpose: the Pages overview is static HTML in `docs/index.html`, and `docs/explorer.js` needed no change.

## Remaining limitations

- Every reported solver result is one seed on 32 development problems. Seeds 29 and 43 and the sealed held-out comparison have not run.
- Arm roles in `overview.ARMS` follow reports/planned-runs.md. Calling `hybrid` an ablation rather than a control is a labelling choice and is stated in the table.
- Mermaid renders on GitHub. A reader of the Hugging Face card may see the flowchart as source text. The architecture PNG above it carries the same information.
