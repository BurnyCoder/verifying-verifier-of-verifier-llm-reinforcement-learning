# Running the study

Install uv, Python 3.12 and a CUDA driver compatible with the locked CUDA 13.2 wheel. In this directory run `uv sync --extra gpu`. Copy the environment example to `.env` and set `STUDY_STATE` to a disk with space for trainer snapshots. The local virtual environment is `.venv`. Model files are pinned by revision. [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/) · [PyTorch distributions](https://download.pytorch.org/whl/cu132/torch/)

- `uv run --extra gpu pytest` checks arithmetic, review semantics, problem separation, study design, and statistical pairing.
- `uv run --extra gpu study campaign` schedules all registered runs on one GPU. Rerunning the same command resumes pending work. For a public reproduction, point publication at repositories you control or run the default local campaign. The owning account uses `--publish` to release every milestone.
- `uv run --extra gpu study train --run timing` measures the disposable four-update block. `study train --run d3-17` trains the first solver with the locked budget. `study evaluate --run d3-17` scores the development replay. Final evaluation requires the campaign's completed checkpoint seal.
- `uv run study dashboard` serves the live explorer on the loopback interface. The browser refreshes its observations every 15 seconds. The public Pages explorer reads the last published milestone.
- `uv run study report` regenerates the paper, README score table, progress report, figures, per-experiment notes and website data from raw results.

The README’s depth diagnosis regrades training and development records each time the report builds. With the full local journals and saved adapters, `uv run python -m study.depth_transcripts --seed 17` also verifies each generated prompt, response and checkpoint hash. The compact verification receipts travel with the published results. [Depth diagnosis](../reports/reviews/depth-diagnosis.md)

After the final campaign completion receipt exists, the same report command regenerates `reports/reviews/final.md`. It re-executes every primary and transfer solution, checks natural and evidence-altered reviews, tests the observed training and development IDs against the reserved populations, verifies the seal, and tabulates matched gains and losses for each depth comparison. [Final review implementation](../src/study/final_review.py)

The calibrated campaign automatically runs the four additional matched-depth solvers and two fixed-answer judge-stack replays. In a calibrated environment, individual examples of the same entry points are `uv run study train --run exact-depth2` and `uv run study stack-replay --route exact`. The held-out extension requires both the original and additional checkpoint seals. [Matched-depth protocol](../reports/matched-depth-protocol.md)

Model inputs, token chunks and full outputs are printed and saved in timestamped JSONL under `logs`. Raw training and evaluation records live in `results`. Each row includes an expression identity. Training outputs include their assigned reward and independently computed complete-record label. Natural replay keeps all three reports and the three flat ballots on the identical solution. Twin interventions keep observed and expected records in both conditions.

The explorer shows every completed optimizer group for the selected run and the latest greedy development probe. Counts under each replay rule distinguish verdict agreement from whole-record evidence accuracy. Generation cost counts non-padding input and output tokens. CUDA-event durations measure elapsed device time around a batched generation call, including gaps between kernels. The pretrained judges share the pinned Qwen backbone. A frozen-adapter checksum with no input tensors means the run loaded no fitted judge adapters.

The training runner saves the adapter, optimizer, RNG and Trainer state at group boundaries. Interrupted evaluation resumes by canonical problem ID. Development uses fixed checkpoints and an inspectable split. Final evaluation runs after a digest of every checkpoint is recorded. Any post-registration change belongs in the reviews or amendments with the outcomes visible at the time.

The seal verifies prompt order and every four-completion group from the raw training observations. Final natural reviews evaluate the same base traces across judge-only arms. Evidence-transfer evaluations cross expression layout with the error in the prior review. When two arms share an identical Judge 3, the evidence cohort records its original source. [Analysis amendments](../reports/amendments.md)

The campaign writes scheduled checks to each run's `monitor.jsonl`, the terminal and `reports/progress.md`. It uses measured throughput to estimate remaining training time. Checks on ongoing final evaluations disclose only completed record counts. A worker exit wakes the supervisor immediately.

For a fresh replication after cloning a release that already contains observations, set both `STUDY_STATE=.local/replication/checkpoints` and `STUDY_RESULTS=.local/replication/results` in the local environment, then run the ordinary campaign. The report command reads the same paths. Use a distinct pair of directories for another independent replication. Omit these two overrides to regenerate the published tables from the committed observation files.

The learnability experiment runs via `uv run --extra gpu study learnability campaign`. It screens problem difficulty and prompt style on the frozen model, confirms the chosen setting, audits the three frozen judges, and trains matched exact-reward and shuffled-reward solvers. Each phase resumes from raw observations or an optimizer checkpoint. The owning account adds `--publish` to update the public repositories at every milestone. [Selection rules](../reports/learnability-preregistration.md) · [Measured learnability](../reports/learnability.md)

The default campaign retains the original frozen-judge solver, runs the learnability experiment and starts the matched matrix when its registered learning criterion is met. Its frozen decision and source digests are in `results/calibrated/profile.json`. All amended raw results, role adapters and logs are in their own `calibrated` subdirectories. The final seal covers that matrix alone. The amended benchmark uses new problem IDs, with a second cohort for judging evidence and signed harder expressions for transfer. To reproduce the entire original design independently, use `study campaign --registered-only` with a fresh pair of result and state directories. The normal `study report` detects the frozen decision and includes observations from the initial study.

## Regenerating the README, figures and animations

`uv run study report` runs on CPU and needs no GPU packages. It rewrites only the text between the `<!-- HIGHLIGHTS:START -->`/`<!-- HIGHLIGHTS:END -->` and `<!-- RESULTS:START -->`/`<!-- RESULTS:END -->` markers in `README.md`. Everything outside those markers is hand-written and contains no result numbers. Edit it directly. The report also ticks the To-do items whose completion it can read from `results/`. Running the command twice on unchanged results produces identical files.

- [`src/study/overview.py`](../src/study/overview.py) builds the Key results bullets and the role-labelled Results at a glance table. Each arm is labelled Method, Baseline, Control or Ablation in `ARMS`. Its difference from the same family's three-judge solver uses the seeded paired bootstrap of `learnability_analysis.paired_change`. An arm is called higher or lower only when the whole 95% interval lies on one side of zero.
- [`src/study/visual_summary.py`](../src/study/visual_summary.py) draws `architecture.png`, the social-media card `twitter-summary.png`, the conference poster `poster.png`, and the walkthrough `walkthrough.gif` and `walkthrough.mp4` in `docs/assets/`. The walkthrough replays the logged training group selected by the depth diagnosis. Its GRPO credits follow TRL's group-scaled advantage, (r − mean) / (sample std + 10⁻⁴). The GIF uses Matplotlib's Pillow writer and the MP4 its FFmpeg writer, with the FFmpeg binary from `imageio-ffmpeg`. A figure whose data are missing is deleted and not referenced.
- README images use absolute `raw/refs/heads/main` URLs so they also render on the Hugging Face dataset card, which `study publish` builds from `README.md`. A new figure therefore appears on GitHub and Hugging Face once it is pushed to `main`.

## Using a published adapter

The model repository stores each original adapter in `runs/RUN_ID` and each amended adapter in `runs/calibrated/RUN_ID`. Download a released directory and load its adapter on the pinned base model. The `timing` directory contains the disposable timing-policy adapter. The study runtime loads the base with the registered NF4 configuration in `src/study/backend.py`. [Released adapters](https://huggingface.co/BurnyCoder/recursive-judge-grpo-adapters/tree/main/runs) · [PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)

```sh
hf download BurnyCoder/recursive-judge-grpo-adapters --include 'runs/timing/*' --local-dir .local/release
```

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    dtype="auto",
)
policy = PeftModel.from_pretrained(base, ".local/release/runs/timing").eval()
```
## GPU-only frozen-judge experiment

Install the project's uv environment and a CUDA build of llama.cpp b12807. Set `STUDY_LLAMA_SERVER` to the path to its server executable and `STUDY_FROZEN_DIR` to a directory with room for the pinned GGUF artifacts. On Windows the release contains a server archive and a matching CUDA runtime archive. Extract both into the same directory. Check `llama-server --list-devices` for CUDA0. [Pinned release](https://github.com/ggml-org/llama.cpp/releases/tag/b12807) · [Registered weights and checksums](../src/study/frozen_models.py)

```powershell
uv sync --extra gpu
$env:STUDY_TRACK = "calibrated"
uv run study frozen-judges
uv run study report
```

The command downloads and checks each artifact, verifies full GPU placement, runs fixed-answer and evidence-twin probes, and confirms the selected judge on independent development IDs. Restart the same command after interruption. It checks prompt and configuration identity before reusing completed calls. Keep the archived calibrated base replay under `results/calibrated/base/`. Use the default local mode for independent replications. The research repository owner uses `--publish` to release every completed milestone. [Study protocol](../reports/newer-frozen-judges.md)

### Train the original solver with the confirmed frozen judges

For the separate hardware and starting-accuracy experiment run `uv run --extra gpu study solver-fit` on the idle study GPU. The optional `--candidate` runs one registered hardware configuration. [Precision and base-model protocol](../reports/solver-precision.md)

Run `uv run --extra gpu study online-solvers` in the default study track. This command verifies the confirmed judge, trains and evaluates the original pair, then runs the single-judge addendum. Completed milestones are reused. Run the same command after an interruption. For just the direct-judge arm, run `uv run --extra gpu study train --run new-judges/winner-d1` followed by `uv run --extra gpu study evaluate --run new-judges/winner-d1`. The two- and three-judge arms use `winner-d2` and `winner-d3`. Use `study dashboard` for live updates and `uv run study report` to regenerate the paper and comparisons. The public campaign adds `--publish` to release each training and development milestone. The experiment requires the CUDA llama.cpp runtime described above, the frozen confirmation receipts, calibrated profile and archived starting-solver traces. [Online solver protocol](../reports/newer-frozen-judges.md#online-solver-comparison) · [One-judge addendum](../reports/newer-frozen-judges.md#one-judge-baseline-addendum)

On Windows the device sampler records the llama.cpp process's dedicated and shared allocations and cumulative GPU engine running time. Each recorded native graph assignment is checked against CUDA0 when releasing the results. The Hugging Face dataset contains compressed server and prompt logs. These counters and the separate prompt-processing and decoding durations measure different parts of execution. [Windows GPU accounting](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/) · [Raw public archive](https://huggingface.co/datasets/BurnyCoder/recursive-judge-grpo-study)

The live dashboard’s “Inspect the latest complete training group” control displays all four solver outputs, their recursive reports and their exact and assigned rewards. Its transcript link streams both processes’ timestamped JSON records from the beginning of the selected run. The public explorer links to the compressed milestone archive. [Live dashboard](http://127.0.0.1:8765/) · [Archive](https://huggingface.co/datasets/BurnyCoder/recursive-judge-grpo-study/tree/main/logs/new-judges)

### Replications and the decoder check

Run `uv run --extra gpu study replications --publish` from the merged `main` checkout. Drop `--publish` to keep results local. It runs the 13 replications approved on 8 December 2026 in the amended order:
1. the same-seed rerun `new-judges/winner-d2-17r`;
2. for seeds 29 and 43, the frozen-judge `winner-d1`, `-d2` and `-d3` solvers, then the Qwen2.5-judge `d3`, `d2` and `flat` solvers in the calibrated track;
3. the repetition-penalty check.

The owner later capped further GPU use at one hour. The `gpu_limit` block of [`replication-plan.json`](../results/new-judges/replication-plan.json) records the cap: the campaign skips every run in `gpu_limit.not_run` (all twelve seed-29 and seed-43 runs) and decodes the checkpoints in `gpu_limit.decoder_check` in that order. Running the skipped arms later needs a dated amendment and an edit to that block. [GPU-cap amendment](../reports/amendments.md#8-december-2026--one-hour-gpu-cap-on-the-replication)

Completed milestones are reused, so run the same command after an interruption. A single run can also be trained and evaluated alone, for example `uv run --extra gpu study train --run new-judges/winner-d2-29` or, with `STUDY_TRACK=calibrated`, `uv run --extra gpu study train --run d3-29`.

`uv run --extra gpu study decoder-check --run NAME [NAME ...]` loads the base model once and decodes each listed checkpoint again on the 32 development problems with repetition penalty 1.0. Use `STUDY_TRACK=calibrated` for `base` and the Qwen2.5-judge solvers. The answers go to `development-plain.jsonl` and leave the registered files unchanged. [Amendment](../reports/amendments.md#8-december-2026--run-level-replication-and-decoder-sensitivity)

## Restoring the paused solver

The original study machine retains the paused `top-depth2` trainer directory. On a replacement machine, start from the Git revision containing the interrupted rollout and metric journals. The checkpoint manifest lists an immutable Hugging Face revision, its repository path, and the size and SHA-256 of every file. Download that directory to `$STUDY_STATE/calibrated/runs/top-depth2/trainer/`, preserving the `checkpoint-*` directory name and the `snapshot_*` subdirectories inside it. The model repository also contains the three parent adapters named in the run recipe under `runs/calibrated/`. Place each one under `$STUDY_STATE/calibrated/runs/<parent>/adapter/`. The pinned tokenizer and the study command reconstruct the tokenizer and trainer configuration. [Checkpoint manifest](../results/calibrated/top-depth2/resume-checkpoint.json) · [Run recipe](../results/calibrated/top-depth2/recipe.json) · [Published adapters](https://huggingface.co/BurnyCoder/recursive-judge-grpo-adapters/tree/main/runs/calibrated).

When resuming this arm on a later day, set `STUDY_TRACK=calibrated` and use `uv run --extra gpu study train --run top-depth2`. The command discovers the most recent complete checkpoint and replays the groups logged after it. The paused run has no final solver score. [Normal training entry point](../src/study/training.py) · [Resume regression test](../tests/test_resume.py).
