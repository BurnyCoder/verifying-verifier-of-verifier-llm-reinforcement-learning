"""Run-level variance diagnostics for single-seed solver comparisons.

Global context: the paired bootstrap in `learnability_analysis.paired_change` resamples problems and so describes two
fixed checkpoints. It says nothing about how far two training runs can drift apart without any difference in reward.
`report.collect()` calls `collect_variance` on the raw `rollouts.jsonl` and `metrics.jsonl` of every solver run, and
`overview.py` and `report.py` render the result. Every number comes from those files.
"""

from itertools import batched, combinations
from math import comb

from .depth_review import different_group_credit
from .storage import read_json, rows
from .tables import markdown
from .trajectory import update_windows

# Post hoc threshold, chosen after seeing the bimodal development scores (2–5/32 against 18–32/32). Exploratory only.
COLLAPSE = 5
# `training.py` leaves TrainingArguments.max_grad_norm at its default, 1.0: Trainer rescales any larger global norm.
# https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments.max_grad_norm
MAX_GRAD_NORM = 1.0


def gradient_norms(metrics):
    """Logged pre-clipping gradient norm keyed by optimizer update.

    Transformers' Trainer logs `grad_norm` (the value returned by gradient clipping, before clipping is applied) after
    each optimizer step at `state.global_step`, so the update that consumed rollout step s is logged at step s+1.
    https://github.com/huggingface/transformers/blob/main/src/transformers/trainer.py
    """
    return {int(r["step"]): r["grad_norm"] for r in metrics if r.get("grad_norm") is not None}


def matched_input_gradients(left, right, left_metrics, right_metrics):
    """Compare two same-seed runs on updates whose inputs were identical in every respect that reaches the optimizer.

    The scan stops at the first update where the sampled answers differ or the relative GRPO credit differs. Before
    that point both runs saw the same prompts, answers and centered advantages, so with deterministic kernels their
    weights, and therefore their gradient norms on non-constant groups, would be equal. A mismatch shows that the
    training computation itself is not bit-reproducible. Constant groups have zero advantage in both runs.
    """
    a, b = gradient_norms(left_metrics), gradient_norms(right_metrics)
    compared, first_answer, first_credit = [], None, None
    for update, (x, y) in enumerate(zip(batched(left, 4), batched(right, 4)), 1):
        if [r["answer"] for r in x] != [r["answer"] for r in y]:
            first_answer = update
            break
        left_rewards, right_rewards = [r["reward"] for r in x], [r["reward"] for r in y]
        if different_group_credit(left_rewards, right_rewards):
            first_credit = update
            break
        if len(set(left_rewards)) > 1:
            compared.append(dict(update=update, left=a.get(update), right=b.get(update)))
    mismatched = [c for c in compared if c["left"] != c["right"]]
    return dict(first_answer_difference=first_answer, first_credit_difference=first_credit, compared=len(compared),
                mismatched=len(mismatched), first_mismatch=mismatched[0] if mismatched else None)


def is_malformed(row):
    """`records.solver_truth` writes (0, -1, 0) for an answer that does not parse as the requested integer list."""
    return row["expected"][1] == -1


def reward_signal(rollouts, metrics):
    """How much the reward could teach: groups with mixed rewards, non-zero gradient updates, rewarded bad formats.

    With binary rewards a group whose four rewards are equal gets zero GRPO advantage, but AdamW keeps stepping on
    its momentum (Loshchilov and Hutter, https://arxiv.org/abs/1711.05101), so a handful of informative groups can
    still move every adapter weight.
    """
    groups = list(batched(rollouts, 4))
    bad = [r for r in rollouts if is_malformed(r)]
    norms = gradient_norms(metrics).values()
    return dict(groups=len(groups), samples=len(rollouts), rewarded=sum(r["reward"] for r in rollouts),
                mixed=sum(len({r["reward"] for r in g}) > 1 for g in groups),
                gradient_updates=sum(v > 0 for v in norms), clipped=sum(v > MAX_GRAD_NORM for v in norms),
                malformed=len(bad), malformed_rewarded=sum(r["reward"] for r in bad),
                quarters=[dict(first_update=first, last_update=last,
                               malformed=sum(map(is_malformed, window)),
                               malformed_rewarded=sum(r["reward"] for r in window if is_malformed(r)))
                          for first, last, window in update_windows(rollouts)])


def mcnemar_exact(gains, losses):
    """Two-sided exact McNemar test on discordant pairs: 2 * Binomial(gains + losses, 1/2).cdf(min), capped at one.

    Same statistic as statsmodels.stats.contingency_tables.mcnemar(table, exact=True).
    https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html
    """
    n = gains + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gains, losses) + 1)) / 2 ** n)


def holm(pvalues):
    """Holm (1979) step-down adjusted p-values in the input order, as statsmodels multipletests(method="holm").

    https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html
    """
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def terminal_source(run):
    """Name the verdict that became the solver's reward. Controls (exact, gated, shuffled) are grouped apart."""
    if run.reward in ("oracle", "oracle-shuffle", "hybrid", "shuffle"):
        return "control"
    if run.reward == "flat":
        return "Judge 1 vote"
    depth = {"d1": 1, "d2": 2}.get(run.reward, 3)
    return f"{'original' if run.judges[depth-1] is None else 'fitted'} Judge {depth}"


def collapse_pattern(arms, threshold=COLLAPSE):
    """Group solver arms by reward source and list which ended at or below `threshold` exact solutions.

    `arms` maps a run name to (terminal source, exact development solutions, gradient-bearing updates). Arms that
    never received a non-zero gradient cannot have learned anything and are listed separately.
    """
    pattern = {"original Judge 3": dict(arms=[], collapsed=[]), "other judge": dict(arms=[], collapsed=[]),
               "never updated": []}
    for name, (source, correct, updates) in arms.items():
        if source == "control":
            continue
        if not updates:
            pattern["never updated"].append(name)
            continue
        bucket = pattern["original Judge 3" if source == "original Judge 3" else "other judge"]
        bucket["arms"].append(name)
        if correct <= threshold:
            bucket["collapsed"].append(name)
    return pattern


def folder_signal(folder):
    """Reward signal of one finished run folder, or None when it has no training records."""
    rollouts = list(rows(folder/"rollouts.jsonl"))
    return reward_signal(rollouts, list(rows(folder/"metrics.jsonl"))) if rollouts else None


def determinism_pairs(folders):
    """Every pair of runs with at least one comparable update, with its gradient comparison.

    `folders` maps a run name to (folder, seed); only runs that share a seed are paired.
    """
    loaded = {name: (seed, list(rows(path/"rollouts.jsonl")), list(rows(path/"metrics.jsonl")))
              for name, (path, seed) in folders.items() if (path/"rollouts.jsonl").is_file()}
    pairs = []
    for (a, (sa, ra, ma)), (b, (sb, rb, mb)) in combinations(loaded.items(), 2):
        found = matched_input_gradients(ra, rb, ma, mb) if sa == sb else {"compared": 0}
        if found["compared"]:
            pairs.append(dict(left=a, right=b, seed=sa, **found))
    return pairs


def collect_variance(source, root, runs, table):
    """Same-seed gradient comparisons in both judge families, reward sources and the collapse pattern.

    `runs` maps run names to `design.Run`; `table` holds the role-labelled rows of `overview.glance_rows`.
    """
    from .online_solvers import NAMES, arm
    frozen = {name.removeprefix("new-judges/"): (root/name, read_json(root/name/"recipe.json", {}).get("run", {}).get("seed"))
              for name in NAMES}
    original = {name: (source/name, run.seed) for name, run in runs.items() if run.role == "solver"}
    sources = {("frozen", f"new-judges/{name}"): f"frozen Judge {arm('new-judges/'+name)[0]}" for name in frozen}
    sources.update((("original", name), terminal_source(run)) for name, run in runs.items() if run.role == "solver")
    arms = {r["key"]: (sources["original", r["key"]], r["correct"], r["signal"]["gradient_updates"])
            for r in table if r["family"] == "original" and ("original", r["key"]) in sources
            and r["correct"] is not None and r["signal"]}
    return dict(pairs=dict(frozen=determinism_pairs(frozen), original=determinism_pairs(original)),
                sources={f"{family}|{key}": value for (family, key), value in sources.items()},
                collapse=dict(collapse_pattern(arms), threshold=COLLAPSE))


def listing(arms):
    return ", ".join(f"`{a}`" for a in arms) or "none"


def split(bucket):
    """`collapsed: a, b; not collapsed: c` for one reward-source bucket of `collapse_pattern`."""
    kept = [a for a in bucket["arms"] if a not in bucket["collapsed"]]
    return f"collapsed: {listing(bucket['collapsed'])}; not collapsed: {listing(kept)}"


def scan_end(pair):
    """Why the matched-input comparison stopped, or that the runs stayed matched to the end of the shorter log."""
    if pair["first_answer_difference"]:
        return f"answers differ at update {pair['first_answer_difference']}"
    if pair["first_credit_difference"]:
        return f"credit differs at update {pair['first_credit_difference']}"
    return "end of log"


def variance_text(variance, table):
    """README and summary section: same-seed divergence, training signal per arm and the post hoc collapse pattern."""
    if not variance:
        return ""
    pairs = [(family, p) for family in ("frozen", "original") for p in variance["pairs"][family]]
    family_title = {"frozen": "Frozen Qwen3.5-4B", "original": "Qwen2.5-1.5B-Instruct"}
    divergence = markdown(
        ["Judges", "Runs (same seed)", "Updates with identical inputs", "Different gradient norms",
         "First different gradient norm", "Comparison ends"],
        [[family_title[family], f"`{p['left']}` · `{p['right']}`", p["compared"], p["mismatched"],
          (f"update {p['first_mismatch']['update']}: {p['first_mismatch']['left']:.5g} vs {p['first_mismatch']['right']:.5g}"
           if p["first_mismatch"] else "—"), scan_end(p)] for family, p in pairs])
    signal_rows = []
    for r in table:
        s = r["signal"]
        if not s:
            continue
        signal_rows.append([family_title[r["family"]], f"`{r['key'].removeprefix('new-judges/winner-')}`",
                            variance["sources"].get(f"{r['family']}|{r['key']}", "—"),
                            f"{s['mixed']}/{s['groups']}", f"{s['rewarded']:,}/{s['samples']:,}",
                            f"{s['malformed_rewarded']}/{s['malformed']}",
                            f"{r['correct']}/{r['n']}" if r["correct"] is not None else "Pending"])
    signal = markdown(["Judges", "Arm", "Reward source", "Groups with mixed rewards", "Rewarded samples",
                       "Malformed answers rewarded", "Exact development solutions"], signal_rows)
    c = variance["collapse"]
    j3, other = c["original Judge 3"], c["other judge"]
    logged = [r["signal"] for r in table if r["signal"]]
    updates = sum(s["groups"] for s in logged)
    moving, clipped = sum(s["gradient_updates"] for s in logged), sum(s["clipped"] for s in logged)
    return (
        "## Run-to-run variance\n\n"
        "**In plain words.** Two training runs that start from the same weights, see the same problems in the same order "
        "and receive the same rewards should end up identical. Here they do not: tiny numerical differences in the GPU "
        "computation (non-deterministic kernels, or kernel choices that depend on the process's memory layout) make "
        "otherwise identical runs drift apart, and the drift grows once the solver samples a different "
        "answer. A single run per reward rule therefore cannot tell a reward effect from this drift.\n\n"
        "**Technically.** Before two same-seed runs first sample different answers or assign different relative credit, "
        "every input to the optimizer is identical, so with deterministic kernels their logged pre-clipping gradient "
        "norms would match on every update with mixed rewards. The table lists every same-seed pair with at least one "
        "such update. No deterministic-algorithm settings were enabled ([PyTorch reproducibility]"
        "(https://docs.pytorch.org/docs/stable/notes/randomness.html)).\n\n"
        + divergence +
        "\n\nA group of four answers with equal rewards gets zero advantage, but AdamW keeps stepping on its momentum "
        "([Loshchilov and Hutter](https://arxiv.org/abs/1711.05101)), so an arm with one informative group still moves "
        "every adapter weight. Judge rewards contain no format check, so a judge can pay for a malformed answer. "
        f"Across the {len(logged)} runs below, {updates - moving:,} of {updates:,} updates had a zero gradient. "
        f"Trainer rescales the global gradient norm to at most {MAX_GRAD_NORM:g} ([`max_grad_norm` default]"
        "(https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments.max_grad_norm)); "
        f"{clipped:,} of the {moving:,} non-zero gradients exceeded it and were rescaled.\n\n"
        + signal +
        f"\n\n**Post hoc collapse pattern (exploratory).** Counting a solver as collapsed when it solved at most "
        f"{c['threshold']}/32 development problems (a threshold chosen after seeing the scores), "
        f"{len(j3['collapsed'])} of {len(j3['arms'])} runs rewarded by the original Judge 3 collapsed "
        f"({split(j3)}), against {len(other['collapsed'])} of {len(other['arms'])} runs rewarded by other judges "
        f"({split(other)}). Runs that never updated ({listing(c['never updated'])}) are excluded, and the exact, gated "
        "and shuffled controls are listed in the table above. "
        "The comparison is post hoc, uses one seed per arm and the arms also differ in their lower judges.\n\n")
