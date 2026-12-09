"""Run-level replication of the depth contrasts and the decoder sensitivity check (amendment of 8 December 2026).

Global context: every earlier interval resampled problems for one trained checkpoint per arm. This module reads the
seed replicates and the same-seed rerun approved in reports/amendments.md, and computes only the analyses that
amendment fixed before any replicate ran: per-arm spread, per-seed contrasts with a same-sign rule, two exact
run-level tests that cannot reach 0.05 with three seeds, the rerun's drift, collapse at the new seeds and the
repetition-penalty check. `report.collect()` calls `collect_replication`; README and summary render `replication_text`.
"""

from itertools import combinations
from math import comb

from .online_evidence import audit_intervention
from .online_report import exact_scores, same_input_gradients
from .run_variance import COLLAPSE
from .storage import read_json, rows
from .tables import markdown

SEEDS = (17, 29, 43)
NEW_SEEDS = SEEDS[1:]
RERUN, RERUN_PARENT = "new-judges/winner-d2-17r", "new-judges/winner-d2"
FAMILIES = {
    "frozen": dict(label="Frozen Qwen3.5-4B judges", arms=("d1", "d2", "d3"), contrasts=(("d2", "d1"), ("d3", "d2"))),
    "original": dict(label="Qwen2.5-1.5B judges", arms=("d3", "d2", "flat"), contrasts=(("d3", "d2"), ("d3", "flat"))),
}


def run_name(family, arm, seed):
    """Results folder of one arm and seed, relative to the original results root."""
    if family == "frozen":
        return f"new-judges/winner-{arm}" + ("" if seed == 17 else f"-{seed}")
    return f"calibrated/{arm}-{seed}"


def registered_file(name):
    """The registered greedy development answers: frozen-judge solvers keep them apart from the judge replay."""
    return "solutions.jsonl" if name.startswith("new-judges/") else "replay.jsonl"


def development_count(folder, filename, keys):
    """Exact count re-graded from one development file, or None until that milestone exists."""
    if not (folder/filename).is_file() or not (folder/("development.json" if filename != "development-plain.jsonl"
                                                       else "development-plain.json")).is_file():
        return None
    return sum(exact_scores(folder/filename, keys).values())


def sign_test(differences):
    """Two-sided exact sign test on the non-zero per-seed differences; ties are dropped (Dixon and Mood, 1946).

    Same value as scipy.stats.binomtest(k, n, 0.5).pvalue for k positive signs out of n.
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
    """
    signs = [d > 0 for d in differences if d]
    n, k = len(signs), sum(signs)
    if not n:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)


def permutation_test(left, right):
    """Exact two-sided permutation test of the difference in mean count over every split of the pooled runs.

    Enumerates all C(len(left)+len(right), len(left)) relabellings, as scipy.stats.permutation_test with
    permutation_type="independent" does when that number is small.
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
    """
    pooled, size = [*left, *right], len(left)
    observed = abs(sum(left)/size - sum(right)/len(right))
    splits = list(combinations(range(len(pooled)), size))
    extreme = 0
    for chosen in splits:
        a = [pooled[i] for i in chosen]
        b = [pooled[i] for i in range(len(pooled)) if i not in chosen]
        extreme += abs(sum(a)/len(a) - sum(b)/len(b)) >= observed - 1e-12
    return extreme / len(splits)


def contrast(counts, upper, lower):
    """Per-seed difference upper − lower, and the pre-specified summaries once every seed has both runs."""
    per_seed = {s: counts[upper][s] - counts[lower][s] for s in SEEDS
                if counts[upper][s] is not None and counts[lower][s] is not None}
    row = dict(upper=upper, lower=lower, per_seed=per_seed, complete=len(per_seed) == len(SEEDS))
    if row["complete"]:
        values = list(per_seed.values())
        row.update(mean=sum(values)/len(values), same_sign=all(v > 0 for v in values) or all(v < 0 for v in values),
                   sign_p=sign_test(values),
                   permutation_p=permutation_test([counts[upper][s] for s in SEEDS], [counts[lower][s] for s in SEEDS]))
    return row


def decodable(root):
    """Every trained solver checkpoint evaluated on the 32 calibrated development problems, as results paths."""
    from .design import matched_runs, matrix
    from .online_solvers import NAMES
    profile = read_json(root/"calibrated/profile.json")
    calibrated = [r.name for r in [*matrix(profile), *matched_runs(profile)] if r.role == "solver"]
    return ["calibrated/base", *(f"calibrated/{n}" for n in calibrated if (root/"calibrated"/n/"trained.json").is_file()),
            *(n for n in NAMES if (root/n/"trained.json").is_file())]


def gpu_limit(root):
    """Runs and decoder checks left out under the owner's one-hour GPU cap (second amendment of 8 December 2026)."""
    return read_json(root/"new-judges/replication-plan.json", {}).get("gpu_limit", {})


def collect_replication(root, keys):
    """Counts, contrasts, rerun drift, new-seed collapse and decoder rows from the raw development files."""
    counts = {family: {arm: {seed: development_count(root/run_name(family, arm, seed),
                                                     registered_file(run_name(family, arm, seed)), keys)
                             for seed in SEEDS} for arm in spec["arms"]}
              for family, spec in FAMILIES.items()}
    rerun = None
    if (root/RERUN/"rollouts.jsonl").is_file():
        rerun = dict(same_input_gradients(root, RERUN_PARENT, RERUN),
                     parent=development_count(root/RERUN_PARENT, "solutions.jsonl", keys),
                     correct=development_count(root/RERUN, "solutions.jsonl", keys),
                     initial=[read_json(root/n/"recipe.json", {}).get("initial_adapter_sha256") for n in (RERUN_PARENT, RERUN)],
                     resumed=read_json(root/RERUN/"trained.json", {}).get("resumed_at"),
                     # Would Judge 1 alone have given the same relative GRPO credit on the rerun's own answers?
                     credit=audit_intervention(rows(root/RERUN/"rollouts.jsonl"), 1, 2))
    decoder = []
    for folder in sorted({p.parent for p in root.rglob("development-plain.json")}):
        name = folder.relative_to(root).as_posix()
        decoder.append(dict(name=name, registered=development_count(folder, registered_file(name), keys),
                            plain=development_count(folder, "development-plain.jsonl", keys)))
    return dict(counts=counts, n=len(keys), rerun=rerun, decoder=decoder, skipped=gpu_limit(root).get("not_run", []),
                decoder_planned=gpu_limit(root).get("decoder_check", []),
                contrasts={family: [contrast(counts[family], *pair) for pair in spec["contrasts"]]
                           for family, spec in FAMILIES.items()})


def completed(data):
    """(runs with a development result, runs still scheduled) out of the 13 replication runs."""
    done = sum(v is not None for f in data["counts"].values() for a in f.values() for s, v in a.items() if s in NEW_SEEDS)
    return done + ((data["rerun"] or {}).get("correct") is not None), 13 - len(data["skipped"])


def cell(value, skipped=False):
    """A count, or why it is missing: left out under the GPU cap, or not finished yet."""
    return "not run" if value is None and skipped else "pending" if value is None else str(value)


def spread_rows(counts, skipped):
    rows = []
    for family, spec in FAMILIES.items():
        for arm in spec["arms"]:
            values = [counts[family][arm][s] for s in SEEDS]
            left_out = [run_name(family, arm, s) in skipped for s in SEEDS]
            done = [v for v in values if v is not None]
            summary = (f"{sum(done)/len(done):.1f} ({min(done)}–{max(done)})" if len(done) == len(SEEDS)
                       else cell(None, any(left_out)))
            collapsed = [str(s) for s, v in zip(SEEDS, values) if v is not None and v <= COLLAPSE]
            rows.append([spec["label"], f"`{arm}`", *(cell(v, x) for v, x in zip(values, left_out)), summary,
                         ", ".join(collapsed) or "none"])
    return rows


def contrast_rows(contrasts, skipped):
    rows = []
    for family, items in contrasts.items():
        for c in items:
            left_out = [any(run_name(family, arm, s) in skipped for arm in (c["upper"], c["lower"])) for s in SEEDS]
            seeds = [f"{c['per_seed'][s]:+d}" if s in c["per_seed"] else cell(None, x) for s, x in zip(SEEDS, left_out)]
            label = [FAMILIES[family]["label"], f"`{c['upper']}` − `{c['lower']}`", *seeds]
            if c["complete"]:
                rows.append([*label, f"{c['mean']:+.2f}", "yes" if c["same_sign"] else "no", f"{c['sign_p']:.2f}",
                             f"{c['permutation_p']:.2f}"])
            else:
                rows.append([*label, *[cell(None, any(left_out))]*4])
    return rows


def rerun_text(rerun):
    if not rerun:
        return "The same-seed rerun `new-judges/winner-d2-17r` has not started."
    same = "the same" if rerun["initial"][0] == rerun["initial"][1] else "a different"
    parts = [f"`winner-d2-17r` started from {same} initial adapter as `winner-d2` (SHA-256 of the LoRA state)."]
    if rerun.get("resumed"):
        parts.append(f"An operating-system restart interrupted it; it resumed from its update-{rerun['resumed']} checkpoint, "
                     "which restores the optimizer, scheduler and random-generator state. `winner-d2` ran without a resume.")
    if rerun["first_answer_difference"]:
        parts.append(f"Its sampled answers first differed at update {rerun['first_answer_difference']}.")
    elif rerun["first_credit_difference"]:
        parts.append(f"Its sampled answers matched until credit first differed at update {rerun['first_credit_difference']}.")
    else:
        parts.append("Every logged update so far sampled the same answers with the same credit.")
    parts.append(f"Before that point, {rerun['mismatched']} of {rerun['compared']} updates with mixed rewards logged a "
                 "different gradient norm on identical inputs.")
    credit = rerun["credit"]
    parts.append(f"On the rerun's own training answers, Judge 2 changed the relative credit Judge 1 alone would have given "
                 f"in {credit['changed_credit_groups']} of {credit['groups']} groups.")
    if rerun["correct"] is not None:
        parts.append(f"Development: {rerun['correct']} of 32 against {rerun['parent']} of 32 for `winner-d2`.")
    return " ".join(parts)


def rerun_learning(data):
    """What the rerun implies for the frozen-judge comparison, for the experiment record's learnings page."""
    rerun, d1 = data["rerun"], data["counts"]["frozen"]["d1"].get(17)
    if not rerun or rerun["correct"] is None or d1 is None:
        return ""
    gap, parent_gap = rerun["correct"] - d1, abs(rerun["parent"] - d1)
    scores = (d1, rerun["parent"], rerun["correct"])
    return (f"Because Judge 2 changed Judge 1's credit in {rerun['credit']['changed_credit_groups']} of "
            f"{rerun['credit']['groups']} groups, the rerun optimized essentially the one-judge reward. It still solved "
            f"{abs(gap)} {'more' if gap >= 0 else 'fewer'} problems than the one-judge run `winner-d1` ({d1}/32). Under "
            f"effectively the same reward, development outcomes ranged from {min(scores)} to {max(scores)} of 32, so a "
            f"gap between two single runs, such as the {parent_gap}-problem gap between `winner-d2` and `winner-d1`, "
            "can arise from run-to-run variance alone.")


def replication_text(data, root=""):
    """README, paper and learnings section; `root` prefixes repository links (``"../../"`` from reports/experiments).

    Pending and not-run cells stay visible so the table never hides a missing run.
    """
    if not data:
        return ""
    n = data["n"]
    done, scheduled = completed(data)
    cap = (f" The owner later capped further GPU use at one hour, so {len(data['skipped'])} of the "
           f"{scheduled + len(data['skipped'])} runs were not run "
           f"([GPU cap]({root}reports/amendments.md#8-december-2026--one-hour-gpu-cap-on-the-replication))." if data["skipped"] else "")
    runs = "run has" if done == 1 else "runs have"
    text = ("### Run-level replication\n\n"
            f"Pre-specified in the [amendment of 8 December 2026]({root}reports/amendments.md#8-december-2026--run-level-replication-and-decoder-sensitivity) "
            f"before any of these runs.{cap} {done} of {scheduled} scheduled replication {runs} a development result. "
            f"Each count is the number of the {n} development problems with every step exact in one greedy answer. A run "
            f"with {COLLAPSE} or fewer counts as collapsed; that threshold was set after the seed-17 runs and fixed before "
            "the new seeds.\n\n")
    new_seed_runs = {run_name(f, a, s) for f, spec in FAMILIES.items() for a in spec["arms"] for s in NEW_SEEDS}
    if new_seed_runs <= set(data["skipped"]):
        # Every seed-29 and seed-43 cell would read "not run": say so once instead of printing two empty tables.
        text += ("No seed-29 or seed-43 run was trained, so the spread within each arm, the per-seed contrasts and the "
                 "new-seed collapse check have no data. The seed-17 counts are in the main results table.\n\n")
    else:
        text += markdown(["Judges", "Arm", "Seed 17", "Seed 29", "Seed 43", "Mean (range)", "Collapsed at seed"],
                         spread_rows(data["counts"], data["skipped"])) + "\n\n"
        text += ("A direction counts as replicated only if the per-seed difference has the same sign at all three seeds. "
                 "With three seeds the two-sided exact sign test cannot fall below 0.25 and the exact 3-against-3 "
                 "permutation test cannot fall below 0.10, so neither can show significance. Both are reported as "
                 "specified.\n\n")
        text += markdown(["Judges", "Contrast", "Seed 17", "Seed 29", "Seed 43", "Mean", "Same sign", "Sign test p",
                          "Permutation p"], contrast_rows(data["contrasts"], data["skipped"])) + "\n\n"
    text += rerun_text(data["rerun"]) + "\n\n"
    if data["decoder"]:
        rows = [[f"`{r['name']}`", cell(r["registered"]), cell(r["plain"]),
                 f"{r['plain']-r['registered']:+d}" if None not in (r["plain"], r["registered"]) else "pending"]
                for r in data["decoder"]]
        moved = [f"`{r['name']}`, {r['registered']}/32 to {r['plain']}/32" for r in data["decoder"]
                 if None not in (r["plain"], r["registered"]) and (r["plain"] <= COLLAPSE) != (r["registered"] <= COLLAPSE)]
        text += ("**Decoder sensitivity.** Registered development answers were decoded with the repetition penalty of "
                 "1.1 inherited from the Qwen2.5 generation config; training rollouts used 1.0. The same checkpoints "
                 f"were decoded greedily at 1.0 on the same problems. Runs whose collapse class changes: {len(moved)} of "
                 f"{len(data['decoder'])}" + (f" ({'; '.join(moved)})" if moved else "") + "."
                 + (f" Under the GPU cap, {len(data['decoder'])} of the {len(data['decoder_planned'])} listed checkpoints "
                    "were decoded" + ("." if len(data["decoder"]) >= len(data["decoder_planned"])
                                      else " in its priority order; the rest were not run.")
                    if data["decoder_planned"] else "")
                 + "\n\n" + markdown(["Run", "Penalty 1.1 (registered)", "Penalty 1.0", "Change"], rows) + "\n\n")
    return text
