"""Pre-specified replication analyses (amendment of 8 December 2026) on hand-built development files."""

from study.domain import Problem
from study.storage import append, write_json

PROBLEMS = [Problem.from_expression(e) for e in ("(4+3)*2", "(5+1)*3", "(2+2)*5", "(6+1)*2")]
KEYS = [p.key for p in PROBLEMS]


def answers(folder, filename, solved, marker="development.json"):
    """Write one development file whose first `solved` answers are exact and the rest wrong."""
    for i, p in enumerate(PROBLEMS):
        values = [p.values[0], p.values[1] + (0 if i < solved else 1)]
        append(folder/filename, dict(key=p.key, expression=p.expression, trace=",".join(map(str, values)),
                                     correct=int(i < solved)))
    write_json(folder/marker, {"correct": solved})


def test_exact_run_level_tests_match_their_closed_forms():
    from study.replication import permutation_test, sign_test

    assert sign_test([3, 1, 2]) == 0.25           # 2 * (1/2)^3
    assert sign_test([3, -1, 2]) == 1.0
    assert sign_test([0, 2, 5]) == 0.5            # the tie is dropped: 2 * (1/2)^2
    assert sign_test([0, 0, 0]) == 1.0
    assert permutation_test([18, 20, 22], [29, 27, 25]) == 0.1   # 2 of the 20 splits are as extreme
    assert permutation_test([5, 5, 5], [5, 5, 5]) == 1.0


def test_contrast_needs_every_seed_and_applies_the_same_sign_rule():
    from study.replication import contrast

    counts = {"d2": {17: 29, 29: 20, 43: None}, "d1": {17: 18, 29: 22, 43: 19}}
    pending = contrast(counts, "d2", "d1")
    assert pending["per_seed"] == {17: 11, 29: -2} and not pending["complete"] and "same_sign" not in pending
    counts["d2"][43] = 25
    done = contrast(counts, "d2", "d1")
    assert done["complete"] and not done["same_sign"] and done["mean"] == 5.0 and done["sign_p"] == 1.0


def test_collect_reads_registered_files_and_shows_pending_runs(tmp_path):
    from study.replication import collect_replication, replication_text

    root = tmp_path
    answers(root/"new-judges/winner-d1", "solutions.jsonl", 1)
    answers(root/"new-judges/winner-d2", "solutions.jsonl", 3)
    answers(root/"new-judges/winner-d2-29", "solutions.jsonl", 2)
    answers(root/"calibrated/d3-17", "replay.jsonl", 0)
    answers(root/"calibrated/d3-17", "development-plain.jsonl", 2, "development-plain.json")
    (root/"new-judges/winner-d1-29").mkdir(parents=True)
    data = collect_replication(root, KEYS)
    assert data["counts"]["frozen"]["d1"] == {17: 1, 29: None, 43: None}
    assert data["counts"]["frozen"]["d2"][29] == 2 and data["counts"]["original"]["d3"][17] == 0
    assert data["decoder"] == [dict(name="calibrated/d3-17", registered=0, plain=2)]
    assert data["rerun"] is None
    text = replication_text(data)
    assert "1 of 13 scheduled replication run has" in text and "pending" in text and "1 of 1" in text
    assert "Runs whose collapse class changes: 0 of 1." in text
    write_json(root/"new-judges/replication-plan.json", dict(gpu_limit=dict(
        not_run=["new-judges/winner-d1-29", "new-judges/winner-d1-43", "calibrated/d3-29"],
        decoder_check=["calibrated/base", "calibrated/d3-17"])))
    text = replication_text(collect_replication(root, KEYS))
    assert "3 of the 13 runs were not run" in text and "1 of 10 scheduled" in text and "1 of the 2 listed" in text
    frozen_d1 = next(r for r in text.splitlines() if r.startswith("| Frozen") and "`d1` |" in r)
    assert frozen_d1.split(" | ")[3:6] == ["not run", "not run", "not run"]
    from study.replication import FAMILIES, NEW_SEEDS, run_name
    every = [run_name(f, a, s) for f, spec in FAMILIES.items() for a in spec["arms"] for s in NEW_SEEDS]
    write_json(root/"new-judges/replication-plan.json", dict(gpu_limit=dict(not_run=every, decoder_check=["calibrated/d3-17"])))
    text = replication_text(collect_replication(root, KEYS))
    assert "No seed-29 or seed-43 run was trained" in text and "| Seed 29 |" not in text
    assert "1 of the 1 listed checkpoints were decoded." in text and "the rest" not in text


def test_rerun_reports_initial_digest_and_first_divergence(tmp_path):
    from study.replication import RERUN, RERUN_PARENT, collect_replication, rerun_text

    def rollouts(folder, answers_by_update, norms):
        for step, group in enumerate(answers_by_update):
            for answer, reward in group:
                # Judge 2 confirms Judge 1's verdict, so substituting Judge 1 changes no credit.
                reports = ["1,0,1", "1,0,1,1,0,1"] if reward else ["0,1,1", "1,0,1,0,1,1"]
                append(folder/"rollouts.jsonl", dict(step=step, answer=answer, reward=reward, label=reward,
                                                     reports=reports, expected=[1, 0, 0]))
        for step, norm in enumerate(norms, 1):
            append(folder/"metrics.jsonl", dict(step=step, grad_norm=norm))

    same = [("a", 1), ("b", 0), ("c", 0), ("d", 0)]
    rollouts(tmp_path/RERUN_PARENT, [same, same, [("x", 1)]*4], [2.0, 3.0, 0.0])
    rollouts(tmp_path/RERUN, [same, same, [("y", 1)]*4], [2.0, 3.5, 0.0])
    for name in (RERUN_PARENT, RERUN):
        write_json(tmp_path/name/"recipe.json", dict(initial_adapter_sha256="abc"))
    rerun = collect_replication(tmp_path, KEYS)["rerun"]
    assert (rerun["first_answer_difference"], rerun["compared"], rerun["mismatched"]) == (3, 2, 1)
    text = rerun_text(rerun)
    assert "the same initial adapter" in text and "update 3" in text and "1 of 2" in text
    assert rerun["credit"]["groups"] == 3 and "in 0 of 3 groups" in text


def test_rerun_learning_compares_the_rerun_with_the_one_judge_run():
    from study.replication import rerun_learning

    data = dict(counts=dict(frozen=dict(d1={17: 18})),
                rerun=dict(correct=32, parent=29, credit=dict(changed_credit_groups=0, groups=256)))
    text = rerun_learning(data)
    # 32 - 18 = 14 more; outcomes span min(18, 29, 32) to max; the parent gap is 29 - 18 = 11.
    assert "in 0 of 256 groups" in text and "14 more problems than" in text
    assert "from 18 to 32 of 32" in text and "11-problem gap" in text
    assert rerun_learning(dict(counts=dict(frozen=dict(d1={17: 18})), rerun={})) == ""


def test_decoder_check_loads_one_backend_and_skips_finished_checkpoints(tmp_path, monkeypatch):
    from study import evaluate
    from study.design import Run

    made, calls = [], []
    exact = {p.expression: ",".join(map(str, p.values)) for p in PROBLEMS}

    class Fake:
        def __init__(self, journal, initial=None, frozen=(), seed=17, **kw):
            made.append(list(frozen))

        def prompt(self, role, problem, *rest):
            return problem.expression

        def generate(self, prompts, snapshot, label, seed, sample, repetition_penalty):
            calls.append((snapshot, sample, repetition_penalty))
            return [exact[e] for e in prompts]

    monkeypatch.setattr(evaluate, "Backend", Fake)
    monkeypatch.setattr(evaluate, "Journal", lambda name: None)
    monkeypatch.setattr(evaluate, "RESULTS", tmp_path)
    monkeypatch.setattr(evaluate, "active_profile", lambda: {"style": "demonstrated"})
    monkeypatch.setattr(evaluate, "population", lambda profile, split, n: PROBLEMS)
    monkeypatch.setattr(evaluate, "decoder_run", lambda name, profile: None if name == "base" else Run(name))
    monkeypatch.setattr(evaluate, "weights_digest", lambda name: "w-" + name)
    write_json(tmp_path/"done/development-plain.json", {"correct": 1})
    out = evaluate.plain_development(["base", "a", "done"])
    assert made == [["a"]] and set(out) == {"base", "a"}
    assert {(s, sample, penalty) for s, sample, penalty in calls} == {(None, False, 1.0), ("a", False, 1.0)}
    assert out["a"]["correct"] == 4 and out["base"]["weights"] == "frozen base"
    assert evaluate.plain_development(["base", "a"]) == {} and len(made) == 1
