"""Run-level variance diagnostics on artificial rollouts and Trainer logs with hand-computed answers."""

import pytest

from study.run_variance import (collapse_pattern, holm, matched_input_gradients, mcnemar_exact, reward_signal,
                                terminal_source)


def group(answers, rewards, step, malformed=()):
    """Four rollout rows of one optimizer update, in the rollouts.jsonl layout written by training.Reward."""
    return [dict(step=step, sample=i, role="solver", answer=a, reward=r, label=int(r),
                 expected=[0, -1, 0] if i in malformed else [1, 0, 5])
            for i, (a, r) in enumerate(zip(answers, rewards, strict=True))]


def logs(norms):
    """Trainer logs grad_norm after each optimizer step, so the update that consumed rollout step s is logged at s+1."""
    return [dict(step=update, grad_norm=value, loss=0.0) for update, value in norms.items()]


def test_matched_inputs_with_different_gradients_reveal_numerical_nondeterminism():
    same = ["5,4"] * 4
    left = (group(same, [1, 1, 1, 1], 0) + group(same, [0, 1, 0, 1], 1) + group(same, [0, 1, 1, 0], 2)
            + group(["5,4", "5,4", "5,4", "6,4"], [1, 1, 1, 1], 3) + group(same, [0, 1, 1, 0], 4))
    right = (group(same, [0, 0, 0, 0], 0) + group(same, [0, 1, 0, 1], 1) + group(same, [0, 1, 1, 0], 2)
             + group(same, [1, 1, 1, 1], 3) + group(same, [0, 1, 1, 0], 4))
    found = matched_input_gradients(left, right, logs({1: 0.0, 2: 11.75, 3: 19.375, 4: 0.0, 5: 9.0}),
                                    logs({1: 0.0, 2: 11.75, 3: 18.625, 4: 0.0, 5: 9.0}))
    # Update 1 differs only by a constant reward (zero advantage in both runs), so it neither counts nor stops the scan.
    # Updates 2 and 3 carry identical non-constant credit; update 4 is where sampled answers first differ.
    assert found["first_answer_difference"] == 4
    assert (found["compared"], found["mismatched"]) == (2, 1)
    assert found["first_mismatch"] == dict(update=3, left=19.375, right=18.625)


def test_scan_stops_once_relative_credit_differs():
    same = ["5,4"] * 4
    left = group(same, [0, 1, 0, 1], 0) + group(same, [0, 1, 1, 0], 1)
    right = group(same, [1, 1, 0, 1], 0) + group(same, [0, 1, 1, 0], 1)
    found = matched_input_gradients(left, right, logs({1: 3.0, 2: 4.0}), logs({1: 3.5, 2: 4.5}))
    assert (found["first_answer_difference"], found["first_credit_difference"]) == (None, 1)
    assert found["compared"] == found["mismatched"] == 0


def test_reward_signal_counts_mixed_groups_gradient_updates_and_rewarded_malformed_samples():
    rows = (group(["a"] * 4, [1, 1, 1, 1], 0, malformed=(0,)) + group(["a"] * 4, [1, 0, 0, 0], 1, malformed=(1, 2))
            + group(["a"] * 4, [0, 0, 0, 0], 2) + group(["a"] * 4, [1, 1, 0, 1], 3, malformed=(3,)))
    signal = reward_signal(rows, logs({1: 0.0, 2: 2.5, 3: 0.0, 4: 7.0}))
    assert (signal["groups"], signal["mixed"], signal["gradient_updates"], signal["clipped"]) == (4, 2, 2, 2)
    assert (signal["malformed"], signal["malformed_rewarded"]) == (4, 2)
    assert [q["malformed"] for q in signal["quarters"]] == [1, 2, 0, 1]
    assert [q["malformed_rewarded"] for q in signal["quarters"]] == [1, 0, 0, 1]


def test_exact_mcnemar_matches_the_two_sided_binomial_on_discordant_pairs():
    # statsmodels mcnemar(exact=True): 2 * Binom(n=b+c, 1/2).cdf(min(b, c)), capped at one.
    assert mcnemar_exact(12, 1) == pytest.approx(2 * (1 + 13) / 2 ** 13)
    assert mcnemar_exact(0, 2) == pytest.approx(0.5)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(0, 0) == 1.0


def test_holm_adjustment_is_monotone_step_down_and_keeps_the_input_order():
    # Holm (1979): sorted p (0.01, 0.02, 0.04) times (3, 2, 1) gives (0.03, 0.04, 0.04) after enforcing monotonicity.
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_terminal_source_names_the_judge_whose_verdict_is_the_reward():
    from study.design import Run
    assert terminal_source(Run("d3-17")) == "original Judge 3"
    assert terminal_source(Run("exact-prefix2", judges=("exact-j1", "exact-j2", None))) == "original Judge 3"
    assert terminal_source(Run("exact-prefix3", judges=("exact-j1", "exact-j2", "exact-j3"))) == "fitted Judge 3"
    assert terminal_source(Run("d1-17", reward="d1")) == "original Judge 1"
    assert terminal_source(Run("flat-17", reward="flat")) == "Judge 1 vote"
    assert terminal_source(Run("oracle-17", reward="oracle")) == "control"
    assert terminal_source(Run("shuffle-17", reward="shuffle")) == "control"


def test_collapse_pattern_separates_original_judge_3_rewards_and_ignores_runs_that_never_updated():
    arms = {"d3-17": ("original Judge 3", 3, 178), "top-prefix2": ("original Judge 3", 31, 40),
            "d2-17": ("original Judge 2", 25, 160), "alt": ("fitted Judge 3", 2, 2),
            "exact-depth1": ("fitted Judge 1", 20, 0), "oracle-17": ("control", 32, 90)}
    pattern = collapse_pattern(arms, threshold=5)
    assert pattern["original Judge 3"] == dict(arms=["d3-17", "top-prefix2"], collapsed=["d3-17"])
    assert pattern["other judge"] == dict(arms=["d2-17", "alt"], collapsed=["alt"])
    assert pattern["never updated"] == ["exact-depth1"]
    assert "control" not in pattern


def write_run(folder, groups, norms):
    import json
    folder.mkdir(parents=True)
    (folder/"rollouts.jsonl").write_text("".join(json.dumps(r)+"\n" for g in groups for r in g), encoding="utf-8")
    (folder/"metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in logs(norms)), encoding="utf-8")


def test_determinism_pairs_compare_only_runs_that_share_a_seed(tmp_path):
    from study.run_variance import determinism_pairs, scan_end
    same = ["5,4"] * 4
    for name, norm in (("a", 2.5), ("b", 2.25), ("c", 2.5)):
        write_run(tmp_path/name, [group(same, [0, 1, 0, 1], 0)], {1: norm})
    pairs = determinism_pairs({"a": (tmp_path/"a", 17), "b": (tmp_path/"b", 17), "c": (tmp_path/"c", 29)})
    assert [(p["left"], p["right"], p["mismatched"]) for p in pairs] == [("a", "b", 1)]
    assert pairs[0]["first_mismatch"] == dict(update=1, left=2.5, right=2.25)
    assert scan_end(pairs[0]) == "end of log"


def test_gradient_note_reports_mismatch_and_the_two_inconclusive_cases():
    from study.online_trajectory import gradient_note
    drift = dict(compared=4, mismatched=2, first_mismatch=dict(update=3, left=19.375, right=18.625))
    assert "differed on 2 of 4 updates" in gradient_note(drift) and "19.375 against 18.625" in gradient_note(drift)
    assert "not bit-reproducible" in gradient_note(drift)
    assert "agreed on all 4" in gradient_note(dict(compared=4, mismatched=0, first_mismatch=None))
    assert "agreed on the one earlier update" in gradient_note(dict(compared=1, mismatched=0, first_mismatch=None))
    assert "cannot show" in gradient_note(dict(compared=0, mismatched=0, first_mismatch=None))
    assert "cannot show" in gradient_note(None)
