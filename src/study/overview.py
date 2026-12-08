"""Top-of-README summaries: role-labelled solver scores, paired differences against three judges, and highlights.

Global context: `report.build()` calls these helpers and writes their markdown into the HIGHLIGHTS and RESULTS
regions of README.md. Every number below is read from results files; nothing here is typed by hand.
"""

from collections import namedtuple
from math import sqrt
from statistics import NormalDist, mean

from .design import GITHUB
from .learnability_analysis import paired_change
from .run_variance import folder_signal, holm, mcnemar_exact
from .storage import rows
from .tables import markdown

# One solver arm in the summary table. `family` names the judge model, `role` its place in the design.
Arm = namedtuple("Arm", "family role key label")

FAMILIES = {"frozen": "Frozen Qwen3.5-4B judges",
            "original": "Qwen2.5-1.5B-Instruct judges"}

# Roles are descriptive labels assigned by this analysis code after the runs, not part of the registration
# (reports/planned-runs.md lists the runs without roles): D3 is the treatment, shallower chains and flat votes are
# baselines, the untrained, exact and shuffled rewards are controls, and the gated or pre-trained judge stacks are
# ablations. alt-exact-solver starts from the exact-prefix3 solver rather than from the shared fresh adapter.
ARMS = (
    Arm("frozen", "Method", "new-judges/winner-d3", "Three judges: Judge 3's verdict is the reward"),
    Arm("frozen", "Baseline", "new-judges/winner-d2", "Two judges: Judge 2's verdict"),
    Arm("frozen", "Baseline", "new-judges/winner-d1", "One judge: Judge 1's verdict"),
    Arm("frozen", "Control", "base", "Starting solver, no training"),
    Arm("original", "Method", "d3-17", "Three judges: Judge 3's verdict is the reward"),
    Arm("original", "Baseline", "d2-17", "Two judges: Judge 2's verdict"),
    Arm("original", "Baseline", "d1-17", "One judge: Judge 1's verdict"),
    Arm("original", "Baseline", "flat-17", "Majority of three independent Judge 1 votes"),
    Arm("original", "Control", "base", "Starting solver, no training"),
    Arm("original", "Control", "oracle-17", "Exact checker reward (upper reference)"),
    Arm("original", "Control", "shuffle-17", "Judge 3 rewards shuffled within each group of four"),
    Arm("original", "Ablation", "hybrid-17", "Judge 3 verdict multiplied by the exact checker"),
    Arm("original", "Ablation", "exact-prefix1", "Three calls, Judge 1 first trained on exact labels"),
    Arm("original", "Ablation", "exact-prefix2", "Three calls, Judges 1–2 first trained on exact labels"),
    Arm("original", "Ablation", "exact-prefix3", "Three calls, Judges 1–3 first trained on exact labels"),
    Arm("original", "Ablation", "top-prefix1", "Three calls, Judge 1 first trained top-down"),
    Arm("original", "Ablation", "top-prefix2", "Three calls, Judges 1–2 first trained top-down"),
    Arm("original", "Ablation", "top-prefix3", "Three calls, Judges 1–3 first trained top-down"),
    Arm("original", "Ablation", "exact-depth1", "One judge, trained on exact labels"),
    Arm("original", "Ablation", "exact-depth2", "Two judges, trained on exact labels"),
    Arm("original", "Ablation", "top-depth1", "One judge, trained top-down"),
    Arm("original", "Ablation", "top-depth2", "Two judges, trained top-down"),
    Arm("original", "Ablation", "alt-exact-solver", "Continues exact-prefix3 against refreshed exact-route judges"),
)


def replace_region(text, name, content, required=True):
    """Swap the text between `<!-- NAME:START -->` and `<!-- NAME:END -->`, keeping everything else verbatim."""
    start, end = f"<!-- {name}:START -->", f"<!-- {name}:END -->"
    if start not in text or end not in text:
        if required:
            raise ValueError(f"README.md lacks the {name} markers")
        return text
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{content.strip(chr(10))}\n{end}{tail}"


def wilson(proportion, n):
    """Wilson score endpoints for a binomial proportion on distinct problems (Wilson, 1927, JASA 22:209)."""
    z = NormalDist().inv_cdf(.975)
    denominator = 1+z*z/n
    center = (proportion+z*z/(2*n))/denominator
    radius = z*sqrt(proportion*(1-proportion)/n+z*z/(4*n*n))/denominator
    return max(0.0, center-radius), min(1.0, center+radius)


def outcomes(path):
    """Per-problem exact outcomes from a finished development evaluation, keyed by canonical problem ID."""
    if not (path.parent/"development.json").is_file() or not path.is_file():
        return None
    return {r["key"]: int(r["correct"]) for r in rows(path)}


def arm_folder(source, root, arm):
    """Original-family arms and the shared starting solver live under calibrated/; frozen-judge arms under new-judges/."""
    return source/arm.key if arm.family == "original" or arm.key == "base" else root/arm.key


def solver_scores(source, root):
    """Read every registered arm. Arms whose problem IDs differ from the starting solver's are left out."""
    base = outcomes(source/"base"/"replay.jsonl")
    scores = {family: {} for family in FAMILIES}
    for arm in ARMS:
        folder = arm_folder(source, root, arm)
        values = outcomes(folder/("replay.jsonl" if folder.parent == source else "solutions.jsonl"))
        if values is not None and base is not None and values.keys() == base.keys():
            scores[arm.family][arm.key] = values
    return scores


def solver_signals(source, root):
    """Training-signal summary (run_variance.reward_signal) of every arm that has rollouts, keyed like the table."""
    signals = {}
    for arm in ARMS:
        if arm.key != "base" and (signal := folder_signal(arm_folder(source, root, arm))):
            signals[arm.family, arm.key] = signal
    return signals


def glance_rows(scores, signals=None):
    """One row per registered arm, with the paired difference from that family's three-judge solver.

    Each difference carries the seeded percentile bootstrap over problems and an exact McNemar p-value, Holm-adjusted
    within the judge family. Both condition on the trained checkpoints and say nothing about run-to-run variance.
    """
    method = {a.family: scores[a.family].get(a.key) for a in ARMS if a.role == "Method"}
    table = []
    for arm in ARMS:
        values = scores[arm.family].get(arm.key)
        reference = method[arm.family]
        row = dict(family=arm.family, role=arm.role, key=arm.key, label=arm.label, correct=None, n=None,
                   interval=None, change=None, signal=(signals or {}).get((arm.family, arm.key)))
        if values:
            row.update(correct=sum(values.values()), n=len(values))
            row["interval"] = wilson(row["correct"]/row["n"], row["n"])
            if reference and arm.role != "Method":
                # Same seeded paired bootstrap as the registered learnability contrasts (learnability_analysis.py).
                row["change"] = paired_change(values, reference)
                row["change"]["mcnemar"] = mcnemar_exact(row["change"]["fixed"], row["change"]["harmed"])
        table.append(row)
    for family in FAMILIES:
        tested = [r["change"] for r in table if r["family"] == family and r["change"]]
        for change, adjusted in zip(tested, holm([c["mcnemar"] for c in tested]), strict=True):
            change["holm"] = adjusted
    return table


def verdict(change):
    """A difference counts only when its whole paired 95% interval lies on one side of zero."""
    low, high = change["interval"]
    return "higher" if low > 0 else "lower" if high < 0 else "not distinguishable"


def plain(label):
    """The treatment in a few words: 'Exact checker reward (upper reference)' becomes 'exact checker reward'."""
    words = label.split(":")[0].split(" (")[0]
    return words[0].lower() + words[1:]


def short(row):
    return row["key"].removeprefix("new-judges/winner-")


# At most this many updates with a non-zero gradient: the reward carried almost no information about the answers.
FEW_UPDATES = 5


def updates(count):
    return f"{count} informative update{'s' if count != 1 else ''}"


def pvalue(p):
    """Three decimals, or scientific notation below 0.001."""
    return f"{p:.3f}" if p >= .001 else f"{p:.1e}"


def glance_markdown(table):
    """Render the role-labelled table, then say in words which arms beat or trailed three judges."""
    records, sentences = [], []
    for family, title in FAMILIES.items():
        members = [r for r in table if r["family"] == family]
        groups = {"higher": [], "lower": [], "not distinguishable": []}
        idle = []
        for r in members:
            signal = r["signal"]
            mixed = f"{signal['mixed']}/{signal['groups']}" if signal else "—"
            if r["correct"] is None:
                records.append([title, r["role"], f"`{short(r)}`", r["label"], mixed, "Pending", "—", "—", "—", "—"])
                continue
            low, high = r["interval"]
            difference = interval = test = "—"
            if r["change"]:
                c = r["change"]
                difference = f"{100*c['delta']:+.2f}"
                interval = f"{100*c['interval'][0]:+.1f} to {100*c['interval'][1]:+.1f}"
                test = f"{pvalue(c['mcnemar'])} ({pvalue(c['holm'])})"
                name = f"{plain(r['label'])} (`{short(r)}`, {difference} pp"
                if signal and not signal["gradient_updates"]:
                    idle.append(f"{plain(r['label'])} (`{short(r)}`)")
                else:
                    few = signal and signal["gradient_updates"] <= FEW_UPDATES
                    groups[verdict(c)].append(name + (f"; only {updates(signal['gradient_updates'])})" if few else ")"))
            records.append([title, f"**{r['role']}**" if r["role"] == "Method" else r["role"], f"`{short(r)}`",
                            r["label"], mixed, f"{r['correct']}/{r['n']} ({100*r['correct']/r['n']:.1f}%)",
                            f"{100*low:.1f}–{100*high:.1f}", difference, interval, test])
        parts = [f"{label} three judges: " + "; ".join(names) for label, names in
                 (("Higher than", groups["higher"]), ("Lower than", groups["lower"]),
                  ("Not distinguishable from", groups["not distinguishable"])) if names]
        if idle:
            parts.append("Never updated, because every training group had equal rewards, so the solver is the "
                         "starting solver: " + "; ".join(idle))
        if parts:
            sentences.append(f"- **{title}.** " + ". ".join(parts) + ".")
    headers = ["Judges", "Role", "Arm", "Solver reward or treatment", "Training groups with mixed rewards",
               "Exact development solutions", "Wilson 95% (%)", "Minus three judges (pp)",
               "Paired 95% interval (pp)", "Exact McNemar p (Holm)"]
    return (markdown(headers, records) + "\n\n**In plain words.** \"Higher\" or \"lower\" means the whole paired "
            "95% interval lies above or below zero. A group of four answers with equal rewards gets zero GRPO "
            "advantage, so the mixed-group column counts the updates whose reward could favour some answers over "
            "others. These are differences between two trained checkpoints. They are not effects of the reward "
            "rule, because same-seed runs also diverge (see [run-to-run variance](#run-to-run-variance)).\n\n"
            + "\n".join(sentences))


def group_advantages(rewards):
    """GRPO advantages exactly as TRL 1.19 computes them with scale_rewards="group" (training.py).

    TRL `GRPOTrainer._generate_and_score_completions`: (r - mean_g) / (nanstd_g + 1e-4), where `trl.trainer.utils.nanstd`
    applies Bessel's correction. https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/grpo_trainer.py
    """
    center = mean(rewards)
    spread = sqrt(sum((r-center)**2 for r in rewards)/(len(rewards)-1))
    return [(r-center)/(spread+1e-4) for r in rewards]


def pp(change):
    return (f"{100*change['delta']:+.2f} percentage points, paired 95% interval "
            f"{100*change['interval'][0]:+.1f} to {100*change['interval'][1]:+.1f}")


def gap(row):
    """Short form of a row's paired difference from three judges: +90.62 [+78.1, +100.0]."""
    c = row["change"]
    return f"{100*c['delta']:+.2f} [{100*c['interval'][0]:+.1f}, {100*c['interval'][1]:+.1f}]"


def score(row):
    return f"{row['correct']}/{row['n']}"


def label(change, informative=True):
    """Data-driven finding label: a sign needs an interval that excludes zero and a reward that actually differed."""
    if not informative:
        return "Not attributable to the reward rule"
    low, high = change["interval"]
    return "Positive" if low > 0 else "Negative" if high < 0 else "Inconclusive"


def names(arms):
    return ", ".join(f"`{a}`" for a in arms) or "none"


def highlights(data, table):
    """Findings with denominators, intervals and the kind of evidence. Labels follow the data, not fixed strings."""
    find = {(r["family"], r["key"]): r for r in table if r["correct"] is not None}
    signal = {(r["family"], r["key"]): r["signal"] for r in table if r["signal"]}
    variance = data.get("variance") or {}
    bullets = []
    online = data.get("online_solvers") or {}
    complete = online.get("three_depths", {})
    contrasts = complete.get("contrasts", {})
    one, two, three = (find.get(("frozen", f"new-judges/winner-d{d}")) for d in (1, 2, 3))
    steps = {(i["lower"], i["upper"]): i for i in complete.get("interventions", [])}
    if one and two and three and {"two_minus_one", "three_minus_two"} <= contrasts.keys() and {(1, 2), (2, 3)} <= steps.keys():
        direct, audit = steps[1, 2], steps[2, 3]
        # Below one changed group in a hundred, the extra judge did not change what GRPO optimized.
        same = all(s["changed_credit_groups"] <= .01*s["groups"] for s in (direct, audit))
        text = (f"**{label(contrasts['two_minus_one'], not same)}: with frozen Qwen3.5-4B judges, extra judges barely "
                f"changed the reward, yet the solvers differed.** The one-, two- and three-judge solvers solved "
                f"{score(one)}, {score(two)} and {score(three)} development problems (two minus one: "
                f"{pp(contrasts['two_minus_one'])}; three minus two: {pp(contrasts['three_minus_two'])}). On the two-judge "
                f"run's own training answers, Judge 2 changed the relative GRPO credit Judge 1 would have given in "
                f"{direct['changed_credit_groups']}/{direct['groups']} groups; on the three-judge run's answers, Judge 3 "
                f"changed Judge 2's in {audit['changed_credit_groups']}/{audit['groups']}.")
        pair = next((p for p in variance.get("pairs", {}).get("frozen", [])
                     if (p["left"], p["right"]) == ("winner-d1", "winner-d2") and p["first_mismatch"]), None)
        if pair:
            m = pair["first_mismatch"]
            text += (f" The one- and two-judge runs sampled identical answers with identical credit until update "
                     f"{pair['first_answer_difference']}, yet logged different gradient norms on identical inputs at "
                     f"update {m['update']} ({m['left']:.5g} vs {m['right']:.5g}). Training is not bit-reproducible, so "
                     "these gaps measure divergence between runs, not an effect of judge depth.")
        rerun = (data.get("replication") or {}).get("rerun") or {}
        if rerun.get("correct") is not None:
            # Same recipe, seed and initial adapter: the only differences are numerical non-determinism and one resume.
            text += (f" A same-seed rerun of the two-judge solver, with the identical recipe and initial adapter, solved "
                     f"{rerun['correct']}/32 against {rerun['parent']}/32 for the original run: a difference of "
                     f"{abs(rerun['correct']-rerun['parent'])} problems with no change in reward, against the "
                     f"{abs(two['correct']-one['correct'])}-problem gap between the two- and one-judge runs. On its own "
                     f"training answers Judge 2 changed Judge 1's credit in {rerun['credit']['changed_credit_groups']}/"
                     f"{rerun['credit']['groups']} groups, so it optimized essentially the one-judge reward and still "
                     f"solved {rerun['correct']-one['correct']:+d} problems relative to the one-judge run.")
        bullets.append(text + " Single seed; the one-judge arm was registered after the deeper scores were known.")
    review = (data.get("depth_review") or [None])[0]
    deep, shallow = find.get(("original", "d3-17")), find.get(("original", "d2-17"))
    collapse = variance.get("collapse")
    if deep and shallow and shallow["change"]:
        change = shallow["change"]
        tag = {"Positive": "Negative", "Negative": "Positive"}.get(label(change), "Inconclusive")
        text = (f"**{tag} for three judges: with Qwen2.5-1.5B-Instruct judges, the three-judge solver ended far "
                f"below the two-judge solver.** It solved {score(deep)} development problems, against {score(shallow)} "
                f"(two minus three: {pp(change)}).")
        if review:
            valid = review["three"]["training"]["correct"]
            wrong = review["n"]-valid
            j2, j3 = review["same_answers_paid"]
            text += (f" On the same {review['n']:,} training answers of the three-judge run, Judge 3 rewarded "
                     f"{100*j3['correct']/valid:.1f}% of correct and {100*j3['wrong']/wrong:.1f}% of wrong answers; "
                     f"Judge 2 would have rewarded {100*j2['correct']/valid:.1f}% and {100*j2['wrong']/wrong:.1f}%, and "
                     f"substituting it changed relative credit in {review['changed_groups']}/{review['groups']} updates.")
            late = {arm: review[arm]["quarters"][-1] for arm in ("two", "three")}
            last = late["three"]
            text += (f" In the last quarter of training, {last['correct']}/{last['n']} of the three-judge run's "
                     f"samples were exactly correct, against {late['two']['correct']}/{late['two']['n']} for the "
                     f"two-judge run, and Judge 3 rewarded {last['rewarded_wrong']} of its "
                     f"{last['n']-last['correct']} wrong samples.")
        if collapse:
            j3, other = collapse["original Judge 3"], collapse["other judge"]
            text += (f" Collapse to at most {collapse['threshold']}/32 also happened in {len(j3['collapsed'])} of "
                     f"{len(j3['arms'])} runs rewarded by the original Judge 3 ({names(j3['collapsed'])}) and in "
                     f"{len(other['collapsed'])} of {len(other['arms'])} runs rewarded by other judges "
                     f"({names(other['collapsed'])}). So collapse is not unique to Judge 3, and one seed per arm cannot "
                     "separate the judge's effect from run-to-run variance.")
        seed = f" {review['seed']}" if review else ""
        bullets.append(text + f" Single seed{seed}; post hoc diagnosis.")
    controls = [find.get(("original", key)) for key in ("oracle-17", "hybrid-17", "shuffle-17")]
    if all(controls):
        oracle, hybrid, shuffle = controls
        bullets.append(f"**Controls: with an exact reward the solver learned the task.** With the same "
                       f"Qwen2.5-1.5B-Instruct judges and seed, the solver reached {score(oracle)} with the exact "
                       f"checker as reward (control) and {score(hybrid)} with Judge 3's verdict gated by the checker "
                       f"(ablation), against {score(shuffle)} with Judge 3's rewards shuffled within each group "
                       f"(control) and {score(deep) if deep else 'no score'} with Judge 3 alone. Paired differences "
                       f"from Judge 3 alone, in percentage points with 95% intervals: exact checker {gap(oracle)}, "
                       f"gated {gap(hybrid)}, shuffled {gap(shuffle)}. Single seed; each arm changes only the reward.")
    grid = next((g for g in data.get("matched_depth", []) if g["phase"] == "development"), None)
    stack = (grid or {}).get("stacks", {}).get("exact")
    if stack:
        text = (f"**Negative: the fitted exact-label judge stack approved every answer.** It approved "
                f"{', '.join(map(str, stack['approved']))} of {stack['n']} starting-solver answers at depths one, two "
                f"and three, including {', '.join(map(str, stack['false']))} of the {stack['invalid']} incorrect ones "
                "(fixed-answer replay: the solver's answers stay fixed and only the judges change).")
        fed = signal.get(("original", "exact-prefix3"))
        if fed:
            text += (f" During `exact-prefix3` training the same three judges rewarded {fed['rewarded']:,} of "
                     f"{fed['samples']:,} samples, so that solver received a non-zero gradient on only "
                     f"{fed['gradient_updates']} of {fed['groups']} updates.")
        bullets.append(text)
    low = [(key, s) for (family, key), s in signal.items() if family == "original" and s["gradient_updates"] <= FEW_UPDATES]
    pairs = [p for family in ("frozen", "original") for p in variance.get("pairs", {}).get(family, [])]
    if pairs:
        moved = [f"`{key}` ({updates(s['gradient_updates'])}, {score(find[('original', key)])})"
                 for key, s in low if s["gradient_updates"] and ("original", key) in find]
        idle = [f"`{key}`" for key, s in low if not s["gradient_updates"]]
        text = (f"**Negative: same-seed runs are not reproducible.** In {sum(p['mismatched'] > 0 for p in pairs)} of "
                f"{len(pairs)} pairs of same-seed solver runs with comparable updates, identical prompts, answers and "
                "credit produced different logged gradient norms.")
        if moved:
            text += (" Some arms moved far on almost no reward information: " + "; ".join(moved) + ". AdamW keeps "
                     "stepping on its momentum after a single informative group.")
        if idle:
            text += f" {', '.join(idle)} never updated and equal the starting solver."
        bullets.append(text + " Direct evidence from gradient norms logged on identical inputs; see [run-to-run variance](#run-to-run-variance).")
    hacked = [(key, s) for (family, key), s in signal.items() if family == "original" and s["malformed"]]
    if hacked:
        key, s = max(hacked, key=lambda item: item[1]["malformed_rewarded"])
        trend = ", ".join(str(q["malformed"]) for q in s["quarters"])
        text = (f"**Negative: judge rewards paid for malformed answers.** The judge rewards have no format check. In "
                f"`{key}`, the judges rewarded {s['malformed_rewarded']} of {s['malformed']} malformed solver answers, "
                f"and the number of malformed answers per training quarter was {trend}.")
        d3 = signal.get(("original", "d3-17"))
        if d3 and key != "d3-17":
            text += f" In `d3-17` they rewarded {d3['malformed_rewarded']} of {d3['malformed']}."
        bullets.append(text + " Training logs of single runs.")
    frozen = data.get("newer_judges") or {}
    if frozen.get("review"):
        records = {r["key"]: r for r in frozen["results"]}
        w, c = (records[k]["metrics"]["twins"] for k in ("confirm-winner", "confirm-control"))
        estimate = frozen["decision"]["estimates"]["twins"]
        bullets.append(f"**Evidence audit: Judge 3 rarely checks the evidence it reviews.** When one number in "
                       f"Judge 2's report was altered, frozen {records['confirm-winner']['model']} endorsed the sound "
                       f"report and located and repaired the altered one on {w['visible']}/{w['n']} fresh pairs, "
                       f"against {c['visible']}/{c['n']} for {records['confirm-control']['model']} "
                       f"({100*estimate['delta']:+.2f} percentage points, paired 95% interval "
                       f"{100*estimate['ci'][0]:+.2f} to {100*estimate['ci'][1]:+.2f}). With the evidence masked, "
                       f"both passed {w['masked']}/{w['n']} and {c['masked']}/{c['n']}. Fixed solver answers on a "
                       "confirmation cohort specified before inference with these judges.")
    primary = data.get("primary", {})
    sizes = sorted({r["n"] for r in table if r["n"]})
    cohort = f" on {' or '.join(map(str, sizes))} development problems" if sizes else ""
    bullets.append("**Still open.** " + (
        f"The preregistered three-seed held-out comparison has not run, so every solver score above is a single-seed "
        f"estimate{cohort}; the training-log and evidence-audit figures use their own stated denominators."
        if "delta" not in primary else
        f"The preregistered held-out difference (three minus two judges) was {100*primary['delta']:+.2f} percentage "
        f"points, interval {100*primary['ci'][0]:+.2f} to {100*primary['ci'][1]:+.2f}."))
    return ("## Key results\n\n" + "\n".join(f"- {b}" for b in bullets) +
            f"\n\nRole-labelled scores for every arm are in [Results at a glance](#results-at-a-glance). "
            f"[Preregistration]({GITHUB}/blob/main/reports/preregistration.md) · "
            f"[Paper]({GITHUB}/blob/main/reports/paper.pdf)\n\n")
