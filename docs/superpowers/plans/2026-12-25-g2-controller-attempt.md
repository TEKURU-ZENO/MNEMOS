# G2 Controller Attempt Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** approved by the user on 2026-12-25. Run once the same day: **Pass** (see Result).

**Goal:** One time-limited attempt to beat the best simple rules by 5 points on unseen development histories. If it misses, we stop and rethink the thesis.

**Architecture:** Same five stages and linear heads as before. Three changes: a separate set of weights for each storage limit, the simple rule's own opinion as an extra input, and choosing the final weights on separate validation histories with the simple rule as the fallback.

**Tech Stack:** Python 3.11, numpy, cma, pytest. No new packages.

**Spec:** [MNEMOS Core design](../specs/2026-12-24-mnemos-core-design.md), claim P2 and the "If the results are negative" section.

## The commitment

| | Fixed value |
|---|---|
| Target | At least **5.0 points** above the best simple rules, averaged over 5%, 15% and 30% storage, with the 95% interval above zero |
| Measured on | Development worlds 600 to 699, opened **once** |
| Time limit | **2 hours** of running: at most 105 minutes training, the rest for choosing and comparing |
| Halfway check | If the chosen controllers lead by less than 2.0 points on the validation worlds, stop there. Worlds 600 to 699 stay unopened |
| Attempts | **One.** No extra time, extra seeds, second try or moved target, including for a near miss |

| Outcome | What happens next |
|---|---|
| **Pass** | Plan the joint against sequential comparison again with this controller. Needs its own approval |
| **Stop** (anything else) | Do not build the platform on this thesis. Write up what was learned and discuss a new direction |

A pass is development evidence for P2, not proof. P2 also requires beating two learned-eviction methods that are not built yet, and the sealed test worlds stay sealed.

## Why these changes: what the diagnosis found

No training was done. The six final controllers from the [longer run](2026-12-25-g2-longer.md) were compared with the best simple rules on 32 worlds already used in the pilot (400 to 431).

| Controller | 5% | 15% | 30% | Mean |
|---|---|---|---|---|
| Sequential, seed 3 | +9.5 | +4.3 | -2.2 | +3.9 |
| Sequential, seed 4 | +2.0 | +3.0 | -2.4 | +0.9 |
| Sequential, seed 5 | -1.9 | -3.8 | -8.8 | -4.8 |
| Joint, seed 3 | +12.0 | +0.6 | -14.1 | -0.5 |
| Joint, seed 4 | +12.7 | +2.3 | -7.9 | +2.4 |
| Joint, seed 5 | -4.9 | +1.3 | -4.6 | -2.8 |

1. **One set of weights cannot serve all three limits.** All six lose at 30%, while three gain 9 points or more at 5%.
2. **Training is a lottery between seeds.** Results range from -4.8 to +3.9. Averaging over seeds, as the longer run did, hid the good ones. In practice one would keep the best, chosen on separate data.
3. **No single stage is to blame.** Putting the simple rule back into any one stage never helped by more than 1.4 points on average, so replacing one part is not enough.

**Choosing per limit would nearly have been enough already.** Picking the best option for each limit on worlds 400 to 431 selects joint seed 4 at 5%, sequential seed 3 at 15% and the simple rules at 30%. On worlds 500 to 599 that scores **+5.4 [4.4, 6.3]**.

This does not count as a pass, for two reasons:

- The idea came after seeing results on worlds 500 to 599.
- It depends on lucky runs. The same procedure limited to one training seed gives +4.4 (seed 3), +3.8 (seed 4) and -0.1 (seed 5).

**Realistic room.** The +23 points quoted earlier came from a reference that sees the questions in advance. A fairer guide is unlimited storage with a simple search rule, which scored 88.1 on worlds 300 to 399:

| | 5% | 15% | 30% | Mean |
|---|---|---|---|---|
| Best simple rules | 63.3 | 78.2 | 88.6 | 76.7 |
| Unlimited storage | 88.1 | 88.1 | 88.1 | 88.1 |

There is almost nothing left to win at 30%, so passing needs roughly +9 at 5% and +6 at 15%. That is possible but far from certain.

## Setup

| | Value |
|---|---|
| World | Frozen version 5 |
| Trainer | Joint only (CMA-ES, 16 candidates). It levels off sooner than sequential, which suits a short limit. This does not favour joint in P1 |
| Runs at 5% and 15% | Four each: two from the plain starting weights, two from the simple rules |
| Runs at 30% | Two, both from the simple rules, because all six runs from plain weights lost there |
| First search step | 0.4 from the plain weights, as before; 0.05 from the simple rules. Added while building, before any training: random nudges of 0.4 cut the simple rules' accuracy from 80% to 41% on training worlds, and 0.05 cut it to 73% |
| Rounds | 300, all ten runs advancing together |
| Training worlds | 14,000 to 16,999. Each candidate is tried on 4 to 10 per round, set by measured speed and equal for all runs |
| Validation worlds | Development 400 to 499 |
| Expected training | About 45,000 simulated histories per run, against 27,000 per limit in the longer run |

**Choosing:** for each limit, take the option with the highest mean validation accuracy among its trained runs and the simple rules. Ties go to the simple rules.

**If the 105 minutes run out early,** the weights at that moment are used and the same rules apply. Time while the process is not running does not count, and an interrupted run continues from its last save.

## Global Constraints

- **Do not commit** (user instruction).
- Never open the sealed test worlds. `test_openings.log` must not exist afterwards.
- Do not open worlds 600 to 699 before the final comparison, including in trials and tests.
- Existing results and the behaviour of `mnemos pilot` and `mnemos longer` must not change.
- Use 8 worker processes. Do not stop other projects' processes. Start only on mains power.

## Review Focus

- The laptop loses power or the process is killed mid-run: carries on to exactly the same result (Task 2).
- No learned run beats the simple rules at a limit: the simple rules are used and that limit scores a difference of 0 (Task 2).
- The computer is busy and slow: training stops at 105 minutes and a verdict is still given (Task 2).
- `mnemos attempt` is run again after finishing: it refuses, so the comparison worlds cannot be opened twice (Task 2).
- The rule input lets a stage see something it should not: the look-ahead test covers the new controller (Task 1).

### Task 1: Controller that can start from the simple rules

**Files:** Create `mnemos/policy/guided.py`. Modify `mnemos/policy/train.py`. Test `tests/test_guided.py`.

**Interfaces**
- Consumes: the feature functions in `mnemos/policy/linear.py`, `make_rules(names)`, and `best_simple` from `results/g1b/headroom.json`.
- Produces:
  - `GUIDED_SIZE = 77` (the 70 existing weights plus one rule weight per head)
  - `guided_start(kind: str) -> np.ndarray`, with kind `"plain"` or `"rule"`
  - `guided_rules(weights: np.ndarray, names: tuple[str, ...]) -> Rules`
  - `Run(arm, seed, rounds, population=16, start: np.ndarray | None = None)`; `start` is allowed only for `"joint"`, and the search then covers `len(start)` weights

The rule input for each head:

| Head | Value |
|---|---|
| Encode | +1 if the simple rule stores the item, otherwise -1 |
| Update: keep both, distrust | 1 if the simple rule chooses that action, otherwise 0 |
| Consolidate: keep evidence, release evidence | 1 if the simple rule chooses that action, otherwise 0 |
| Forget | Tier from `_tier`, plus `recorded_at / (time + 1)`, all divided by 5 |
| Retrieve | The simple rule's score divided by the highest score for that question (0 if all are 0) |

`"rule"` starts with weight 1 on every rule input and 0 elsewhere. `"plain"` is `start_weights()` with 0 on every rule input.

- [ ] **Step 1: Write failing tests**
  - `test_rule_start_matches_the_simple_rules_exactly`: for four training worlds and each limit with its best simple rules, `np.array_equal(grade(w, guided_rules(guided_start("rule"), names), s), grade(w, make_rules(names), s))`
  - `test_plain_start_matches_the_old_controller`: the same check against `linear_rules(start_weights())`
  - `test_guided_rules_keep_the_limit_and_never_look_ahead`: the existing check in `test_policy.py`, with random 77-weight controllers
  - `test_start_is_for_joint_only`: `Run("sequential", 0, 100, start=guided_start("rule"))` raises `ValueError`
- [ ] **Step 2: Run** `python -m pytest tests/test_guided.py -q`. Expected: import error.
- [ ] **Step 3: Implement** the interfaces above. Only forget rules built on `_tier` with recency (`"tidy"`) are supported; any other raises `ValueError`. All three best simple rule sets use `"tidy"`.
- [ ] **Step 4: Run** `python -m pytest tests/test_guided.py tests/test_policy.py -q`. Expected: all pass.

### Task 2: The attempt, with the commitment built in

**Files:** Create `mnemos/evaluation/attempt.py`. Modify `mnemos/cli.py` (command `mnemos attempt`, output `results/g2-attempt/`). Test `tests/test_attempt.py`.

**Interfaces**
- Consumes: Task 1, plus `grade`, `accuracy` and `interval` from `headroom.py`.
- Produces:
  - `ATTEMPT`: a dictionary holding every value in "The commitment" and "Setup"
  - `choose(validation: dict[str, float], simple: float) -> str`, returning a run's name or `"simple"`
  - `halfway(lead: float) -> bool`, true when training may continue
  - `verdict(lead: tuple[float, float, float]) -> str`, returning `"Pass"` or `"Stop"`
  - `run(out: Path, **settings) -> dict`

Progress is saved every 10 rounds with the same write-then-replace method as `pilot.train`. `attempt.json` is written at the end, and also when the halfway check stops the run.

- [ ] **Step 1: Write failing tests**
  - `test_verdict`: `(0.05, 0.03, 0.07)` gives Pass; `(0.049, 0.03, 0.07)` and `(0.06, -0.001, 0.12)` give Stop
  - `test_halfway`: 0.02 continues; 0.0199 stops
  - `test_choose_prefers_the_simple_rules_on_a_tie`: `choose({"a": 0.8, "b": 0.7}, 0.8) == "simple"`, and `choose({"a": 0.81}, 0.8) == "a"`
  - `test_worlds_do_not_overlap`: training, validation and comparison worlds share nothing with each other; training worlds share nothing with `TRAIN_POOL` or `LONGER["train_pool"]`; comparison worlds are exactly 600 to 699
  - `test_interrupted_attempt_carries_on_exactly`: as in `test_policy.py`, with ten runs
  - `test_time_limit_still_gives_a_verdict`: with a zero-minute limit after round 1, `run` returns a verdict
  - `test_halfway_stop_never_opens_comparison_worlds`: record every world requested; none is in 600 to 699
  - `test_finished_attempt_refuses_to_run_again`: raises `FileExistsError` when `attempt.json` exists
- [ ] **Step 2: Run** `python -m pytest tests/test_attempt.py -q`. Expected: import error.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run the full test suite** in parallel parts. Expected: all pass, including the 143 existing tests.
- [ ] **Step 5: Trial of about one minute** using training worlds only, killed once and continued. Expected: a report, no error, and no world from 600 to 699 requested.

### Task 3: Run once and report

- [ ] **Step 1:** Confirm mains power, request keep-awake, and start `mnemos attempt` in the background.
- [ ] **Step 2:** When it ends, append the result below: accuracy by limit and question type, the choices made, the lead with its interval, and the verdict exactly as the rule gives it.
- [ ] **Step 3:** Also report, without affecting the verdict:
  - every run's own score, not only the chosen ones
  - the lead if only the first or only the second training seed had been available, to show how much is luck
  - the existing weights picked in the diagnosis (joint seed 4, sequential seed 3, simple rules), scored on the same worlds
- [ ] **Step 4:** Run the full test suite and confirm `test_openings.log` does not exist.

## Known limits, stated in advance

- The simple rules are now an input to the controller. A pass means "learning improves on good hand-written rules", not "learning replaces them".
- The interval covers differences between histories, not between training seeds. The single-seed figures in Task 3 are there to show that.
- Four options per limit are compared on 100 validation worlds, so validation scores will look slightly too good. Only worlds 600 to 699 decide.

## Result (2026-12-25): PASS

100 development worlds (600 to 699), opened once. 300 rounds, 105 minutes of training, 33,152 simulated histories per run. That is fewer than the 45,000 expected, probably because other projects were using the processor.

| Accuracy % | 5% | 15% | 30% | Mean |
|---|---|---|---|---|
| Best simple rules | 64.0 | 80.3 | 88.5 | 77.6 |
| Chosen controllers | 73.6 | 89.2 | 89.2 | 84.0 |
| Lead | +9.7 | +8.8 | +0.8 | **+6.4 [5.4, 7.4]** |

- **Verdict by the rule: Pass.** The lead is at least 5.0 and its interval is above zero.
- Chosen on validation worlds: 5% plain B, 15% rule B, 30% rule A. The lead there was +6.0 at the halfway check and +6.4 at the end.

| Accuracy % by question type | Current | Past | Learned | Rare | Transfer | Unanswerable |
|---|---|---|---|---|---|---|
| Best simple rules | 75.6 | 76.4 | 55.2 | 78.9 | 83.8 | 88.4 |
| Chosen controllers | 81.5 | 87.4 | 73.8 | 88.7 | 84.7 | 86.2 |

Reported without affecting the verdict:

| Lead of every run | Plain A | Rule A | Plain B | Rule B |
|---|---|---|---|---|
| 5% | +8.9 | +8.6 | +9.7 | +8.0 |
| 15% | +8.6 | +8.5 | +8.8 | +8.8 |
| 30% | | +0.8 | | +0.9 |

- Training seed A only: +5.9 [5.1, 6.8]. Training seed B only: +6.5 [5.4, 7.5].
- Weights picked in the diagnosis (joint seed 4, sequential seed 3, simple rules): +5.7 [4.8, 6.7].

**What this does and does not show**

- All ten runs beat the simple rules and either seed alone would have passed, so the result does not depend on a lucky run.
- Almost all of the gain is at 5% and 15%. At 30% the controller is about level with the simple rules.
- The older weights do nearly as well once picked per limit. They have no rule input, and one of the two is from sequential training. So most of the gain appears with a separate choice for each limit; the rest of the redesign adds little to the average and mainly makes runs consistent.
- Starting from the simple rules gave no clear advantage over the plain start.
- Unanswerable questions got slightly worse (-2.2).
- Only joint training was run, so this says nothing about P1. P2 still needs the two learned-eviction methods and the sealed test worlds.

**Checks:** the chosen controllers' validation scores were recomputed separately from the saved weights and match exactly. All 167 tests pass. `test_openings.log` does not exist. The code was reviewed only by its author.
