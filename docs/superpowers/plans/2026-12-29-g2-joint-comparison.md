# G2 Joint Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** approved by the user on 2026-12-29, including that an unclear result removes "jointly" from the thesis.

**Goal:** Decide whether training the five memory stages together beats training them separately or in sequence, using the controller that passed on 2026-12-25.

**Architecture:** All three arms get the same 77-weight controller, the same starting point (the best simple rules), one controller per storage limit, the same training histories and the same number of simulations. Only the training method differs. No picking of best runs: every seed counts.

**Tech Stack:** Python 3.11, numpy, cma, pytest, as locked in `requirements-lock.txt`. No new packages.

**Spec:** [MNEMOS Core design](../specs/2026-12-24-mnemos-core-design.md), claim P1 and "If the results are negative".

## The pass rule

Fixed before any training. "Lead" is joint accuracy minus the other arm's, averaged over all five seeds, the three storage limits (5%, 15%, 30%) and 200 unseen development histories. Intervals are 95% and resample both histories and seeds.

| Verdict | Rule | What happens next |
|---|---|---|
| **Holds** | Joint leads **both** other arms by at least **3.0 points**, both intervals are above zero, **and** its lead over sequential did not shrink by more than 1.0 point in the last quarter of training | Plan the sealed test with these same weights. Needs its own approval |
| **Ruled out** | Not "Holds", and the interval for either lead ends below 3.0 | "Jointly" comes out of the thesis |
| **Not shown** | Anything else | "Jointly" comes out of the thesis, recorded as unproven rather than disproved |

- **One comparison.** No extra seeds, rounds, time or second try, including for a near miss.
- The 3-point mark and both-arms requirement come from the design. The shrinking check comes from the longer run's plan: in both earlier runs joint led early and the lead then faded.
- **"Not shown" counts against the claim on purpose.** Joint has already had two inconclusive tests. A third should settle what the thesis may say.
- If "jointly" comes out, the project continues as the design says: learned stages under a storage limit, using whichever arm is simplest among those that do as well.
- "Holds" is development evidence. The design judges P1 on the sealed worlds, which stay sealed here. Dropping the claim on development evidence, without spending the sealed worlds, is a choice made in this plan.

## Setup

| | Value |
|---|---|
| World | Frozen version 5, 256-token reading limit |
| Runs | 3 arms x 3 storage limits x 5 seeds = **45** |
| Start | Best simple rules for that limit (`guided_start("rule")`), for every arm |
| Rounds | 300, 16 candidates each, all 45 runs advancing together |
| Training histories | **7 per candidate and round, fixed**: 33,600 simulations per run and 1,512,000 in total. The attempt used 33,152 per run |
| Training worlds | 17,000 to 19,999, never used before. Each seed has its own order without repeats, shared by all arms and limits |
| Comparison worlds | Development **700 to 899**, opened once, after all training |
| Saved weights | At 25%, 50%, 75% and 100% of training |

**Isolated:** each stage trains with the other four at the simple rules, taking turns (60 rounds each), then the five are combined. **Sequential:** stages train in order, two passes of 30 rounds each, building on what came before. **Joint:** all 77 weights at once.

### First search step

The attempt's step of 0.05 was chosen for joint training. Measured on 4 training worlds with 12 random nudges and no training, points lost by a nudge from the simple rules (78.8%):

| Part moved | 0.05 | 0.1 | 0.2 | 0.4 | Step used |
|---|---|---|---|---|---|
| All (joint) | -7.4 | -9.5 | -20.6 | | **0.05** |
| Encode | 0.0 | 0.0 | -9.2 | -23.1 | **0.1** |
| Update | -3.8 | -3.8 | -3.9 | -3.6 | **0.4** |
| Consolidate | -0.7 | -0.7 | -1.0 | -2.0 | **0.4** |
| Forget | -1.6 | -4.8 | -11.5 | -16.8 | **0.1** |
| Retrieve | -0.1 | -0.7 | -13.7 | -32.9 | **0.1** |

Rule: the largest step from 0.05 to 0.4 that costs no more than joint's 7.4 points. Using 0.05 everywhere would have made the other two arms too timid and helped joint unfairly. Sequential's second pass uses half of each step, as before.

This gives the other arms finer tuning than joint. That should not hurt joint much: in the attempt it gained 8 to 10 points at 5% and 15% storage from two very different starts and steps (0.4 and 0.05).

### Time

At the 38 to 53 simulations per second seen on this laptop, training takes **8 to 11 hours** and the comparison about 15 minutes. That is longer than the 8 hours first quoted, which assumed the faster speed.

- The number of simulations is fixed, so a slow or busy computer changes the finishing time, never the result.
- After 12 hours of running it pauses without a verdict and without opening the comparison worlds. Whether to continue is the user's choice, and continuing gives exactly the same result.
- Progress is saved every 5 rounds (about 8 to 11 minutes). An interrupted run carries on from there.

## Global Constraints

- **No training before the user approves this plan.** Short trials on training worlds, as part of building it, come after approval too.
- **Do not commit** (user instruction).
- Never open the sealed test worlds. `test_openings.log` must not exist afterwards.
- Do not open development worlds 700 to 899 before the comparison, including in trials and tests.
- `mnemos pilot`, `longer` and `attempt` must behave exactly as before. `scripts/verify_study1.py` must still pass.
- 8 worker processes. Do not stop other projects' processes. Start only on mains power with keep-awake on.

## Review Focus

- Isolated or sequential training leaves the new rule weights untouched, which would quietly handicap both (Task 1).
- Isolated training starts from the old weights instead of the simple rules (Task 1).
- The arms do not get identical histories or budgets (Task 2).
- The computer sleeps, restarts or is killed overnight: it carries on to the same result (Task 2).
- The command is run again after finishing: it refuses, and the raw scores are already saved (Task 2).

### Task 1: Let every arm train the new controller

**Files:** Modify `mnemos/policy/train.py`, `tests/test_guided.py`, `tests/test_policy.py`.

**Interfaces**
- Consumes: `GUIDED_SIZE`, `guided_start(kind)` from `mnemos/policy/guided.py`; `SIZE`, `SLICES`, `HEADS` from `linear.py`.
- Produces:
  - `parts(size: int) -> dict[str, np.ndarray]`: weight positions for each stage and for `"all"`. For 77 weights a stage owns its old slice plus its own rule weights, giving 14, 14, 20, 16 and 13. Any size other than `SIZE` or `GUIDED_SIZE` raises `ValueError`.
  - `Run(arm, seed, rounds, population=16, start=None, step: float | dict[str, float] = STEP)`: `start` now works for every arm, and a dictionary gives each stage (or `"all"`) its own step. Isolated training uses `start` as the fixed base for the other stages.

- [ ] **Step 1: Before changing anything,** record the final weights of each arm (seed 0, 20 rounds, default start, score `-sum((w - 0.3)**2)`) as a SHA-256 of the rounded values (10 decimals), for use in the first test.
- [ ] **Step 2: Write failing tests**
  - `test_old_runs_are_unchanged`: the three fingerprints from Step 1
  - `test_parts_cover_every_weight_once`: for both sizes, the five stages joined and sorted equal `np.arange(size)`; sizes for 77 are 14, 14, 20, 16, 13
  - `test_each_arm_moves_its_own_stage_including_rule_weights`: from `guided_start("rule")`, every proposal of isolated and sequential changes all positions of the current stage and no others; joint changes all 77
  - `test_isolated_keeps_other_stages_at_the_start`: after 100 rounds of `tell`, other stages in each proposal still equal `guided_start("rule")`
  - `test_each_stage_uses_its_own_step`: with a dictionary of steps, each search starts at that width, and at half of it in sequential's second pass
  - Remove `test_start_is_for_joint_only`, which tested the restriction being lifted
- [ ] **Step 3: Run** `python -m pytest tests/test_guided.py tests/test_policy.py -q`. Expected: the new tests fail except `test_old_runs_are_unchanged`.
- [ ] **Step 4: Implement** the interfaces above.
- [ ] **Step 5: Run** the same tests, then `python scripts/verify_study1.py`. Expected: all pass, eight lines of `ok`.

### Task 2: The comparison, with the pass rule built in

**Files:** Create `mnemos/evaluation/joint.py`. Modify `mnemos/cli.py` (command `mnemos joint`, output `results/g2-joint/`). Test `tests/test_joint.py`.

**Interfaces**
- Consumes: Task 1; `grade`, `accuracy`, `world`, `SHARES`, `KINDS` from `headroom.py`; `spread`, `QUARTERS`, `LONGEST_ROUND` from `pilot.py`; `BEST`, `_grades` from `attempt.py`.
- Produces:
  - `JOINT`: a dictionary with every value in "Setup"
  - `STEPS = {"all": 0.05, "encode": 0.1, "update": 0.4, "consolidate": 0.4, "forget": 0.1, "retrieve": 0.1}`
  - `verdict(over_sequential, over_isolated, leads) -> str`: each lead is `(mean, low, high)`; `leads` is the lead over sequential at each quarter; returns `"Holds"`, `"Ruled out"` or `"Not shown"`
  - `summarise(grades: np.ndarray, simple: np.ndarray) -> dict`: the whole report from raw scores alone. `grades` is arm x seed x limit x quarter x world x question type x 2; `simple` is limit x world x question type x 2
  - `run(out: Path, pool=None, workers=8, **changes) -> dict`: returns `{}` if it pauses at the time limit

The run for limit `k` and seed `s` uses search seed `200 + 10 * k + s`; training order comes from `default_rng(300 + s)`. `weights.npz` and `comparison.npz` (every raw score) are written **before** the summary, and `joint.json` last. Saving uses the same write-then-replace method as `attempt.run`.

- [ ] **Step 1: Write failing tests**
  - `test_verdict`, with points as fractions and steady leads unless shown:

    | Over sequential | Over isolated | Quarter leads | Verdict |
    |---|---|---|---|
    | .03, .01, .05 | .06, .04, .08 | .03 at each | Holds |
    | .04, .02, .06 | .06, .04, .08 | .10, .08, .055, .04 | Not shown |
    | .04, .02, .06 | .029, .01, .05 | .04 at each | Not shown |
    | .04, -.001, .08 | .06, .04, .08 | .04 at each | Not shown |
    | .01, -.01, .029 | .06, .04, .08 | .01 at each | Ruled out |
    | .04, .02, .06 | .01, -.01, .029 | .04 at each | Ruled out |

  - `test_the_commitment_is_what_the_plan_says`: every number in "Setup" and `STEPS`
  - `test_worlds_are_fresh`: training worlds share nothing with the pools of the pilot, longer run or attempt; comparison worlds are exactly 700 to 899
  - `test_arms_get_identical_histories_and_budgets`: record the tasks of a small run; for each seed and round, all arms and limits are given the same worlds in the same order and the same number of candidates
  - `test_interrupted_run_carries_on_exactly`: killed at three points, then equal weights, scores and report
  - `test_comparison_worlds_open_only_after_training`: no development world is requested before the last round is finished
  - `test_pause_gives_no_verdict_and_can_continue`: with a zero-hour limit, returns `{}` with no development world requested; with the limit raised, ends equal to an uninterrupted run
  - `test_report_can_be_rebuilt_from_saved_scores`: `summarise` on `comparison.npz` equals `joint.json`
  - `test_finished_run_refuses_to_run_again`: raises `FileExistsError` and requests no world
- [ ] **Step 2: Run** `python -m pytest tests/test_joint.py -q`. Expected: import error.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run the full test suite** in parallel parts. Expected: all pass.
- [ ] **Step 5: Trial of about one minute** using training worlds for both training and comparison, killed once and continued. Expected: a report and no development world requested. Its verdict means nothing and is not used.

### Task 3: Run once and report

- [ ] **Step 1:** Confirm mains power, request keep-awake and start `mnemos joint` in the background.
- [ ] **Step 2:** After round 5, compare the measured speed with 38 to 53 per second and tell the user the expected finishing time.
- [ ] **Step 3:** When it ends, record below: the verdict exactly as the rule gives it, both leads with intervals, accuracy by arm and limit, and the lead at each quarter.
- [ ] **Step 4:** Also report, without affecting the verdict:
  - leads by seed, storage limit and question type
  - each arm against the best simple rules, which also shows whether the attempt's 6.4 points repeats on new histories without choosing the best run
- [ ] **Step 5:** Rebuild the report from `comparison.npz`, run the full test suite, run `scripts/verify_study1.py`, and confirm `test_openings.log` does not exist.

## Known limits, stated in advance

- **At 30% storage there is little to win** (0.8 points in the attempt). A 3-point average lead therefore needs about 4.5 points at 5% and 15%. This is hard, and the mark is not lowered for it.
- **All arms start from good rules.** This tests whether joint training improves them more, not whether it learns better from nothing.
- **Five seeds is few.** Resampling five seeds can make intervals somewhat too narrow, so leads by seed are shown.
- **One budget.** The result holds for about 33,600 simulations per run. The quarter-by-quarter leads show the trend, not what a larger budget would give.
- **Not covered:** learned-eviction methods (rest of P2), consolidation and updating controls (P3, P4), stage-by-stage attribution, and real data (P5).

## Result (2026-12-30): RULED OUT

200 development worlds (700 to 899), opened once, after training. 300 rounds, 33,600 simulated histories per run, 8.6 hours of training. The run was paused by the user after round 210 and carried on from the saved state.

| Lead of joint | Points | At each quarter of training |
|---|---|---|
| Over sequential | **-0.7 [-1.3, -0.1]** | +3.6, +0.4, -0.4, -0.7 |
| Over isolated | **+3.2 [+0.5, +6.1]** | +3.0, +2.6, +4.8, +3.2 |

**Verdict by the rule: Ruled out.** Joint does not lead both arms by 3.0 points, and the interval for its lead over sequential ends below 3.0. "Jointly" comes out of the thesis.

| Accuracy % | 5% | 15% | 30% | Mean | Over the simple rules |
|---|---|---|---|---|---|
| Best simple rules | 63.0 | 79.7 | 88.7 | 77.1 | |
| Isolated | 71.5 | 82.3 | 85.9 | 79.9 | +2.8 [-0.2, +5.5] |
| Sequential | 73.2 | 88.6 | 89.7 | 83.8 | **+6.7 [+6.0, +7.4]** |
| Joint | 71.3 | 88.4 | 89.7 | 83.1 | +6.0 [+5.2, +6.7] |

Reported without affecting the verdict:

| Lead of joint by seed | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Over sequential | -1.2 | +0.1 | -1.1 | -0.7 | -0.5 |
| Over isolated | -0.6 | +1.8 | +6.6 | +7.5 | +0.8 |

| Lead of joint by limit | 5% | 15% | 30% |
|---|---|---|---|
| Over sequential | -1.9 [-3.4, -0.3] | -0.2 [-0.8, +0.5] | -0.0 [-1.0, +0.8] |
| Over isolated | -0.2 [-2.0, +1.7] | +6.0 [+1.5, +12.9] | +3.8 [+0.1, +9.9] |

| Accuracy % by question type | Current | Past | Learned | Rare | Transfer | Unanswerable |
|---|---|---|---|---|---|---|
| Best simple rules | 72.2 | 75.4 | 60.8 | 77.2 | 84.9 | 87.4 |
| Isolated | 74.9 | 81.2 | 75.8 | 85.8 | 83.6 | 78.8 |
| Sequential | 79.9 | 85.2 | 77.6 | 88.6 | 85.6 | 86.0 |
| Joint | 79.4 | 84.1 | 77.0 | 87.3 | 85.8 | 84.6 |
| Joint minus sequential | -0.5 | -1.1 | -0.6 | -1.3 | +0.2 | -1.4 |

**What this does and does not show**

- **Training together gave no advantage over training in sequence.** The sequential arm was slightly ahead. That difference is under a point, so it is not a reason to claim sequential is better in any useful sense.
- **Joint was ahead early, then sequential caught up.** Part of that is by design: a quarter of the way in, sequential has trained only some of its stages.
- **The lead over isolated rests on two of five seeds.** Two isolated runs ended 10 and 13 points below the simple rules (seed 2 at 15% and seed 3 at 30%), which suggests that stages trained apart do not always work once combined. The other three seeds show leads of -0.6 to +1.8.
- **The gain over the simple rules repeated.** The attempt found +6.4 after picking the best run for each limit. Here, with no picking, sequential gives +6.7 and joint +6.0. All 15 sequential runs and 14 of 15 joint runs beat the simple rules.
- As before, almost all of that gain is at 5% and 15% storage (about +1.0 at 30%), and unanswerable questions are slightly worse than with the simple rules.
- **The arm to carry forward is sequential.** It does as well as joint and is simpler. Sequential was +3.9 [+1.1, +6.9] over isolated; that comparison was not planned in advance.
- This holds for one budget, a synthetic world and a linear controller. P2 still needs the two learned-eviction methods and the sealed test worlds.

**Checks:** the report rebuilds exactly from `comparison.npz`. A separate calculation with its own resampling gives the same leads and intervals to within 0.01 points. All 195 tests and all nine checks in `scripts/verify_study1.py` pass. `test_openings.log` does not exist. The code was reviewed only by its author.
