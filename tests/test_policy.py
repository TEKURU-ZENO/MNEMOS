import hashlib

import numpy as np
import pytest

from mnemos.baselines.simple import DEFAULT, make_rules
from mnemos.evaluation.headroom import accuracy, grade
from mnemos.evaluation import pilot
from mnemos.evaluation.pilot import LONGER, TRAIN_POOL, decide, decide_longer, spread, worlds_that_fit
from mnemos.lifecycle.controller import History, MemorySystem, run_history
from mnemos.policy.linear import FEATURES, SIZE, SLICES, linear_rules, start_weights
from mnemos.policy.train import ARMS, STAGES, Run
from mnemos.world.splits import load_world

WORLDS = [load_world("train", 600 + i) for i in range(6)]


def random_weights(seed):
    return start_weights() + np.random.default_rng(seed).normal(0, 0.8, SIZE)


def test_start_behaves_like_the_plain_defaults():
    start, plain = linear_rules(start_weights()), make_rules(DEFAULT)
    gap = [accuracy(grade(w, start, s)) - accuracy(grade(w, plain, s)) for w in WORLDS for s in (0.05, 0.15, 0.3)]
    assert abs(np.mean(gap)) < 0.04


@pytest.mark.parametrize("seed", range(4))
def test_learned_rules_keep_the_limit_repeat_exactly_and_never_look_ahead(seed):
    rules, w, limit = linear_rules(random_weights(seed)), WORLDS[seed], 2000

    class Checked(MemorySystem):
        def end_session(self, session, time):
            super().end_session(session, time)
            assert self.store.tokens <= limit

    def go(history):
        system = Checked(linear_rules(random_weights(seed)), limit, 256)
        return system, run_history(system, history)
    (a, answers), (b, same) = go(w.history), go(w.history)
    assert a.log.events == b.log.events and answers == same
    cut = 30
    other = WORLDS[seed + 1].history
    early = tuple(e for e in w.history.experiences if e.session < cut)
    late = tuple(e for e in other.experiences if e.session >= cut and e.session < cut + 5)
    c, _ = go(History("x", early + late, ()))
    end = early[-1].time
    assert [e for e in a.log.events if e.time <= end] == [e for e in c.log.events if e.time <= end]


def test_every_weight_block_changes_behaviour():
    for stage, part in SLICES.items():
        changed = 0
        for seed in range(6):
            w = start_weights()
            w[part] += np.random.default_rng(seed).normal(0, 1.5, part.stop - part.start)
            changed += not np.array_equal(grade(WORLDS[0], linear_rules(w), 0.05),
                                          grade(WORLDS[0], linear_rules(start_weights()), 0.05))
        assert changed, stage


@pytest.mark.parametrize("arm", ARMS)
def test_arms_use_equal_budgets_touch_the_right_weights_and_learn(arm):
    goal = np.random.default_rng(5).normal(0, 0.5, SIZE) + start_weights()
    run, asked, visits = Run(arm, 0, 100), 0, []
    for step in range(100):
        batch = run.propose()
        moved = {s for s in STAGES if any(not np.array_equal(w[SLICES[s]], (start_weights() if arm == "isolated"
                                          else run.weights)[SLICES[s]]) for w in batch)}
        visits.append(moved)
        asked += len(batch)
        run.tell(np.array([-np.sum((w - goal) ** 2) for w in batch]))
    assert asked == 1600
    assert all(len(v) == (5 if arm == "joint" else 1) for v in visits)
    if arm == "sequential":
        assert [next(iter(v)) for v in visits[::10]] == [*STAGES, *STAGES]
    assert np.sum((run.weights - goal) ** 2) < 0.6 * np.sum((start_weights() - goal) ** 2)


@pytest.mark.parametrize("arm, fingerprint", [
    ("isolated", "a4005d0ff9fa890f0eb35cd224ca240523b3f550346429a7313a9f58ada5b220"),
    ("sequential", "733f1620409ff36b70a74f501bc69ae116bc7106ace4ded2c720cb7240ef22b9"),
    ("joint", "1655ea0bead370b000d206af0865b9eff0fa232c0e60925ef2c0cc605127b663")])
def test_old_runs_are_unchanged(arm, fingerprint):
    """Taken before the trainer learned to use other starting points and steps."""
    run = Run(arm, 0, 20)
    for _ in range(20):
        run.tell(np.array([-np.sum((w - 0.3) ** 2) for w in run.propose()]))
    assert hashlib.sha256((np.round(run.weights, 10) + 0.0).tobytes()).hexdigest() == fingerprint


def test_rounds_must_split_evenly():
    with pytest.raises(ValueError):
        Run("joint", 0, 55)


def test_decision_rule():
    assert decide((0.02, 0.0, 0.05), 0.0) == "Go"
    assert decide((0.0, -0.01, 0.01), 0.002) == "No-go"
    assert decide((0.0, -0.01, 0.01), 0.02) == "Unclear"
    assert decide((0.005, -0.02, 0.04), 0.0) == "Unclear"
    assert decide((0.02, 0.01, 0.029), 0.0) == "Unclear"


def test_spread_widens_when_seeds_disagree():
    rng = np.random.default_rng(0)
    agree = rng.normal(0, 0.05, (3, 100))
    differ = agree + np.array([[-0.1], [0], [0.1]])
    assert np.diff(spread(differ, 1000)[1:]) > 2 * np.diff(spread(agree, 1000)[1:])


def test_budget_follows_speed_within_bounds():
    assert worlds_that_fit(20, 2700, 100, 144) == 3
    assert worlds_that_fit(0, 2700, 100, 144) == 2 and worlds_that_fit(500, 2700, 100, 144) == 6


def test_longer_rule():
    assert decide_longer((0.04, -0.01, 0.07), [0.2, 0.1, 0.045, 0.04]) == "Holds"
    assert decide_longer((0.04, 0.02, 0.07), [0.2, 0.1, 0.06, 0.04]) == "Not settled"  # still shrinking
    assert decide_longer((0.02, -0.01, 0.05), [0.2, 0.1, 0.02, 0.02]) == "Not settled"
    assert decide_longer((0.01, -0.01, 0.029), [0.2, 0.1, 0.02, 0.01]) == "Gone"


def test_longer_run_uses_fresh_worlds_once():
    pool = LONGER["train_pool"]
    assert not set(pool) & set(TRAIN_POOL) and len(pool) >= LONGER["rounds"] * pilot.MOST
    assert LONGER["first"] >= 500 and not set(LONGER["seeds"]) & {0, 1, 2}


class Here:
    """Stands in for the process pool; can fail part-way like a computer losing power."""

    def __init__(self, calls=10**9):
        self.calls = calls

    def map(self, f, tasks, chunksize=1):
        self.calls -= 1
        if self.calls < 0:
            raise KeyboardInterrupt
        return [f(t) for t in tasks]


def test_an_interrupted_run_carries_on_exactly(tmp_path, monkeypatch):
    def score(task):  # right answers and questions asked, better near a hidden goal
        goal = start_weights() + 0.5
        return np.array([[[100 / (1 + np.sum((task[2] - goal) ** 2)) + task[1] % 7, 200.0]]])
    monkeypatch.setattr(pilot, "_grades", score)
    monkeypatch.setattr(pilot, "worlds_that_fit", lambda *a: 2)
    args = (40, (3, 4), 1e6)
    arms = ("sequential", "joint")
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    whole, used, done = pilot.train(Here(), *args, tmp_path / "a", arms)
    with pytest.raises(KeyboardInterrupt):
        pilot.train(Here(27), *args, tmp_path / "b", arms)
    np.random.seed(999)  # a new process starts with a different state
    again, used_again, done_again = pilot.train(Here(), *args, tmp_path / "b", arms)
    assert done and done_again and used == used_again == [2] * 40
    assert whole.keys() == again.keys() and len(whole) == 2 * 2 * 4
    assert all(np.array_equal(whole[k], again[k]) for k in whole)
    with pytest.raises(ValueError):
        pilot.train(Here(), 50, (3, 4), 1e6, tmp_path / "b", arms)
