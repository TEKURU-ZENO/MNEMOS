import json
from pathlib import Path

import numpy as np
import pytest

from mnemos.baselines.simple import CHOICES, make_rules
from mnemos.evaluation.headroom import SHARES, grade
from mnemos.evaluation.attempt import BEST
from mnemos.lifecycle.controller import History, MemorySystem, run_history
from mnemos.policy.guided import GUIDED_SIZE, guided_rules, guided_start
from mnemos.policy.linear import linear_rules, start_weights
from mnemos.policy.train import Run
from mnemos.world.splits import load_world

WORLDS = [load_world("train", 610 + i) for i in range(5)]


def test_these_are_the_best_simple_rules_on_record():
    found = Path("results/g1b/headroom.json")
    if not found.exists():
        pytest.skip("results are not kept in git")
    assert [tuple(v) for v in json.loads(found.read_text())["best_simple"].values()] == list(BEST)


@pytest.mark.parametrize("k", range(3))
def test_rule_start_matches_the_simple_rules_exactly(k):
    for w in WORLDS[:4]:
        assert np.array_equal(grade(w, guided_rules(guided_start("rule"), BEST[k]), SHARES[k]),
                              grade(w, make_rules(BEST[k]), SHARES[k]))


def test_plain_start_matches_the_old_controller():
    for w in WORLDS[:4]:
        for names, share in zip(BEST, SHARES):
            assert np.array_equal(grade(w, guided_rules(guided_start("plain"), names), share),
                                  grade(w, linear_rules(start_weights()), share))


@pytest.mark.parametrize("seed", range(4))
def test_guided_rules_keep_the_limit_and_never_look_ahead(seed):
    w, limit = WORLDS[seed], 2000
    weights = guided_start("rule") + np.random.default_rng(seed).normal(0, 0.8, GUIDED_SIZE)

    class Checked(MemorySystem):
        def end_session(self, session, time):
            super().end_session(session, time)
            assert self.store.tokens <= limit

    def go(history):
        system = Checked(guided_rules(weights, BEST[seed % 3]), limit, 256)
        return system, run_history(system, history)
    (a, answers), (b, same) = go(w.history), go(w.history)
    assert a.log.events == b.log.events and answers == same
    early = tuple(e for e in w.history.experiences if e.session < 30)
    late = tuple(e for e in WORLDS[seed + 1].history.experiences if 30 <= e.session < 35)
    c, _ = go(History("x", early + late, ()))
    end = early[-1].time
    assert [e for e in a.log.events if e.time <= end] == [e for e in c.log.events if e.time <= end]


def test_every_rule_weight_changes_behaviour():
    for i in range(70, GUIDED_SIZE):
        changed = 0
        for w in WORLDS[:3]:
            for names, share in zip(BEST, SHARES):
                off = guided_start("rule")
                off[i] = -1
                changed += not np.array_equal(grade(w, guided_rules(off, names), share),
                                              grade(w, make_rules(names), share))
        if i == 71:  # none of the best simple rules ever keeps both sides of a conflict
            assert changed == 0
        else:
            assert changed, i


def test_only_tidy_forgetting_is_supported():
    for forget in set(CHOICES["forget"]) - {"tidy"}:
        with pytest.raises(ValueError):
            guided_rules(guided_start("rule"), ("all", "trusted", "release", forget, "trusted"))


def test_start_is_for_joint_only_and_all_weights_are_searched():
    with pytest.raises(ValueError):
        Run("sequential", 0, 100, start=guided_start("rule"))
    run = Run("joint", 0, 100, start=guided_start("rule"))
    batch = np.array(run.propose())
    assert batch.shape == (16, GUIDED_SIZE) and (batch.std(axis=0) > 0).all()
    run.tell(np.arange(16.0))
    assert run.weights.shape == (GUIDED_SIZE,)
