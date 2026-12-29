import json
from pathlib import Path

import numpy as np
import pytest

from mnemos.baselines.simple import CHOICES, make_rules
from mnemos.evaluation.headroom import SHARES, grade
from mnemos.evaluation.attempt import BEST
from mnemos.lifecycle.controller import History, MemorySystem, run_history
from mnemos.policy.guided import GUIDED_SIZE, guided_rules, guided_start
from mnemos.policy.linear import SIZE, linear_rules, start_weights
from mnemos.policy.train import ARMS, STAGES, Run, parts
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


RULE = guided_start("rule")


def scored(run, rounds, goal=0.3):
    """Every batch of proposals, with candidates near `goal` scoring best."""
    batches = []
    for _ in range(rounds):
        batches.append((run._stage(), run.weights, np.array(run.propose())))
        run.tell(-((batches[-1][2] - goal) ** 2).sum(axis=1))
    return batches


@pytest.mark.parametrize("size", (SIZE, GUIDED_SIZE))
def test_parts_cover_every_weight_once(size):
    found = parts(size)
    assert np.array_equal(np.sort(np.concatenate([found[s] for s in STAGES])), np.arange(size))
    assert np.array_equal(found["all"], np.arange(size))
    if size == GUIDED_SIZE:
        assert [len(found[s]) for s in STAGES] == [14, 14, 20, 16, 13]
        assert [list(found[s][found[s] >= SIZE]) for s in STAGES] == [[70], [71, 72], [73, 74], [75], [76]]


def test_parts_rejects_other_sizes():
    with pytest.raises(ValueError):
        parts(GUIDED_SIZE + 1)


@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_moves_its_own_stage_including_rule_weights(arm):
    seen = set()
    for stage, before, batch in scored(Run(arm, 0, 20, start=RULE), 20):
        moved = (batch != (RULE if arm == "isolated" else before)).all(axis=0)
        still = (batch == (RULE if arm == "isolated" else before)).all(axis=0)
        assert np.array_equal(np.flatnonzero(moved), parts(GUIDED_SIZE)[stage])
        assert still.sum() == GUIDED_SIZE - moved.sum()
        seen.add(stage)
    assert seen == ({"all"} if arm == "joint" else set(STAGES))


def test_isolated_combines_stages_that_never_saw_each_other():
    run = Run("isolated", 0, 100, start=RULE)
    for stage, _, batch in scored(run, 100):
        others = np.setdiff1d(np.arange(GUIDED_SIZE), parts(GUIDED_SIZE)[stage])
        assert (batch[:, others] == RULE[others]).all()
    assert (run.weights != RULE).all()


def test_each_stage_uses_its_own_step():
    steps = {s: 0.1 * (i + 1) for i, s in enumerate(STAGES)} | {"all": 0.05}
    joint = Run("joint", 0, 20, start=RULE, step=steps)
    joint.propose()
    assert joint._searches["all"].sigma0 == 0.05
    for arm in ("isolated", "sequential"):
        run, widths = Run(arm, 0, 20, start=RULE, step=steps), []
        for _ in range(20):
            stage = run._stage()
            batch = run.propose()
            widths.append((stage, run._searches[stage].sigma0))
            run.tell(-(np.array(batch) ** 2).sum(axis=1))
        assert widths[0] == ("encode", steps["encode"])
        half = 2 if arm == "sequential" else 1
        assert all(w == steps[s] for s, w in widths[:10])
        assert all(w == steps[s] / half for s, w in widths[10:])
