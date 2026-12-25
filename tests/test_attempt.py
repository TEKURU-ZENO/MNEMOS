import json

import numpy as np
import pytest

from mnemos.evaluation import attempt
from mnemos.evaluation.attempt import ATTEMPT, choose, halfway, verdict
from mnemos.evaluation.pilot import LONGER, TRAIN_POOL
from mnemos.policy.guided import guided_start

SMALL = {"rounds": 20, "validation": range(400, 404), "comparison": range(600, 604), "old": None}


class Here:
    """Stands in for the process pool. Notes every world asked for, and can fail like a computer losing power."""

    def __init__(self, calls=10**9):
        self.calls, self.asked = calls, []

    def map(self, f, tasks, chunksize=1):
        self.calls -= 1
        if self.calls < 0:
            raise KeyboardInterrupt
        self.asked += [(t[0], t[1]) for t in tasks]
        return [f(t) for t in tasks]


def scores(simple, learned):
    """A stand-in for running histories. Learned weights do better the further they move from the rule start."""
    def fake(task):
        split, index, k, names, weights = task
        right = simple if weights is None else learned(weights)
        return np.array([[100 * right + index % 3, 200.0]])
    return fake


def moved(weights):
    return min(1.0, 0.5 + 0.1 * np.linalg.norm(weights - guided_start("rule")))


@pytest.fixture(autouse=True)
def fixed_speed(monkeypatch):
    monkeypatch.setattr(attempt, "worlds_that_fit", lambda *a: 2)


def test_verdict():
    assert verdict((0.05, 0.03, 0.07)) == "Pass"
    assert verdict((0.049, 0.03, 0.07)) == "Stop"
    assert verdict((0.06, -0.001, 0.12)) == "Stop"


def test_halfway():
    assert halfway(0.02) and not halfway(0.0199)


def test_choose_prefers_the_simple_rules_on_a_tie():
    assert choose({"a": 0.8, "b": 0.7}, 0.8) == "simple"
    assert choose({"a": 0.81}, 0.8) == "a"
    assert choose({"a": 0.81, "b": 0.9}, 0.8) == "b"


def test_the_commitment_is_what_the_plan_says():
    assert ATTEMPT["rounds"] == 300 and ATTEMPT["minutes"] == 105
    assert ATTEMPT["comparison"] == range(600, 700) and ATTEMPT["validation"] == range(400, 500)
    assert [(k, kind) for k, kind, _ in ATTEMPT["runs"]] == (
        [(0, "plain"), (0, "rule")] * 2 + [(1, "plain"), (1, "rule")] * 2 + [(2, "rule")] * 2)
    assert len(set(ATTEMPT["runs"])) == 10


def test_worlds_do_not_overlap():
    pool = set(ATTEMPT["train_pool"])
    assert not pool & (set(TRAIN_POOL) | set(LONGER["train_pool"]))
    assert not set(ATTEMPT["validation"]) & set(ATTEMPT["comparison"])
    assert len(pool) >= ATTEMPT["rounds"] * attempt.MOST


def test_interrupted_attempt_carries_on_exactly(tmp_path, monkeypatch):
    monkeypatch.setattr(attempt, "_grades", scores(0.2, moved))
    whole = attempt.run(tmp_path / "a", pool=Here(), **SMALL)
    for calls in (7, 10, 5):  # one during the first half, then one at the halfway check, then one after it
        with pytest.raises(KeyboardInterrupt):
            attempt.run(tmp_path / "b", pool=Here(calls), **SMALL)
        np.random.seed(999)
    again = attempt.run(tmp_path / "b", pool=Here(), **SMALL)
    for r in (whole, again):
        r.pop("minutes")
    assert whole == again and whole["rounds_done"] == 20 and whole["outcome"] in ("Pass", "Stop")
    a, b = np.load(tmp_path / "a" / "weights.npz"), np.load(tmp_path / "b" / "weights.npz")
    assert len(a.files) == 10 and all(np.array_equal(a[n], b[n]) for n in a.files)


def test_time_limit_still_gives_a_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(attempt, "_grades", scores(0.2, moved))
    r = attempt.run(tmp_path, pool=Here(), **{**SMALL, "minutes": 0})
    assert r["rounds_done"] == 1 and r["outcome"] == "Pass"


def test_halfway_stop_never_opens_comparison_worlds(tmp_path, monkeypatch):
    monkeypatch.setattr(attempt, "_grades", scores(0.9, lambda w: 0.3))
    pool = Here()
    r = attempt.run(tmp_path, pool=pool, **SMALL)
    assert r["outcome"] == "Stop" and r["stopped_halfway"] and r["rounds_done"] == 10
    assert not {i for split, i in pool.asked if split == "dev"} & set(range(600, 700))
    assert json.loads((tmp_path / "attempt.json").read_text())["outcome"] == "Stop"


def test_comparison_worlds_are_only_opened_after_training_and_choosing(tmp_path, monkeypatch):
    monkeypatch.setattr(attempt, "_grades", scores(0.2, moved))
    pool = Here()
    attempt.run(tmp_path, pool=pool, **SMALL)
    first = pool.asked.index(("dev", 600))
    assert all(split == "dev" and i in range(600, 604) for split, i in pool.asked[first:])


def test_simple_rules_are_used_where_nothing_beats_them(tmp_path, monkeypatch):
    def fake(task):  # learning only helps at the first limit
        right = 0.5 if task[4] is None else 0.9 if task[2] == 0 else 0.4
        return np.array([[100 * right + task[1] % 3, 200.0]])
    monkeypatch.setattr(attempt, "_grades", fake)
    r = attempt.run(tmp_path, pool=Here(), **SMALL)
    assert r["chosen"][1:] == ["simple", "simple"] and r["chosen"][0] != "simple"
    assert np.allclose(r["lead_by_limit"], [0.2, 0, 0]) and r["outcome"] == "Pass"


def test_finished_attempt_refuses_to_run_again(tmp_path, monkeypatch):
    monkeypatch.setattr(attempt, "_grades", scores(0.2, moved))
    attempt.run(tmp_path, pool=Here(), **SMALL)
    pool = Here()
    with pytest.raises(FileExistsError):
        attempt.run(tmp_path, pool=pool, **SMALL)
    assert not pool.asked


def test_changed_settings_cannot_continue_an_old_run(tmp_path, monkeypatch):
    monkeypatch.setattr(attempt, "_grades", scores(0.2, moved))
    with pytest.raises(KeyboardInterrupt):
        attempt.run(tmp_path, pool=Here(3), **SMALL)
    with pytest.raises(ValueError):
        attempt.run(tmp_path, pool=Here(), **{**SMALL, "comparison": range(700, 704)})
