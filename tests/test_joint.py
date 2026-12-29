import json

import numpy as np
import pytest

from mnemos.evaluation import joint
from mnemos.evaluation.attempt import ATTEMPT, BEST
from mnemos.evaluation.joint import JOINT, STEPS, summarise, verdict
from mnemos.evaluation.pilot import LONGER, TRAIN_POOL, spread
from mnemos.policy.guided import guided_start

SMALL = {"rounds": 20, "seeds": (0, 1), "worlds": 2, "comparison": range(700, 704)}
RUNS = 3 * 3 * 2  # arms, limits, seeds


class Here:
    """Stands in for the process pool. Notes every batch of tasks, and can fail like a computer losing power."""

    def __init__(self, calls=10**9):
        self.calls, self.batches = calls, []

    def map(self, f, tasks, chunksize=1):
        self.calls -= 1
        if self.calls < 0:
            raise KeyboardInterrupt
        self.batches.append(list(tasks))
        return [f(t) for t in tasks]

    def asked(self, split):
        return {t[1] for batch in self.batches for t in batch if t[0] == split}


@pytest.fixture(autouse=True)
def no_simulation(monkeypatch):
    """Weights further from the simple rules do better, by an amount that depends on the world."""
    def fake(task):
        split, index, k, names, weights = task
        right = 0.5 if weights is None else min(1.0, 0.5 + 0.1 * np.linalg.norm(weights - guided_start("rule")))
        return np.array([[60 * right + index % 3, 100.0], [40 * right, 60.0]])
    monkeypatch.setattr(joint, "_grades", fake)
    monkeypatch.setattr(joint, "spread", lambda x: spread(x, draws=200))  # the real one is slow and has its own test


@pytest.mark.parametrize("sequential, isolated, leads, expected", [
    ((.03, .01, .05), (.06, .04, .08), [.03] * 4, "Holds"),
    ((.04, .02, .06), (.06, .04, .08), [.10, .08, .055, .04], "Not shown"),
    ((.04, .02, .06), (.029, .01, .05), [.04] * 4, "Not shown"),
    ((.04, -.001, .08), (.06, .04, .08), [.04] * 4, "Not shown"),
    ((.04, .02, .06), (.06, -.001, .12), [.04] * 4, "Not shown"),
    ((.01, -.01, .029), (.06, .04, .08), [.01] * 4, "Ruled out"),
    ((.04, .02, .06), (.01, -.01, .029), [.04] * 4, "Ruled out")])
def test_verdict(sequential, isolated, leads, expected):
    assert verdict(sequential, isolated, leads) == expected


def test_the_commitment_is_what_the_plan_says():
    assert JOINT == dict(arms=("isolated", "sequential", "joint"), seeds=(0, 1, 2, 3, 4), rounds=300, worlds=7,
                         train_pool=range(17_000, 20_000), comparison=range(700, 900))
    assert STEPS == {"all": .05, "encode": .1, "update": .4, "consolidate": .4, "forget": .1, "retrieve": .1}
    assert joint.HOURS == 12


def test_worlds_are_fresh():
    pool = set(JOINT["train_pool"])
    assert not pool & (set(TRAIN_POOL) | set(LONGER["train_pool"]) | set(ATTEMPT["train_pool"]))
    assert not set(JOINT["comparison"]) & (set(ATTEMPT["comparison"]) | set(ATTEMPT["validation"]))
    for s in JOINT["seeds"]:
        order = joint.training_order(s, JOINT["train_pool"], 300, 7)
        assert len(order) == len(set(order.tolist())) == 2100 and set(order.tolist()) <= pool


def test_arms_get_identical_histories_and_budgets(tmp_path):
    pool = Here()
    joint.run(tmp_path, pool=pool, **SMALL)
    used = {0: [], 1: []}
    for batch in pool.batches[:20]:
        assert len(batch) == RUNS * 16 * 2 and {t[0] for t in batch} == {"train"}
        assert all(t[3] == BEST[t[2]] for t in batch)
        for seed, part in enumerate(np.split(np.array([t[1] for t in batch]), 2)):  # runs are ordered by seed
            per_candidate = part.reshape(9 * 16, 2)
            assert (per_candidate == per_candidate[0]).all()
            used[seed] += per_candidate[0].tolist()
        limits = np.array([t[2] for t in batch]).reshape(2, 3, 3, 16, 2)  # seed, limit, arm, candidate, world
        assert all((limits[:, k] == k).all() for k in range(3))
    assert all(len(set(u)) == 40 for u in used.values()) and used[0] != used[1]


def test_searches_differ_between_runs_but_all_start_from_the_simple_rules(tmp_path):
    pool = Here()
    joint.run(tmp_path, pool=pool, **SMALL)
    first = np.array([t[4] for t in pool.batches[0]]).reshape(RUNS, 16, 2, -1)[:, :, 0]
    assert len({x.tobytes() for x in first}) == RUNS
    assert abs(first.mean(axis=1) - guided_start("rule")).max() < 0.5
    # joint moves everything a little, the others move their first stage by its own step
    moved = (first != guided_start("rule")).any(axis=1).sum(axis=1).reshape(2, 3, 3)
    assert (moved == [14, 14, 77]).all()


def read(folder):
    return (json.loads((folder / "joint.json").read_text()), dict(np.load(folder / "weights.npz")),
            dict(np.load(folder / "comparison.npz")))


def same(a, b):
    a[0].pop("hours"), b[0].pop("hours")
    return a[0] == b[0] and all(x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x)
                                for x, y in zip(a[1:], b[1:]))


def test_interrupted_run_carries_on_exactly(tmp_path):
    joint.run(tmp_path / "a", pool=Here(), **SMALL)
    for calls in (7, 8, 10):  # twice while training, then while comparing
        with pytest.raises(KeyboardInterrupt):
            joint.run(tmp_path / "b", pool=Here(calls), **SMALL)
        np.random.seed(999)  # a new process starts with a different state
    last = Here()
    joint.run(tmp_path / "b", pool=last, **SMALL)
    assert not last.asked("train")  # all training was already saved
    assert same(read(tmp_path / "a"), read(tmp_path / "b"))


def test_comparison_worlds_open_only_after_training(tmp_path):
    pool = Here()
    joint.run(tmp_path, pool=pool, **SMALL)
    assert all({t[0] for t in b} == {"train"} for b in pool.batches[:20])
    assert all({t[0] for t in b} == {"dev"} for b in pool.batches[20:])
    assert pool.asked("dev") == set(range(700, 704))


def test_pause_gives_no_verdict_and_can_continue(tmp_path):
    joint.run(tmp_path / "a", pool=Here(), **SMALL)
    pool = Here()
    assert joint.run(tmp_path / "b", pool=pool, hours=0, **SMALL) == {}
    assert not pool.asked("dev") and not (tmp_path / "b" / "joint.json").exists()
    joint.run(tmp_path / "b", pool=Here(), hours=1, **SMALL)
    assert same(read(tmp_path / "a"), read(tmp_path / "b"))


def test_report_can_be_rebuilt_from_saved_scores(tmp_path):
    joint.run(tmp_path, pool=Here(), **SMALL)
    report, weights, raw = read(tmp_path)
    again = summarise(raw["grades"], raw["simple"])
    assert again == {k: report[k] for k in again} and report["verdict"] == again["verdict"]
    assert raw["grades"].shape == (3, 2, 3, 4, 4, 2, 2) and raw["simple"].shape == (3, 4, 2, 2)
    assert len(weights) == 3 * 2 * 3 * 4


def test_summary_puts_every_number_in_the_right_place():
    share = np.zeros((3, 2, 3, 4))  # arm, seed, limit, quarter
    share[0], share[1], share[2] = 0.60, 0.66, 0.70
    share[2, :, :, 0] = 0.80       # joint led by more after a quarter of training
    share[2, 1] += 0.02            # its second seed is better
    share[:, :, 2] += 0.10         # the largest limit is easier for all
    right = np.repeat(share[..., None, None], 5, axis=-2) * 100
    grades = np.stack([right, np.full_like(right, 100.0)], axis=-1)
    simple = np.stack([np.full((3, 5, 1), 55.0), np.full((3, 5, 1), 100.0)], axis=-1)
    r = summarise(grades, simple)
    assert np.allclose(r["accuracy"]["joint"], [0.71, 0.71, 0.81])
    assert np.isclose(r["lead"]["sequential"][0], 0.05) and np.isclose(r["lead"]["isolated"][0], 0.11)
    assert np.allclose(r["lead_by_quarter"]["sequential"], [0.15, 0.05, 0.05, 0.05])
    assert np.allclose(r["lead_by_seed"]["sequential"], [0.04, 0.06])
    assert np.allclose([x[0] for x in r["over_simple_by_limit"]["joint"]], [0.16, 0.16, 0.26])
    assert r["verdict"] == "Holds"


def test_finished_run_refuses_to_run_again(tmp_path):
    joint.run(tmp_path, pool=Here(), **SMALL)
    pool = Here()
    with pytest.raises(FileExistsError):
        joint.run(tmp_path, pool=pool, **SMALL)
    assert not pool.batches


def test_changed_settings_cannot_continue_an_old_run(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        joint.run(tmp_path, pool=Here(6), **SMALL)
    with pytest.raises(ValueError):
        joint.run(tmp_path, pool=Here(), **{**SMALL, "worlds": 3})
