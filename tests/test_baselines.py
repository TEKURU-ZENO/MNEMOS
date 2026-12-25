from dataclasses import replace

import numpy as np
import pytest

from mnemos.baselines.hindsight import HindsightForget, HindsightReader
from mnemos.baselines.simple import CHOICES, DEFAULT, STAGES, make_rules, skip_known, tidy
from mnemos.evaluation.headroom import accuracy, choose, grade, interaction_share, interval
from mnemos.lifecycle.controller import MemorySystem, run_history
from mnemos.lifecycle.views import StoreView
from mnemos.memory.records import Claim, Experience, Record
from mnemos.memory.store import MemoryStore
from mnemos.policy.features import NAMES, record_features
from mnemos.world.splits import load_world

W = load_world("train", 500)
SIMPLE = make_rules(DEFAULT)
SEEN = replace(make_rules(("all", "append", "never", "recency", "keyword")), forget=HindsightForget(W))


def rec(i, value="python", confidence=0.9, text="note", claims=None):
    claims = (Claim("asha", "language", value, valid_from=i),) if claims is None else claims
    return Record(f"r{i}", "raw", text, claims, ("asha",) if claims else (), i, i, "user", True, confidence)


def store_with(*records):
    store = MemoryStore()
    for r in records:
        store.put(r, r.recorded_at, "new")
    return store


def test_tidy_drops_chatter_then_rumours_then_repeats_then_old_facts():
    view = StoreView(store_with(rec(1, "rust"), rec(2), rec(3), rec(4, "cobol", 0.3), rec(5, claims=()),
                                rec(6, "go", text="Important, remember this: go")), 100, 9)
    assert sorted((r.id for r in view.records()), key=lambda i: tidy(view.get(i), view)) == [
        "r5", "r4", "r2", "r1", "r3", "r6"]


def test_skip_known_stores_news_and_pattern_evidence_only():
    view = StoreView(store_with(rec(1)), 1000, 5)
    def told(value, confidence=0.9, **kw):
        return Experience("e", 1, 5, "user", "x", (Claim("asha", "language", value, **kw),), confidence=confidence)
    assert not skip_known(told("python"), view)
    assert skip_known(told("rust"), view) and skip_known(told("python", exclusive=False), view)
    assert not skip_known(told("rust", 0.3), view)


@pytest.mark.parametrize("share", [0.05, 0.3])
def test_hindsight_respects_the_limit_and_beats_simple_rules(share):
    limit = int(W.raw_tokens * share)

    class Checked(HindsightReader):
        def end_session(self, session, time):
            super().end_session(session, time)
            assert self.store.tokens <= limit

    run_history(Checked(W.questions, SEEN, limit, 256), W.history)
    simple, stored, read_well, both = (accuracy(grade(W, r, share, h)) for r, h in
                                       ((SIMPLE, False), (SEEN, False), (SIMPLE, True), (SEEN, True)))
    assert both >= max(stored, read_well) and min(stored, read_well) > simple


def test_hindsight_with_unlimited_storage_is_always_right():
    assert accuracy(grade(W, SEEN, 10.0, True)) == 1.0


def test_features_are_finite_and_ignore_the_future():
    system = MemorySystem(SIMPLE, 3000, 256, keep_log=False)
    for e in W.history.experiences[:80]:
        system.observe(e)
    rows = np.array([record_features(r, system._view()) for r in system.store.records()])
    assert rows.shape[1] == len(NAMES) and np.isfinite(rows).all()


def test_choices_from_a_table_where_stages_depend_on_each_other():
    from itertools import product
    scores = {n: 0.0 for n in product(*(CHOICES[s] for s in STAGES))}
    pair = ("all", "latest", "release", "tidy", "keyword")
    scores[pair] = 1.0
    picked = choose(scores)
    assert picked["joint"] == pair and picked["isolated"] != pair


def test_interval_covers_the_mean_and_shrinks_with_more_worlds():
    x = np.random.default_rng(0).normal(0.05, 0.1, 400)
    small, large = interval(x[:40]), interval(x)
    assert small[1] < small[0] < small[2] and large[2] - large[1] < small[2] - small[1]


def test_mentions_follow_changes():
    store = store_with(rec(1), rec(2))
    store.put(rec(2, "rust"), 3, "update")
    assert store.mentions("asha") == 2
    store.evict("r1", 4, "x")
    assert store.mentions("asha") == 1


def test_interaction_share_separates_additive_from_dependent_stages():
    a, b = np.arange(3.0).reshape(3, 1, 1, 1, 1), np.arange(2.0).reshape(1, 1, 2, 1, 1)
    assert interaction_share(a + b + np.zeros((3, 2, 2, 2, 2)))["stages depending on each other"] == pytest.approx(0)
    assert interaction_share((a - 1) * (b - 0.5) + np.zeros((3, 2, 2, 2, 2)))[
        "stages depending on each other"] == pytest.approx(1)


def test_trust_follows_agreement_with_others():
    store = store_with(rec(1))
    for i in range(6):
        store.note_source("tom", (Claim("asha", "language", "cobol", valid_from=5),))
        store.note_source("lena", (Claim("asha", "language", "python", valid_from=5),))
        store.note_source("user", (Claim("asha", "language", "rust", valid_from=5),))  # only itself to compare with
    assert store.trust("tom") < 0.35 < store.trust("new") == store.trust("user") < store.trust("lena")


def test_time_aware_search_prefers_what_held_then():
    from mnemos.baselines.simple import time_aware
    from mnemos.lifecycle.retrieve import Query
    old = rec(100, claims=(Claim("asha", "language", "python", valid_from=100, valid_until=900),))
    view = StoreView(store_with(old, rec(900, "rust")), 1000, 2000)
    now = time_aware(Query("q", 20, 2000, "What is asha language?", ("asha",)), view)
    then = time_aware(Query("q", 20, 2000, "What was asha language back in session 5?", ("asha",)), view)
    assert now["r900"] > now["r100"] and then["r100"] > then["r900"]


def test_asking_with_every_search_rule_at_once_matches_asking_one_at_a_time():
    from mnemos.evaluation.headroom import _table
    names = [("trusted", "trusted", "release", "tidy", r) for r in CHOICES["retrieve"]]
    together = _table(("train", 500, names))
    assert (together == np.array([[grade(W, make_rules(n), s) for s in (0.05, 0.15, 0.30)] for n in names])).all()
