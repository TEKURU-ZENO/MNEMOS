"""Properties that must hold for any rules, or the experiments mean nothing."""
from dataclasses import replace
from itertools import product

import pytest

from mnemos.evaluation.random_history import random_history
from mnemos.lifecycle.consolidate import always_release, majority_writer, never, on_recurrence
from mnemos.lifecycle.controller import History, MemorySystem, Rules, run_history
from mnemos.lifecycle.encode import skip_chatter
from mnemos.lifecycle.forget import random_priority, recency, role_recency
from mnemos.lifecycle.retrieve import keyword_entity
from mnemos.lifecycle.update import append_only, latest_wins, reliable_latest

SEEDS = range(20)
LIMIT = 700
COMBINATIONS = [
    pytest.param(Rules(skip_chatter, update, consolidate, forget, keyword_entity, majority_writer), id=name)
    for (name, update, consolidate, forget) in (
        (f"{u}-{c}-{f}", ur, cr, fr) for (u, ur), (c, cr), (f, fr) in product(
            {"append": append_only, "latest": latest_wins, "reliable": reliable_latest}.items(),
            {"never": never, "recur": on_recurrence(3), "release": always_release}.items(),
            {"recency": recency, "role": role_recency("user", 3), "random": random_priority(1)}.items()))
]


class Checked(MemorySystem):
    """Checks storage after every session, not only at the end."""

    def end_session(self, session, time):
        super().end_session(session, time)
        assert self.store.tokens <= self.storage_limit
        assert self.store.tokens == sum(r.cost for r in self.store.records())


def run(rules, history, limit=LIMIT):
    system = Checked(rules, limit)
    return system, run_history(system, history)


@pytest.mark.parametrize("rules", COMBINATIONS)
def test_limit_lineage_replay_and_repeatability(rules):
    for seed in SEEDS:
        history = random_history(seed)
        system, answers = run(rules, history)
        live = {r.id: r for r in system.store.records()}
        assert system.log.rebuild() == live
        linked = {}
        for e in system.log.events:
            if e.op == "put" and e.reason in ("consolidate", "evidence linked"):
                linked.setdefault(e.record_id, set()).update(e.record.evidence_ids)
        for r in live.values():
            if r.kind == "abstract":
                assert all(live[i].kind == "raw" for i in r.evidence_ids)
                assert len(r.evidence_ids) + r.released_count == len(linked[r.id]) >= 2
        again, same = run(rules, history)
        assert (again.log.events, same) == (system.log.events, answers)


@pytest.mark.parametrize("rules", COMBINATIONS)
def test_no_future_sight(rules):
    for seed in SEEDS:
        past = random_history(seed, sessions=10)
        histories = []
        for other, extra in ((seed + 100, 3), (seed + 200, 6)):
            future = random_history(other, sessions=extra, start=10)
            histories.append(History("h", past.experiences + future.experiences, past.queries + future.queries))
        end = past.experiences[-1].time
        (a, seen_a), (b, seen_b) = (run(rules, h) for h in histories)
        assert [e for e in a.log.events if e.time <= end] == [e for e in b.log.events if e.time <= end]
        assert {q.id: seen_a[q.id] for q in past.queries} == {q.id: seen_b[q.id] for q in past.queries}
        assert a.log.events != b.log.events


def test_the_stress_histories_exercise_every_path():
    """Guards against the checks above passing because nothing happened."""
    rules = Rules(skip_chatter, reliable_latest, always_release, recency, keyword_entity, majority_writer)
    reasons, records = set(), []
    for seed in SEEDS:
        system, _ = run(rules, random_history(seed))
        reasons |= {(e.op, e.reason) for e in system.log.events}
        records += [e.record for e in system.log.events if e.record]
    assert reasons >= {("skip", "encode"), ("put", "update"), ("put", "consolidate"), ("put", "evidence linked"),
                       ("put", "pattern replaced"), ("evict", "over the limit"),
                       ("evict", "released after consolidation")}
    claims = [c for r in records for c in r.claims]
    assert any(not c.believed for c in claims) and any(c.except_contexts for c in claims)
    assert any(c.valid_until is not None for c in claims)


def test_views_cannot_write_or_reach_the_log():
    system = MemorySystem(replace(COMBINATIONS[0].values[0]), LIMIT)
    view = system._view()
    with pytest.raises(AttributeError):
        view.limit = 10
    public = {n for n in dir(view) if not n.startswith("_")}
    assert public == {"claims_about", "get", "limit", "mentions", "records", "time", "tokens", "trust"}
