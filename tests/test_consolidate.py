import pytest

from mnemos.lifecycle.consolidate import (ConsolidateAction, Group, always_release, apply_consolidation, find_groups,
                                          majority_writer, never, on_recurrence, select_replay)
from mnemos.lifecycle.views import StoreView
from mnemos.memory.records import Claim, Record
from mnemos.memory.store import MemoryStore

KEY = ("migration", "works_with", None)


def tried(i, tool="flyway", extra=(), session=None):
    claims = (Claim("migration", "works_with", tool, valid_from=i, exclusive=False), *extra)
    return Record(f"r{i}", "raw", f"migration {i} worked with {tool}", claims, ("migration",), i,
                  i if session is None else session, "user", True, 0.9)


def store_with(*records):
    store = MemoryStore()
    for r in records:
        store.put(r, r.recorded_at, "new")
    return store


def view(store, time=50):
    return StoreView(store, 10_000, time)


def consolidate(store, action, writer=majority_writer, time=50):
    group, = [g for g in find_groups(view(store, time)) if g.key == KEY]
    apply_consolidation(group, action, store, writer, session=5, time=time)


def abstracts(store):
    return [r for r in store.records() if r.kind == "abstract"]


def test_writer_needs_a_strict_majority_and_marks_inference():
    assert majority_writer(KEY, [tried(1), tried(2, "liquibase")]) is None
    draft = majority_writer(KEY, [tried(1), tried(2), tried(3, "liquibase")])
    assert draft.claims[0].value == "flyway"
    assert draft.confidence == pytest.approx(0.9 * 2 / 3)
    store = store_with(tried(1), tried(2))
    consolidate(store, ConsolidateAction.ABSTRACT_KEEP)
    assert abstracts(store)[0].stated is False


def test_keep_leaves_evidence_and_release_evicts_it():
    store = store_with(tried(1), tried(2), tried(3))
    consolidate(store, ConsolidateAction.ABSTRACT_KEEP)
    assert abstracts(store)[0].evidence_ids == ("r1", "r2", "r3")
    assert len(store) == 4
    store = store_with(tried(1), tried(2), tried(3))
    consolidate(store, ConsolidateAction.ABSTRACT_RELEASE)
    only, = store.records()
    assert (only.evidence_ids, only.released_count, only.released_from, only.released_to) == ((), 3, 1, 3)


def test_evidence_with_other_facts_or_other_answers_is_not_released():
    rare = Claim("migration", "recovery_code", "7741")
    store = store_with(tried(1), tried(2, extra=(rare,)), tried(3), tried(4, "liquibase"))
    consolidate(store, ConsolidateAction.ABSTRACT_RELEASE)
    assert {r.id for r in store.records() if r.kind == "raw"} == {"r2", "r4"}
    assert abstracts(store)[0].evidence_ids == ("r2",)


def test_writer_never_sees_an_abstraction():
    seen = []

    def spy(key, records):
        seen.extend(records)
        return majority_writer(key, records)

    store = store_with(tried(1), tried(2))
    consolidate(store, ConsolidateAction.ABSTRACT_KEEP, spy)
    store.put(tried(60), 60, "new")
    consolidate(store, ConsolidateAction.ABSTRACT_KEEP, spy, time=61)
    assert {r.kind for r in seen} == {"raw"}


def test_covered_group_is_not_rewritten_but_can_release_new_evidence():
    store = store_with(tried(1), tried(2))
    consolidate(store, ConsolidateAction.ABSTRACT_RELEASE)
    store.put(tried(60), 60, "new")
    store.put(tried(61), 61, "new")
    before = abstracts(store)[0]
    consolidate(store, ConsolidateAction.ABSTRACT_RELEASE, time=62)
    after, = store.records()
    assert (after.id, after.text, after.confidence) == (before.id, before.text, before.confidence)
    assert after.released_count == 4


def test_broken_pattern_is_replaced_not_edited():
    store = store_with(tried(1), tried(2))
    consolidate(store, ConsolidateAction.ABSTRACT_KEEP)
    old = abstracts(store)[0]
    for i in range(60, 64):
        store.put(tried(i, "liquibase"), i, "new")
    group, = find_groups(view(store, 64))
    assert group.stale
    apply_consolidation(group, ConsolidateAction.ABSTRACT_KEEP, store, majority_writer, session=6, time=64)
    assert store.get(old.id).text == old.text
    assert store.get(old.id).claims[0].valid_until == 64
    assert [c.value for r in abstracts(store) for c in r.claims if c.holds_at(64)] == ["liquibase"]


def test_simple_rules():
    v = view(MemoryStore())
    fresh = Group(KEY, ("a", "b", "c"), None, False, 5)
    small = Group(KEY, ("a", "b"), None, False, 5)
    covered = Group(KEY, ("a", "b", "c"), "abs", False, 5)
    assert never(fresh, v) is ConsolidateAction.LEAVE
    rule = on_recurrence(3)
    assert [rule(g, v) for g in (fresh, small, covered)] == [
        ConsolidateAction.ABSTRACT_KEEP, ConsolidateAction.LEAVE, ConsolidateAction.LEAVE]
    assert always_release(small, v) is ConsolidateAction.ABSTRACT_RELEASE


def test_replay_mixes_new_and_old_and_repeats():
    groups = [Group((f"s{i}", "a", None), ("x", "y"), None, False, 9 if i < 10 else 3) for i in range(30)]
    picked = select_replay(groups, 8, session=9, seed=1)
    assert sum(g.newest_session == 9 for g in picked) == 4 and len(picked) == 8
    assert picked == select_replay(groups, 8, session=9, seed=1)
    assert len(select_replay(groups[:12], 8, session=9, seed=1)) == 8
    assert len(select_replay(groups[:3], 8, session=9, seed=1)) == 3
