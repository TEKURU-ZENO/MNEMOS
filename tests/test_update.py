from dataclasses import replace

from mnemos.lifecycle.update import (UpdateAction, append_only, apply_update, find_conflicts, latest_wins,
                                     reliable_latest)
from mnemos.lifecycle.encode import skip_chatter, store_all
from mnemos.lifecycle.views import StoreView
from mnemos.memory.records import Claim, Experience, Record
from mnemos.memory.store import MemoryStore


def add(store, id, time, claims, rule=latest_wins, confidence=1.0, learned=None):
    learned = time if learned is None else learned
    claims = tuple(replace(c, valid_from=time) for c in claims)
    rec = Record.from_experience(Experience(id, learned, learned, "user", f"text {id}", claims, ("asha",),
                                            confidence=confidence))
    rec = apply_update(rec, store, rule, StoreView(store, 10_000, learned))
    store.put(rec, learned, "new")


def lang(value, context=None, **kw):
    return Claim("asha", "language", value, context, **kw)


def holding(store, time, attribute="language"):
    return {(c.value, c.context) for r in store.records() for c in r.claims
            if c.attribute == attribute and c.holds_at(time)}


def test_change_over_time_keeps_both_answers():
    store = MemoryStore()
    add(store, "jan", 1, [lang("python")])
    add(store, "jun", 6, [lang("rust")])
    assert holding(store, 3) == {("python", None)}
    assert holding(store, 7) == {("rust", None)}
    assert store.get("jan").claims[0].closed_at == 6
    assert len(store) == 2


def test_different_contexts_do_not_conflict():
    store = MemoryStore()
    add(store, "a", 1, [lang("python", "data science")])
    add(store, "b", 6, [lang("rust", "systems")])
    assert holding(store, 7) == {("python", "data science"), ("rust", "systems")}


def test_specific_preference_narrows_the_general_one():
    store = MemoryStore()
    add(store, "general", 1, [lang("python")])
    view = StoreView(store, 10_000, 6)
    conflict, = find_conflicts(lang("rust", "systems", valid_from=6), 1.0, view)
    assert latest_wins(conflict, view) is UpdateAction.NARROW
    add(store, "specific", 6, [lang("rust", "systems")])
    general = store.get("general").claims[0]
    assert general.except_contexts == ("systems",)
    assert general.valid_until is None


def test_old_fact_learned_late_does_not_replace_the_current_one():
    store = MemoryStore()
    add(store, "current", 6, [lang("rust")])
    add(store, "late", 1, [lang("python")], learned=9)
    assert holding(store, 10) == {("rust", None)}
    assert holding(store, 3) == {("python", None)}
    assert store.get("current").claims[0].valid_until is None


def test_late_fact_fits_between_known_facts():
    store = MemoryStore()
    add(store, "a", 1, [lang("python")])
    add(store, "c", 9, [lang("rust")])
    add(store, "b", 5, [lang("go")], learned=12)
    assert [holding(store, t) for t in (2, 6, 10)] == [{("python", None)}, {("go", None)}, {("rust", None)}]


def test_unreliable_claim_is_stored_but_not_believed():
    store = MemoryStore()
    add(store, "good", 1, [lang("python")], reliable_latest, confidence=0.9)
    add(store, "rumour", 6, [lang("cobol")], reliable_latest, confidence=0.3)
    assert holding(store, 7) == {("python", None)}
    assert store.get("rumour").claims[0].believed is False


def test_replacing_one_claim_leaves_the_others():
    store = MemoryStore()
    add(store, "two", 1, [lang("python"), Claim("asha", "editor", "vim")])
    add(store, "new", 6, [lang("rust")])
    assert holding(store, 7, "editor") == {("vim", None)}
    assert holding(store, 7) == {("rust", None)}


def test_non_exclusive_claims_and_repeats_never_conflict():
    store = MemoryStore()
    add(store, "a", 1, [lang("python", exclusive=False)])
    add(store, "b", 6, [lang("rust", exclusive=False)])
    add(store, "c", 7, [lang("rust", exclusive=False)])
    assert holding(store, 8) == {("python", None), ("rust", None)}
    store = MemoryStore()
    add(store, "a", 1, [lang("python")])
    assert find_conflicts(lang("python", valid_from=6), 1.0, StoreView(store, 10_000, 6)) == []


def test_append_only_closes_nothing():
    store = MemoryStore()
    add(store, "a", 1, [lang("python")], append_only)
    add(store, "b", 6, [lang("rust")], append_only)
    assert holding(store, 7) == {("python", None), ("rust", None)}


def test_encode_rules():
    view = StoreView(MemoryStore(), 100, 0)
    chatter = Experience("x", 0, 0, "user", "haha nice")
    fact = Experience("y", 0, 0, "user", "I use vim", (Claim("asha", "editor", "vim"),))
    assert [store_all(chatter, view), skip_chatter(chatter, view), skip_chatter(fact, view)] == [True, False, True]
