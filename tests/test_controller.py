import pytest

from mnemos.lifecycle.consolidate import majority_writer, on_recurrence
from mnemos.lifecycle.controller import History, MemorySystem, Rules, run_history
from mnemos.lifecycle.encode import skip_chatter, store_all
from mnemos.lifecycle.forget import recency
from mnemos.lifecycle.retrieve import Query, keyword_entity
from mnemos.lifecycle.update import latest_wins
from mnemos.memory.records import Claim, Experience


def rules(**kw):
    base = dict(encode=store_all, update=latest_wins, consolidate=on_recurrence(3), forget=recency,
                retrieve=keyword_entity, writer=majority_writer)
    return Rules(**{**base, **kw})


def exp(i, text, session=0, **kw):
    return Experience(f"e{i}", session, i, "user", text, **kw)


def ask(text, entities=(), after=0):
    return Query("q", after, 100, text, entities)


def test_finds_the_right_note():
    system = MemorySystem(rules(), 1000)
    system.observe(exp(1, "Asha moved to Pune"))
    system.observe(exp(2, "The recovery code is 7741"))
    got = system.ask(ask("what is the recovery code"))
    assert not got.abstained and got.records[0].id == "e2"


def test_reading_limit_skips_what_does_not_fit():
    system = MemorySystem(rules(), 100_000, read_limit=60)
    system.observe(exp(1, "recovery code " * 100))
    system.observe(exp(2, "recovery code is 7741"))
    got = system.ask(ask("recovery code"))
    assert [r.id for r in got.records] == ["e2"]


def test_empty_memory_and_unrelated_question_abstain():
    system = MemorySystem(rules(), 1000)
    assert system.ask(ask("anything")).abstained
    system.observe(exp(1, "Asha moved to Pune"))
    assert system.ask(ask("zebra")).abstained


def test_empty_session_changes_nothing():
    system = MemorySystem(rules(), 1000)
    system.observe(exp(1, "Asha moved to Pune"))
    system.end_session(0, 1)
    before, events = system.store.records(), len(system.log.events)
    system.end_session(1, 5)
    assert system.store.records() == before and len(system.log.events) == events


def test_bad_order_and_repeated_ids_are_rejected():
    system = MemorySystem(rules(encode=skip_chatter), 1000)
    system.observe(exp(5, "chatter", session=2))
    with pytest.raises(ValueError, match="repeated"):
        system.observe(exp(5, "again", session=2))
    with pytest.raises(ValueError, match="session"):
        system.observe(exp(6, "old session", session=1))
    with pytest.raises(ValueError, match="time"):
        system.observe(exp(1, "old time", session=2))
    system.end_session(2, 5)
    with pytest.raises(ValueError, match="session"):
        system.observe(exp(7, "ended session", session=2))


def test_asking_changes_nothing():
    system = MemorySystem(rules(), 1000)
    system.observe(exp(1, "Asha moved to Pune"))
    before, events = system.store.records(), list(system.log.events)
    system.ask(ask("Asha"))
    assert system.store.records() == before and system.log.events == events


def test_run_history_asks_at_the_right_moment():
    def pref(i, value, session):
        return exp(i, f"Asha language is {value}", session, claims=(Claim("asha", "language", value, valid_from=i),))
    history = History("h", (pref(1, "python", 0), pref(5, "rust", 2)),
                      (Query("early", 0, 1, "Asha language"), Query("gap", 1, 2, "Asha language"),
                       Query("late", 2, 6, "Asha language")))
    got = run_history(MemorySystem(rules(), 1000), history)
    assert {k: len(v.records) for k, v in got.items()} == {"early": 1, "gap": 1, "late": 2}
