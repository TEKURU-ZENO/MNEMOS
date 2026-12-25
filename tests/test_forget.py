from mnemos.lifecycle.forget import enforce_limit, random_priority, recency, role_recency
from mnemos.memory.records import Record
from mnemos.memory.store import MemoryStore


def note(i, text="short note", source="user"):
    return Record(f"n{i}", "raw", text, (), (), i, i, source, True, 1.0)


def filled(n=10, **kw):
    store = MemoryStore()
    for i in range(n):
        store.put(note(i, **kw), i, "new")
    return store


def test_limit_is_met_and_oldest_go_first():
    store = filled()
    each = store.records()[0].cost
    gone = enforce_limit(store, recency, each * 4 + 1, 20)
    assert store.tokens == each * 4
    assert gone == [f"n{i}" for i in range(6)]
    assert enforce_limit(store, recency, each * 4, 21) == []


def test_oversized_item_does_not_push_out_the_rest():
    store = filled(5)
    store.put(note(9, text="long " * 500), 9, "new")
    limit = store.records()[0].cost * 5
    assert enforce_limit(store, recency, limit, 10) == ["n9"]
    assert len(store) == 5


def test_zero_limit_empties_memory():
    store = filled(3)
    enforce_limit(store, recency, 0, 5)
    assert len(store) == 0 and store.tokens == 0


def test_role_bonus_and_repeatable_random():
    store = MemoryStore()
    store.put(note(1, source="user"), 1, "new")
    store.put(note(2, source="assistant"), 2, "new")
    enforce_limit(store, role_recency("user", 30), store.records()[0].cost, 3)
    assert [r.id for r in store.records()] == ["n1"]
    runs = [enforce_limit(filled(), random_priority(s), 40, 20) for s in (7, 7, 8)]
    assert runs[0] == runs[1] != runs[2]
