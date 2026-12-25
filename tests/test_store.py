import random

from mnemos.memory.events import EventLog
from mnemos.memory.records import Claim, Record
from mnemos.memory.store import MemoryStore


def raw(i, time=0, attribute="language"):
    return Record(f"r{i}", "raw", f"note number {i}", (Claim("asha", attribute, f"v{i}", valid_from=time),),
                  ("asha",), time, time, "user", True, 1.0)


def abstract(id, evidence):
    return Record(id, "abstract", "a pattern", (), (), 5, 5, "mnemos", False, 0.8, evidence_ids=tuple(evidence))


def test_token_total_matches_records_through_random_changes():
    rng, store = random.Random(0), MemoryStore()
    for step in range(300):
        if len(store) and rng.random() < 0.4:
            store.evict(rng.choice(store.records()).id, step, "test")
        elif step % 7 == 0 and len(store) > 3:
            store.put(abstract(f"a{step}", [r.id for r in store.records()[:3] if r.kind == "raw"]), step, "test")
        else:
            store.put(raw(step, step), step, "test")
        assert store.tokens == sum(r.cost for r in store.records())


def test_claim_index_follows_replacement_and_eviction():
    store = MemoryStore()
    store.put(raw(1), 0, "new")
    assert [r.id for r, _ in store.claims_about("asha", "language")] == ["r1"]
    store.put(raw(1, attribute="editor"), 1, "changed")
    assert store.claims_about("asha", "language") == []
    assert len(store.claims_about("asha", "editor")) == 1
    store.evict("r1", 2, "gone")
    assert store.claims_about("asha", "editor") == []


def test_evicted_evidence_is_recorded_on_the_abstraction():
    store = MemoryStore()
    for i in range(3):
        store.put(raw(i, time=i * 10), i * 10, "new")
    store.put(abstract("a", ["r0", "r1", "r2"]), 30, "consolidate")
    store.evict("r0", 31, "release")
    store.evict("r2", 32, "forget")
    got = store.get("a")
    assert got.evidence_ids == ("r1",)
    assert (got.released_count, got.released_from, got.released_to) == (2, 0, 20)


def test_rebuilt_log_equals_live_state_and_survives_sqlite(tmp_path):
    log = EventLog()
    store = MemoryStore(log)
    for i in range(4):
        store.put(raw(i, time=i), i, "new")
    early = {r.id: r for r in store.records()}
    store.put(abstract("a", ["r0", "r1"]), 5, "consolidate")
    store.evict("r0", 6, "release")
    live = {r.id: r for r in store.records()}
    assert log.rebuild() == live
    assert log.rebuild(until_time=3) == early
    log.save(tmp_path / "log.sqlite")
    loaded = EventLog.load(tmp_path / "log.sqlite")
    assert loaded.events == log.events
    assert loaded.rebuild() == live
