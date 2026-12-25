# G0 Memory Lifecycle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A working five-stage memory lifecycle under a hard storage limit, driven by simple rules, with the tests that protect the science and a speed measurement.

**Architecture:** Records are immutable; every change writes a new version to an append-only event log, so past states can be rebuilt. Each stage is a function from a read-only view to a decision. A controller applies decisions and is only ever given history one item at a time, so stages cannot see the future.

**Tech Stack:** Python 3.11, tiktoken, pytest, SQLite (standard library). The environment also holds numpy, scikit-learn, cma, matplotlib and pyyaml for later gates.

**Spec:** `docs/superpowers/specs/2026-12-24-mnemos-core-design.md`

**Scope:** G0 only. G1 to G4 get their own plans, because each depends on the previous gate's result.

## Global Constraints

- **Do not commit.** The user asked on 2026-12-24 that nothing be committed until they say so. This replaces every commit step.
- Python 3.11, in the project's `.venv` only.
- Record cost = tokens in the text + 8 + 1 per evidence link. Tokenizer: tiktoken `o200k_base`.
- Superseded records count toward storage until evicted.
- Abstractions are never edited in place and are written from raw evidence only.
- Eviction is permanent for policies and the reader. The event log is not reachable from any view.
- Policies never see questions. Only `retrieve` receives a query.
- Reading limit 2,048 tokens. Storage limits 5%, 15% and 30% of raw history.

## Decisions the spec left open

- **Validity sits on each claim, not on the record.** One message can state several facts, and replacing one must not retire the others.
- `closed_at` on a claim is the spec's `retired_at`. A distrusted claim is stored with `believed=False`.
- Claims carry `exclusive`. Only exclusive claims (one value at a time) can conflict.
- Asking a question does not change memory, so question order cannot affect results.
- Evidence is released only when every claim it holds is covered by a live abstraction.

## Review Focus

1. A past fact learned late must not overwrite the current fact. (Task 3)
2. One item larger than the whole storage limit must not push everything else out. (Task 4)
3. Text containing tokenizer control strings such as `<|endoftext|>` must be counted, not crash. (Task 1)
4. Asking an empty memory, or ending a session with no items, must return "not known" or do nothing. (Task 5)
5. Repeated ids and sessions arriving out of order must raise a clear error, not corrupt state. (Task 5)

---

### Task 1: Records and token costs

**Files:** Create `pyproject.toml`, `mnemos/__init__.py`, `mnemos/memory/{__init__,tokens,records}.py`. Test `tests/test_records.py`.

**Produces:**
- `count_tokens(text: str) -> int`
- `Claim(subject, attribute, value, context=None, valid_from=0, valid_until=None, closed_at=None, believed=True, exclusive=True, except_contexts=())`; `.key -> (subject, attribute, context)`; `.holds_at(time) -> bool`
- `Experience(id, session, time, source, text, claims=(), entities=(), stated=True, confidence=1.0)`
- `Record(id, kind, text, claims, entities, recorded_at, session, source, stated, confidence, evidence_ids=(), released_count=0, released_from=None, released_to=None, text_tokens=0)`; `.cost -> int`; `Record.from_experience(e)`; `to_dict()`, `from_dict(d)`

- [x] Write tests: cost is `count_tokens(text) + 8 + len(evidence_ids)`; `count_tokens("<|endoftext|>") > 0`; `holds_at` is true from `valid_from` inclusive to `valid_until` exclusive and false when not believed; dict round trip preserves equality with non-English text.
- [x] Run `pytest tests/test_records.py`; expect import failure.
- [x] Implement as frozen dataclasses. Cache token counts.
- [x] Run again; expect pass.

### Task 2: Store and event log

**Files:** Create `mnemos/memory/{events,store}.py`. Test `tests/test_store.py`.

**Produces:**
- `EventLog.append(time, op, record_id, record=None, reason="")` with `op` in `put | evict | skip`; `.events`; `.rebuild(until_time=None) -> dict[str, Record]`; `.save(path)`; `EventLog.load(path)`
- `MemoryStore(log=None)`: `.put(record, time, reason)`, `.evict(id, time, reason)`, `.get(id)`, `.records()`, `.claims_about(subject, attribute) -> list[(Record, int)]`, `.tokens`, `len()`
- Evicting a record that an abstraction cites moves that link into `released_count` and the released date range.

- [x] Write tests: `tokens` equals the sum of costs after puts, replacements and evictions; the claim index follows replacement and eviction; for every abstraction, live links + `released_count` equals its original evidence count; `rebuild()` equals the live state, before and after a SQLite round trip; `rebuild(until_time)` gives the earlier state.
- [x] Run; expect failure. Implement. Run; expect pass.

### Task 3: Encode and update

**Files:** Create `mnemos/lifecycle/{__init__,views,encode,update}.py`. Test `tests/test_update.py`.

**Produces:**
- `StoreView(store, limit, time)`: read-only `records()`, `get()`, `claims_about()`, `tokens`, `limit`, `time`
- `EncodeRule = Callable[[Experience, StoreView], bool]`; `store_all`, `skip_chatter` (skips items with no claims and no entities)
- `Conflict(new: Claim, new_confidence, old: Claim, old_confidence, old_record_id, old_claim_index)`
- `UpdateAction` enum `KEEP_BOTH | SUPERSEDE | NARROW | DISTRUST`
- `UpdateRule = Callable[[Conflict, StoreView], UpdateAction]`; `latest_wins`, `append_only`, `reliable_latest`
- `find_conflicts(claim, confidence, view) -> list[Conflict]`
- `apply_update(record, store, rule, view) -> Record`: changes old records in the store, returns the new record ready to be stored

- [x] Write tests:
  - Python in January then Rust in June (same context): in March the store holds Python; in July it holds Rust; both records remain.
  - "Python for data science" and "Rust for systems" do not conflict.
  - A general preference followed by a specific one yields `NARROW`: the general claim gains the specific context as an exception and stays valid.
  - A fact dated earlier than the current one but learned later ends where the current one begins; the current one is unchanged.
  - `reliable_latest` with new confidence 0.3 against old 0.9 stores the new claim with `believed=False` and leaves the old one open.
  - Superseding one claim of a two-claim record leaves the other open.
  - `exclusive=False` claims never conflict.
- [x] Run; expect failure. Implement. Run; expect pass.

### Task 4: Consolidate and forget

**Files:** Create `mnemos/lifecycle/{consolidate,forget}.py`. Test `tests/test_consolidate.py`, `tests/test_forget.py`.

**Produces:**
- `Group(key, record_ids, covered_by: str | None, newest_session)`; `find_groups(view) -> list[Group]` (raw records only, two or more members)
- `select_replay(groups, count, session, seed, new_share=0.5) -> list[Group]`
- `ConsolidateAction` enum `LEAVE | ABSTRACT_KEEP | ABSTRACT_RELEASE`; `never`, `on_recurrence(min_count=3)`, `always_release`
- `Draft(text, claims, entities, confidence)`; `Writer = Callable[[Group key, list[Record]], Draft | None]`; `majority_writer` returns `None` without a strict majority
- `ForgetRule = Callable[[Record, StoreView], float]`; `recency`, `role_recency(source, bonus)`, `random_priority(seed)`; `enforce_limit(store, rule, limit, time) -> list[str]`

- [x] Write tests: majority writer needs a strict majority and labels its output as inferred; the writer is never handed an abstraction; keep leaves evidence, release evicts it and records the count; evidence with an uncovered second claim is not released; `select_replay` mixes new and old groups and repeats for the same seed; after `enforce_limit` storage is within the limit; an item larger than the limit is evicted first and the smaller items survive; a zero limit empties the store.
- [x] Run; expect failure. Implement. Run; expect pass.

### Task 5: Retrieve and controller

**Files:** Create `mnemos/lifecycle/{retrieve,controller}.py`. Test `tests/test_controller.py`.

**Produces:**
- `Query(id, after_session, time, text, entities=())`; `Retrieved(records, abstained)`
- `RetrieveRule = Callable[[Query, StoreView], dict[str, float]]`; `keyword_entity`; `retrieve(query, view, rule, read_limit=2048, threshold=0.0) -> Retrieved` (abstains unless the best score is above the threshold)
- `Rules(encode, update, consolidate, forget, retrieve, writer, replay_count=8, threshold=0.0)`
- `MemorySystem(rules, storage_limit, read_limit=2048, seed=0, keep_log=True)`: `.observe(experience)`, `.end_session(session, time)`, `.ask(query)`
- `History(id, experiences, queries)`; `run_history(system, history) -> dict[str, Retrieved]`

- [x] Write tests: read limit is respected and a smaller record is used when a larger one does not fit; empty memory abstains; an empty session changes nothing; a repeated id or an earlier session raises `ValueError`; `ask` leaves state and log unchanged.
- [x] Run; expect failure. Implement. Run; expect pass.

### Task 6: Tests that protect the science

**Files:** Create `mnemos/evaluation/random_history.py` (seeded random histories, shared with Task 7), `tests/test_science.py`.

- [x] Write tests over 20 random histories, for every combination of update, consolidate and forget rules:
  - No future sight: two histories that share sessions 0 to 9 and then differ produce identical events for those sessions.
  - Storage never exceeds the limit after any session.
  - Every abstraction traces to live evidence or a recorded release.
  - The rebuilt log equals the live state.
  - Same seed, same result.
- [x] Prove the tests can fail: break each protection temporarily and confirm the matching test catches it.

The leak probe (spec test 5) needs the generator's hidden labels, so it belongs to G1.

### Task 7: Speed

**Files:** Create `mnemos/evaluation/{__init__,speed}.py`, `mnemos/cli.py`.

- [x] Implement `mnemos speed`: seconds per simulated history at three sizes and storage limits, and seconds for `gemma4:e4b` to extract claims from sessions of about 2,300 tokens.
- [x] Run it, and use the result to choose world size and the training budget in the G1 and G2 plans.

## Result (2026-12-24)

- 93 tests pass. Ten deliberately broken versions of the code were all caught.
- Tests for Tasks 1 to 5 were written before their code, but the environment was still installing, so they were not run and seen to fail first. The sabotage check stands in for that step.
- Simulation: 32 ms per 500-experience history at 15% storage. Six processes manage 124 histories per second. These are simple rules; learned rules will be slower.
- Claim extraction with `gemma4:e4b`: 4.4 to 7.6 seconds per session of about 2,550 tokens, 5.75 on average over four sessions of random text. Every reply was valid JSON. Accuracy was not checked.
- The leak probe (spec test 5) is still to do, in G1.
