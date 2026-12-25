"""Runs the five stages in order. History arrives one item at a time, so no stage can look ahead."""
from __future__ import annotations

from dataclasses import dataclass

from ..memory.events import EventLog
from ..memory.records import Experience, Record
from ..memory.store import MemoryStore
from .consolidate import ConsolidateRule, Writer, apply_consolidation, find_groups, select_replay
from .encode import EncodeRule
from .forget import ForgetRule, enforce_limit
from .retrieve import Query, Retrieved, RetrieveRule, retrieve
from .update import UpdateRule, apply_update
from .views import StoreView


@dataclass(frozen=True, slots=True)
class Rules:
    encode: EncodeRule
    update: UpdateRule
    consolidate: ConsolidateRule
    forget: ForgetRule
    retrieve: RetrieveRule
    writer: Writer
    replay_count: int = 8
    threshold: float = 0.0


@dataclass(frozen=True, slots=True)
class History:
    id: str
    experiences: tuple[Experience, ...]
    queries: tuple[Query, ...]


class MemorySystem:
    def __init__(self, rules: Rules, storage_limit: int, read_limit: int = 2048, seed: int = 0,
                 keep_log: bool = True):
        self.rules, self.storage_limit, self.read_limit, self.seed = rules, storage_limit, read_limit, seed
        self.log = EventLog() if keep_log else None
        self.store = MemoryStore(self.log)
        self._seen: set[str] = set()
        self._time: int | None = None
        self._ended = -1
        self._current = -1

    def observe(self, e: Experience) -> None:
        if e.id in self._seen:
            raise ValueError(f"repeated experience id: {e.id}")
        if e.session <= self._ended or e.session < self._current:
            raise ValueError(f"session {e.session} arrived after it ended or after a later session")
        self._check_time(e.time)
        self._seen.add(e.id)
        self._current, self._time = e.session, e.time
        self.store.note_source(e.source, e.claims)
        view = self._view()
        if not self.rules.encode(e, view):
            self.store.note_skip(e.id, e.time)
            return
        self.store.put(apply_update(Record.from_experience(e), self.store, self.rules.update, view), e.time, "encode")

    def end_session(self, session: int, time: int) -> None:
        if session <= self._ended or session < self._current:
            raise ValueError(f"session {session} has already ended")
        self._check_time(time)
        self._ended, self._time = session, time
        view = self._view()
        for group in select_replay(find_groups(view), self.rules.replay_count, session, self.seed):
            action = self.rules.consolidate(group, view)
            apply_consolidation(group, action, self.store, self.rules.writer, session, time)
        enforce_limit(self.store, self.rules.forget, self.storage_limit, time)

    def ask(self, query: Query) -> Retrieved:
        view = StoreView(self.store, self.storage_limit, query.time)
        return retrieve(query, view, self.rules.retrieve, self.read_limit, self.rules.threshold)

    def _view(self) -> StoreView:
        return StoreView(self.store, self.storage_limit, self._time)

    def _check_time(self, time: int) -> None:
        if self._time is not None and time < self._time:
            raise ValueError(f"time moved backwards: {time} after {self._time}")


def run_history(system: MemorySystem, history: History) -> dict[str, Retrieved]:
    """Stream a history through memory, asking each question right after its session ends."""
    items: dict[int, list[Experience]] = {}
    for e in history.experiences:
        items.setdefault(e.session, []).append(e)
    asked: dict[int, list[Query]] = {}
    for q in history.queries:
        asked.setdefault(q.after_session, []).append(q)
    answers, time = {}, 0
    for session in sorted(items.keys() | asked.keys()):
        for e in items.get(session, ()):
            system.observe(e)
            time = e.time
        system.end_session(session, time)
        for q in asked.get(session, ()):
            answers[q.id] = system.ask(q)
    return answers
