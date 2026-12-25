"""What a stage may look at: memory as it stands now, and nothing else."""
from __future__ import annotations

from ..memory.records import Record
from ..memory.store import MemoryStore


class StoreView:
    """Read-only. It has no route to the event log, to questions or to later experiences."""

    __slots__ = ("_store", "limit", "time")

    def __init__(self, store: MemoryStore, limit: int, time: int):
        object.__setattr__(self, "_store", store)
        object.__setattr__(self, "limit", limit)
        object.__setattr__(self, "time", time)

    def __setattr__(self, name, value):
        raise AttributeError("views are read-only")

    @property
    def tokens(self) -> int:
        return self._store.tokens

    def __len__(self) -> int:
        return len(self._store)

    def get(self, record_id: str) -> Record | None:
        return self._store.get(record_id)

    def records(self) -> tuple[Record, ...]:
        return self._store.records()

    def claims_about(self, subject: str, attribute: str) -> list[tuple[Record, int]]:
        return self._store.claims_about(subject, attribute)

    def mentions(self, entity: str) -> int:
        return self._store.mentions(entity)

    def trust(self, source: str) -> float:
        return self._store.trust(source)
