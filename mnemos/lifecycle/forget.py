"""Stage 4: stay under the storage limit by permanently evicting the least valuable records."""
from __future__ import annotations

import random
from typing import Callable

from ..memory.records import Record
from ..memory.store import MemoryStore
from .views import StoreView

ForgetRule = Callable[[Record, StoreView], float]  # higher means keep longer


def recency(record: Record, view: StoreView) -> float:
    return record.recorded_at


def role_recency(source: str, bonus: float) -> ForgetRule:
    return lambda record, view: record.session + (bonus if record.source == source else 0)


def random_priority(seed: int) -> ForgetRule:
    return lambda record, view: random.Random(f"{seed}:{record.id}").random()


def enforce_limit(store: MemoryStore, rule: ForgetRule, limit: int, time: int) -> list[str]:
    """Evict until storage fits. Returns the evicted ids in order."""
    if store.tokens <= limit:
        return []
    evicted = []
    for rec in store.records():
        if rec.cost > limit:  # it can never fit, so it must not push anything else out
            store.evict(rec.id, time, "larger than the limit")
            evicted.append(rec.id)
    view = StoreView(store, limit, time)
    order = sorted(store.records(), key=lambda r: (rule(r, view), r.recorded_at, r.id))
    for rec in order:
        if store.tokens <= limit:
            break
        store.evict(rec.id, time, "over the limit")
        evicted.append(rec.id)
    return evicted
