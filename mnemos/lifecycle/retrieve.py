"""Stage 5: choose what to read for a question. The only stage that sees one."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from ..memory.records import Record
from .views import StoreView


@dataclass(frozen=True, slots=True)
class Query:
    id: str
    after_session: int
    time: int
    text: str
    entities: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Retrieved:
    records: tuple[Record, ...]
    abstained: bool


RetrieveRule = Callable[[Query, StoreView], dict[str, float]]


@lru_cache(maxsize=200_000)
def words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.lower()))


def keyword_entity(query: Query, view: StoreView) -> dict[str, float]:
    """Rare shared words count more; each shared entity adds one."""
    asked, wanted, records = words(query.text), set(query.entities), view.records()
    seen_in = Counter(w for r in records for w in words(r.text) & asked)
    scores = {}
    for r in records:
        found = words(r.text)
        score = sum(math.log(1 + len(records) / seen_in[w]) for w in found & asked) / math.sqrt(len(found) or 1)
        scores[r.id] = score + len(wanted.intersection(r.entities))
    return scores


def retrieve(query: Query, view: StoreView, rule: RetrieveRule, read_limit: int = 2048,
             threshold: float = 0.0) -> Retrieved:
    scores = rule(query, view)
    ranked = sorted((r for r in view.records() if scores.get(r.id, 0.0) > threshold),
                    key=lambda r: (-scores[r.id], -r.recorded_at, r.id))
    chosen, used = [], 0
    for r in ranked:
        if used + r.cost <= read_limit:
            chosen.append(r)
            used += r.cost
    return Retrieved(tuple(chosen), abstained=not chosen)
