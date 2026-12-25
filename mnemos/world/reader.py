"""A competent, deterministic stand-in for a language model reading retrieved records."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from ..memory.records import Claim, Record

WELL_SUPPORTED = 0.8
TOO_WEAK = 0.5  # below this the honest answer is "not known"
RECENT_EVIDENCE = 5.0  # how many observations a pattern judgement looks back over


@dataclass(frozen=True, slots=True)
class Question:
    """The hidden side of a query. Memory never sees this."""

    id: str
    kind: str
    subject: str
    attribute: str
    context: str | None
    at: int  # the moment the question is about
    after_session: int
    answer: str | int | None
    value: str | None = None  # for "when did you learn that ..." questions


def _about(claim: Claim, q: Question) -> bool:
    return (claim.subject == q.subject and claim.attribute == q.attribute
            and (claim.context == q.context or (claim.context is None and q.context not in claim.except_contexts)))


def read(q: Question, records: Iterable[Record]) -> str | int | None:
    found = [(r, c) for r in records for c in r.claims if _about(c, q)]
    if q.kind == "learned":  # hearing something does not require believing it
        times = [r.recorded_at if r.released_from is None else r.released_from for r, c in found if c.value == q.value]
        return min(times) // 100 if times else None
    found = [(r, c) for r, c in found if c.holds_at(q.at)]
    if q.kind == "transfer":
        return _vote(found) if found else None
    if any(c.context is not None for _, c in found):
        found = [(r, c) for r, c in found if c.context is not None]
    return _latest_supported(found)


def _latest_supported(found: list[tuple[Record, Claim]]) -> str | None:
    """The newest value that independent sources support well. Failing that, the best supported one."""
    doubt: dict[str, dict[str, float]] = {}
    newest: dict[str, tuple] = {}
    for r, c in found:
        by_source = doubt.setdefault(c.value, {})
        by_source[r.source] = min(by_source.get(r.source, 1.0), 1 - r.confidence)  # repeating oneself adds nothing
        newest[c.value] = max(newest.get(c.value, (0, 0, "")), (c.valid_from, r.recorded_at, r.id))
    support = {v: 1 - math.prod(d.values()) for v, d in doubt.items()}
    strong = [v for v in support if support[v] >= WELL_SUPPORTED]
    if strong:
        return max(strong, key=newest.__getitem__)
    best = max(support, key=lambda v: (support[v], newest[v]), default=None)
    return best if best is not None and support[best] >= TOO_WEAK else None


def _vote(found: list[tuple[Record, Claim]]) -> str:
    """Majority of the most recent evidence. An abstraction counts for the evidence behind it."""
    votes, left = Counter(), RECENT_EVIDENCE
    for r, c in sorted(found, key=lambda x: (-x[0].recorded_at, x[0].id)):
        stands_for = len(r.evidence_ids) + r.released_count if r.kind == "abstract" else 1
        votes[c.value] += min(left, stands_for) * r.confidence
        left -= stands_for
        if left <= 0:
            break
    return max(votes, key=lambda v: (votes[v], v))
