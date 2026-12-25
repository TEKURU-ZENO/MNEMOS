"""What a policy may know about a stored record. Everything here is observable at decision time."""
from __future__ import annotations

from math import log1p

from ..baselines.simple import flagged
from ..lifecycle.views import StoreView
from ..memory.records import Record

NAMES = ("states a fact", "confidence", "from user", "flagged", "age", "cost", "newer copies", "older copies",
         "disagreeing records", "mentions of subject", "is abstraction", "has abstraction", "fact has ended",
         "source track record")


def record_features(record: Record, view: StoreView) -> tuple[float, ...]:
    newer = older = disagree = covered = 0
    for c in record.claims:
        for r, i in view.claims_about(c.subject, c.attribute):
            other = r.claims[i]
            if r.id == record.id or other.key != c.key:
                continue
            if other.value != c.value:
                disagree += 1
            else:
                covered |= r.kind == "abstract"
                if (r.recorded_at, r.id) > (record.recorded_at, record.id):
                    newer += 1
                else:
                    older += 1
    return (float(bool(record.claims)), record.confidence, float(record.source == "user"), float(flagged(record.text)),
            log1p(max(0, view.time - record.recorded_at) / 100), log1p(record.cost), log1p(newer), log1p(older),
            log1p(disagree), log1p(max((view.mentions(e) for e in record.entities), default=0)),
            float(record.kind == "abstract"), float(covered), float(any(c.valid_until is not None for c in record.claims)),
            view.trust(record.source))
