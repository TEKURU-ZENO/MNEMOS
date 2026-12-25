"""Stage 2: what happens when a new claim conflicts with a stored one?"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable

from ..memory.records import Claim, Record
from ..memory.store import MemoryStore
from .views import StoreView

DISTRUST_MARGIN = 0.2


class UpdateAction(Enum):
    KEEP_BOTH = "keep both"
    SUPERSEDE = "supersede"
    NARROW = "narrow"
    DISTRUST = "distrust"


@dataclass(frozen=True, slots=True)
class Conflict:
    new: Claim
    new_confidence: float
    old: Claim
    old_confidence: float
    old_record_id: str
    old_claim_index: int
    new_source: str = ""
    old_source: str = ""


UpdateRule = Callable[[Conflict, StoreView], UpdateAction]


def find_conflicts(claim: Claim, confidence: float, view: StoreView, source: str = "") -> list[Conflict]:
    """Different values for the same subject, attribute and overlapping time."""
    if not claim.exclusive:
        return []
    found = []
    for rec, i in view.claims_about(claim.subject, claim.attribute):
        old = rec.claims[i]
        if not (old.exclusive and old.believed) or old.value == claim.value or not old.overlaps(claim):
            continue
        if old.context != claim.context:
            if None not in (old.context, claim.context):
                continue  # two different specific contexts can both be right
            general, specific = (old, claim) if old.context is None else (claim, old)
            if specific.context in general.except_contexts:
                continue
        found.append(Conflict(claim, confidence, old, rec.confidence, rec.id, i, source, rec.source))
    return found


def append_only(conflict: Conflict, view: StoreView) -> UpdateAction:
    return UpdateAction.KEEP_BOTH


def latest_wins(conflict: Conflict, view: StoreView) -> UpdateAction:
    return UpdateAction.SUPERSEDE if conflict.old.context == conflict.new.context else UpdateAction.NARROW


def reliable_latest(conflict: Conflict, view: StoreView) -> UpdateAction:
    if conflict.new_confidence < conflict.old_confidence - DISTRUST_MARGIN:
        return UpdateAction.DISTRUST
    return latest_wins(conflict, view)


def apply_update(record: Record, store: MemoryStore, rule: UpdateRule, view: StoreView) -> Record:
    """Resolve every conflict, changing stored records as needed. Returns the record to store."""
    return replace(record, claims=tuple(_resolve(c, record, store, rule, view) for c in record.claims))


def _resolve(claim: Claim, record: Record, store: MemoryStore, rule: UpdateRule, view: StoreView) -> Claim:
    decisions = [(c, rule(c, view)) for c in find_conflicts(claim, record.confidence, view, record.source)]
    if any(action is UpdateAction.DISTRUST for _, action in decisions):
        return replace(claim, believed=False)  # an unbelieved claim must not change anything else
    for conflict, action in decisions:
        old = conflict.old
        if action is UpdateAction.SUPERSEDE:
            if old.valid_from <= claim.valid_from:
                _change(store, conflict, view.time, valid_until=claim.valid_from, closed_at=view.time)
            else:  # the new claim is about an earlier time, so it ends where the stored one begins
                end = old.valid_from if claim.valid_until is None else min(claim.valid_until, old.valid_from)
                claim = replace(claim, valid_until=end, closed_at=view.time)
        elif action is UpdateAction.NARROW:
            if old.context is None and claim.context is not None:
                _change(store, conflict, view.time, except_contexts=(*old.except_contexts, claim.context))
            elif claim.context is None and old.context is not None:
                claim = replace(claim, except_contexts=tuple(dict.fromkeys((*claim.except_contexts, old.context))))
    return claim


def _change(store: MemoryStore, conflict: Conflict, time: int, **changes) -> None:
    rec, i = store.get(conflict.old_record_id), conflict.old_claim_index
    claims = (*rec.claims[:i], replace(rec.claims[i], **changes), *rec.claims[i + 1:])
    store.put(replace(rec, claims=claims), time, "update")
