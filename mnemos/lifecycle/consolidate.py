"""Stage 3: turn repeated experiences into knowledge, without ever editing old knowledge."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable

from ..memory.records import Claim, Record
from ..memory.store import MemoryStore
from .views import StoreView

Key = tuple[str, str, str | None]


class ConsolidateAction(Enum):
    LEAVE = "leave"
    ABSTRACT_KEEP = "abstract, keep evidence"
    ABSTRACT_RELEASE = "abstract, release evidence"


@dataclass(frozen=True, slots=True)
class Group:
    key: Key
    record_ids: tuple[str, ...]  # raw records only
    covered_by: str | None  # an abstraction already states something for this key
    stale: bool  # that abstraction disagrees with the current majority
    newest_session: int


@dataclass(frozen=True, slots=True)
class Draft:
    text: str
    claims: tuple[Claim, ...]
    entities: tuple[str, ...]
    confidence: float


ConsolidateRule = Callable[[Group, StoreView], ConsolidateAction]
Writer = Callable[[Key, list[Record]], Draft | None]


def _open(claim: Claim) -> bool:
    return claim.believed and claim.valid_until is None


def _majority(key: Key, records: list[Record]) -> tuple[str, int, int] | None:
    votes = Counter(v for r in records for v in {c.value for c in r.claims if c.key == key and _open(c)})
    if not votes:
        return None
    (value, count), total = votes.most_common(1)[0], votes.total()
    return (value, count, total) if count * 2 > total else None


def find_groups(view: StoreView) -> list[Group]:
    """Raw records that currently speak about the same thing."""
    members: dict[Key, dict[str, Record]] = defaultdict(dict)
    covering: dict[Key, tuple[str, str]] = {}
    for rec in view.records():
        for c in rec.claims:
            if not _open(c):
                continue
            if rec.kind == "raw":
                members[c.key][rec.id] = rec
            else:
                covering[c.key] = (rec.id, c.value)
    groups = []
    for key, recs in members.items():
        if len(recs) < 2:
            continue
        cover, top = covering.get(key), _majority(key, list(recs.values()))
        groups.append(Group(key, tuple(recs), cover[0] if cover else None,
                            bool(cover and top and top[0] != cover[1]),
                            max(r.session for r in recs.values())))
    return groups


def select_replay(groups: list[Group], count: int, session: int, seed: int, new_share: float = 0.5) -> list[Group]:
    """Revisit a mix of fresh and old groups, as in interleaved replay."""
    rng = random.Random(f"{seed}:{session}")
    new = [g for g in groups if g.newest_session == session]
    old = [g for g in groups if g.newest_session != session]
    rng.shuffle(new)
    rng.shuffle(old)
    take_new = min(len(new), round(count * new_share))
    take_old = min(len(old), count - take_new)
    return new[:count - take_old] + old[:take_old]


def never(group: Group, view: StoreView) -> ConsolidateAction:
    return ConsolidateAction.LEAVE


def on_recurrence(min_count: int = 3) -> ConsolidateRule:
    def rule(group: Group, view: StoreView) -> ConsolidateAction:
        needed = len(group.record_ids) >= min_count and (group.covered_by is None or group.stale)
        return ConsolidateAction.ABSTRACT_KEEP if needed else ConsolidateAction.LEAVE
    return rule


def always_release(group: Group, view: StoreView) -> ConsolidateAction:
    return ConsolidateAction.ABSTRACT_RELEASE


def majority_writer(key: Key, records: list[Record]) -> Draft | None:
    """Deterministic writer: state the value most of the evidence supports."""
    top = _majority(key, records)
    if top is None:
        return None
    value, count, total = top
    support = [(r, c) for r in records for c in r.claims if c.key == key and _open(c) and c.value == value]
    subject, attribute, context = key
    claim = Claim(subject, attribute, value, context, min(c.valid_from for _, c in support),
                  exclusive=support[0][1].exclusive,
                  except_contexts=tuple(dict.fromkeys(x for _, c in support for x in c.except_contexts)))
    shared = set.intersection(*(set(r.entities) for r, _ in support))
    text = f"{subject} {attribute} {value}" + (f" for {context}" if context else "")
    # Agreement can lower confidence but repetition cannot raise it above the evidence.
    confidence = count / total * sum(r.confidence for r, _ in support) / len(support)
    return Draft(text, (claim,), tuple(sorted(shared)), confidence)


def apply_consolidation(group: Group, action: ConsolidateAction, store: MemoryStore, writer: Writer,
                        session: int, time: int) -> None:
    if action is ConsolidateAction.LEAVE:
        return
    evidence = [r for r in map(store.get, group.record_ids) if r is not None]  # an earlier group may have released some
    abstraction = store.get(group.covered_by) if group.covered_by and not group.stale else None
    if abstraction is None:
        draft = writer(group.key, evidence) if len(evidence) >= 2 else None
        if draft is None:
            return
        if group.covered_by:
            _close_claim(store, group, time)
        subject, attribute, context = group.key
        stated = {(c.key, c.value) for c in draft.claims}
        support = tuple(r.id for r in evidence if any((c.key, c.value) in stated and _open(c) for c in r.claims))
        abstraction = Record(f"abs:{session}:{subject}|{attribute}|{context}", "abstract", draft.text, draft.claims,
                             draft.entities, time, session, "mnemos", False, draft.confidence, evidence_ids=support)
        store.put(abstraction, time, "consolidate")
    if action is ConsolidateAction.ABSTRACT_RELEASE:
        _release(evidence, abstraction, group.key, store, time)


def _close_claim(store: MemoryStore, group: Group, time: int) -> None:
    old = store.get(group.covered_by)
    claims = tuple(replace(c, valid_until=time, closed_at=time) if c.key == group.key and _open(c) else c
                   for c in old.claims)
    store.put(replace(old, claims=claims), time, "pattern replaced")


def _release(evidence: list[Record], abstraction: Record, key: Key, store: MemoryStore, time: int) -> None:
    """Evict evidence only when live abstractions state everything it claims."""
    stated = {(c.key, c.value) for c in abstraction.claims}
    for rec in evidence:
        supports = any((c.key, c.value) in stated and c.key == key for c in rec.claims)
        if not supports or not all(_covered(c, store) for c in rec.claims):
            continue
        current = store.get(abstraction.id)
        if rec.id not in current.evidence_ids:
            store.put(replace(current, evidence_ids=(*current.evidence_ids, rec.id)), time, "evidence linked")
        store.evict(rec.id, time, "released after consolidation")


def _covered(claim: Claim, store: MemoryStore) -> bool:
    return _open(claim) and any(
        r.kind == "abstract" and _open(r.claims[i]) and (r.claims[i].key, r.claims[i].value) == (claim.key, claim.value)
        for r, i in store.claims_about(claim.subject, claim.attribute))
