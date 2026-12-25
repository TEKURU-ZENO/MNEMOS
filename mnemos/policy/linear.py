"""The learned controller: one linear head per stage, using only what is visible at that moment."""
from __future__ import annotations

import re
from collections import Counter
from math import log1p, log2

import numpy as np

from ..baselines.simple import flagged
from ..lifecycle.consolidate import ConsolidateAction, Group, majority_writer
from ..lifecycle.controller import Rules
from ..lifecycle.retrieve import Query, keyword_entity, words
from ..lifecycle.update import Conflict, UpdateAction, latest_wins
from ..lifecycle.views import StoreView
from ..memory.records import Experience, Record
from ..world.meaning import similarity

FEATURES = {
    "encode": ("always", "states a fact", "confidence", "track record", "belief", "flagged", "lasting fact",
               "already known", "contradicts memory", "mentions", "fullness", "limit", "cost"),
    "update": ("always", "confidence gap", "track record gap", "copies of old", "copies of new", "same context"),
    "consolidate": ("always", "size", "agreement", "covered", "pattern broke", "fullness", "limit", "belief",
                    "lasting fact"),
    "forget": ("states a fact", "confidence", "track record", "belief", "flagged", "age", "cost", "newer copies",
               "older copies", "disagreeing", "mentions", "is abstraction", "has abstraction", "ended", "pattern"),
    "retrieve": ("always", "who", "topic", "words", "belief", "true then", "recent", "first heard: old",
                 "first heard: value", "is abstraction", "pattern", "recent pattern"),
}
# update and consolidate choose between a default action (score 0) and two others with a head each
HEADS = {"encode": 1, "update": 2, "consolidate": 2, "forget": 1, "retrieve": 1}
SLICES: dict[str, slice] = {}
SIZE = 0
for _stage, _names in FEATURES.items():
    SLICES[_stage] = slice(SIZE, SIZE + len(_names) * HEADS[_stage])
    SIZE = SLICES[_stage].stop


def start_weights() -> np.ndarray:
    """Imitates the plain defaults: skip chatter, latest wins, consolidate on recurrence, recency, keywords."""
    w = np.zeros(SIZE)

    def put(stage: str, head: int = 0, **values: float) -> None:
        names = FEATURES[stage]
        for name, value in values.items():
            w[SLICES[stage].start + head * len(names) + names.index(name.replace("_", " "))] = value
    put("encode", always=-1, states_a_fact=2)
    put("update", 0, always=-1)
    put("update", 1, always=-1)
    put("consolidate", 0, always=-1, size=1.6, covered=-2)
    put("consolidate", 1, always=-1)
    put("forget", age=-1)
    put("retrieve", who=1, words=1)
    return w


def _dot(weights: list[float], features: tuple[float, ...]) -> float:
    return sum(w * f for w, f in zip(weights, features))


def _room(view: StoreView) -> tuple[float, float]:
    return min(1.5, view.tokens / max(1, view.limit)), log2(max(1, view.limit) / 1000) / 3


def encode_features(e: Experience, view: StoreView) -> tuple[float, ...]:
    trust, known, against = view.trust(e.source), 0, 0
    for c in e.claims:
        for r, i in view.claims_about(c.subject, c.attribute):
            other = r.claims[i]
            if other.key == c.key and other.believed and other.valid_until is None:
                if other.value == c.value:
                    known += 1
                else:
                    against += 1
    return (1.0, float(bool(e.claims)), e.confidence, trust, e.confidence * trust, float(flagged(e.text)),
            float(any(c.exclusive for c in e.claims)), log1p(known), log1p(against),
            log1p(max((view.mentions(x) for x in e.entities), default=0)) / 3, *_room(view), log1p(len(e.text)) / 5)


def update_features(c: Conflict, view: StoreView) -> tuple[float, ...]:
    copies = Counter(r.claims[i].value for r, i in view.claims_about(c.old.subject, c.old.attribute)
                     if r.claims[i].believed)
    return (1.0, c.new_confidence - c.old_confidence, view.trust(c.new_source) - view.trust(c.old_source),
            log1p(copies[c.old.value]), log1p(copies[c.new.value]), float(c.old.context == c.new.context))


def group_features(g: Group, view: StoreView) -> tuple[float, ...]:
    records = [r for r in map(view.get, g.record_ids) if r is not None]
    said = [c for r in records for c in r.claims if c.key == g.key and c.believed and c.valid_until is None]
    votes = Counter(c.value for c in said)
    belief = sum(r.confidence * view.trust(r.source) for r in records) / max(1, len(records))
    return (1.0, log1p(len(records)) / 2, max(votes.values(), default=0) / max(1, len(said)),
            float(g.covered_by is not None and not g.stale), float(g.stale), *_room(view), belief,
            float(any(c.exclusive for c in said)))


def forget_features(view: StoreView) -> dict[str, tuple[float, ...]]:
    """Features of every stored record, in one pass over the store."""
    records, said, trust = view.records(), {}, {}
    for r in records:
        for c in r.claims:
            said.setdefault(c.key, {}).setdefault(c.value, []).append((r.recorded_at, r.id, r.kind == "abstract"))
    out = {}
    for r in records:
        if r.source not in trust:
            trust[r.source] = view.trust(r.source)
        newer = older = against = covered = 0
        for c in r.claims:
            values = said[c.key]
            against += sum(map(len, values.values())) - len(values[c.value])
            for t, rid, abstract in values[c.value]:
                if rid != r.id:
                    covered |= abstract
                    if (t, rid) > (r.recorded_at, r.id):
                        newer += 1
                    else:
                        older += 1
        t = trust[r.source]
        out[r.id] = (float(bool(r.claims)), r.confidence, t, r.confidence * t, float(flagged(r.text)),
                     log1p(max(0, view.time - r.recorded_at) / 100) / 2, log1p(r.cost) / 4, log1p(newer), log1p(older),
                     log1p(against), log1p(max((view.mentions(e) for e in r.entities), default=0)) / 3,
                     float(r.kind == "abstract"), float(covered), float(any(c.valid_until is not None for c in r.claims)),
                     float(any(not c.exclusive for c in r.claims)))
    return out


def retrieve_features(query: Query, view: StoreView) -> dict[str, tuple[float, ...]]:
    plain, wanted, asked = keyword_entity(query, view), set(query.entities), words(query.text)
    named, first = re.search(r"session (\d+)", query.text), "first hear" in query.text
    at, now, out = int(named[1]) * 100 + 99 if named else query.time, max(1, query.time), {}
    for r in view.records():
        who = len(wanted.intersection(r.entities))
        recent = (r.recorded_at if r.released_from is None or not first else r.released_from) / now
        pattern = any(not c.exclusive for c in r.claims)
        out[r.id] = (1.0, float(who), similarity(query.text, r.text), plain[r.id] - who,
                     r.confidence * view.trust(r.source), float(not first and any(c.holds_at(at) for c in r.claims)),
                     0.0 if first else recent, 1 - recent if first else 0.0,
                     float(first and any(c.value in asked for c in r.claims)), float(r.kind == "abstract"),
                     float(pattern), recent if pattern else 0.0)
    return out


class _Forget:
    def __init__(self, weights: list[float]):
        self.weights, self._view, self._features = weights, None, {}

    def __call__(self, record: Record, view: StoreView) -> float:
        if view is not self._view:
            self._view, self._features = view, forget_features(view)
        return _dot(self.weights, self._features[record.id])


def linear_rules(weights: np.ndarray) -> Rules:
    part = {stage: [list(map(float, h)) for h in np.asarray(weights)[s].reshape(HEADS[stage], -1)]
            for stage, s in SLICES.items()}
    (encode,), (keep, distrust), (abstract, release), (forget,), (search,) = (part[s] for s in FEATURES)

    def update(c: Conflict, view: StoreView) -> UpdateAction:
        f = update_features(c, view)
        k, d = _dot(keep, f), _dot(distrust, f)
        if max(k, d) <= 0:
            return latest_wins(c, view)
        return UpdateAction.KEEP_BOTH if k >= d else UpdateAction.DISTRUST

    def consolidate(g: Group, view: StoreView) -> ConsolidateAction:
        f = group_features(g, view)
        a, b = _dot(abstract, f), _dot(release, f)
        if max(a, b) <= 0:
            return ConsolidateAction.LEAVE
        return ConsolidateAction.ABSTRACT_KEEP if a >= b else ConsolidateAction.ABSTRACT_RELEASE

    return Rules(encode=lambda e, v: _dot(encode, encode_features(e, v)) > 0, update=update, consolidate=consolidate,
                 forget=_Forget(forget), retrieve=lambda q, v: {i: _dot(search, f) for i, f in
                                                                retrieve_features(q, v).items()},
                 writer=majority_writer)
