"""The learned controller with one more input per head: what the simple rule would do.

A set of weights belongs to one storage limit, because the simple rules do too.
"""
from __future__ import annotations

import numpy as np

from ..baselines.simple import STAGES, _tier, make_rules
from ..lifecycle.consolidate import ConsolidateAction, Group
from ..lifecycle.controller import Rules
from ..lifecycle.retrieve import Query
from ..lifecycle.update import Conflict, UpdateAction, latest_wins
from ..lifecycle.views import StoreView
from ..memory.records import Experience, Record
from .linear import (HEADS, SIZE, SLICES, _dot, encode_features, forget_features, group_features, retrieve_features,
                     start_weights, update_features)

GUIDED_SIZE = SIZE + sum(HEADS.values())  # the old weights, then one rule weight per head


def guided_start(kind: str) -> np.ndarray:
    """`plain` behaves like the old starting weights, `rule` exactly like the simple rules."""
    extra = GUIDED_SIZE - SIZE
    return {"plain": np.concatenate([start_weights(), np.zeros(extra)]),
            "rule": np.concatenate([np.zeros(SIZE), np.ones(extra)])}[kind]


class _Forget:
    def __init__(self, weights: list[float]):
        self.weights, self._view, self._features = weights, None, {}

    def __call__(self, record: Record, view: StoreView) -> float:
        if view is not self._view:
            self._view, self._features = view, forget_features(view)
        rule = (_tier(record, view) + record.recorded_at / (view.time + 1)) / 5  # same order as `tidy`
        return _dot(self.weights, (*self._features[record.id], rule))


def guided_rules(weights: np.ndarray, names: tuple[str, ...]) -> Rules:
    if names[STAGES.index("forget")] != "tidy":
        raise ValueError("only the tidy forgetting rule can be used as an input")
    simple, heads, extra = make_rules(names), [], list(map(float, weights[SIZE:]))
    for stage, part in SLICES.items():
        heads += [list(map(float, h)) for h in np.asarray(weights)[part].reshape(HEADS[stage], -1)]
    encode, keep, distrust, abstract, release, forget, search = ([*h, x] for h, x in zip(heads, extra, strict=True))

    def store(e: Experience, view: StoreView) -> bool:
        return _dot(encode, (*encode_features(e, view), 1.0 if simple.encode(e, view) else -1.0)) > 0

    def update(c: Conflict, view: StoreView) -> UpdateAction:
        f, rule = update_features(c, view), simple.update(c, view)
        k = _dot(keep, (*f, float(rule is UpdateAction.KEEP_BOTH)))
        d = _dot(distrust, (*f, float(rule is UpdateAction.DISTRUST)))
        if max(k, d) <= 0:
            return latest_wins(c, view)
        return UpdateAction.KEEP_BOTH if k >= d else UpdateAction.DISTRUST

    def consolidate(g: Group, view: StoreView) -> ConsolidateAction:
        f, rule = group_features(g, view), simple.consolidate(g, view)
        a = _dot(abstract, (*f, float(rule is ConsolidateAction.ABSTRACT_KEEP)))
        b = _dot(release, (*f, float(rule is ConsolidateAction.ABSTRACT_RELEASE)))
        if max(a, b) <= 0:
            return ConsolidateAction.LEAVE
        return ConsolidateAction.ABSTRACT_KEEP if a >= b else ConsolidateAction.ABSTRACT_RELEASE

    def retrieve(query: Query, view: StoreView) -> dict[str, float]:
        rule = simple.retrieve(query, view)
        top = max(rule.values(), default=0.0)
        return {i: _dot(search, (*f, rule[i] / top if top > 0 else 0.0))
                for i, f in retrieve_features(query, view).items()}

    return Rules(encode=store, update=update, consolidate=consolidate, forget=_Forget(forget), retrieve=retrieve,
                 writer=simple.writer)
