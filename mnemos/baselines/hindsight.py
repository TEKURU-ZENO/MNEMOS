"""Reference policies that see the questions in advance. They mark a ceiling and are never a real method.

Storage is filled greedily, so the true ceiling can only be higher than what this reports.
"""
from __future__ import annotations

from ..lifecycle.controller import MemorySystem
from ..lifecycle.retrieve import Query, Retrieved
from ..lifecycle.views import StoreView
from ..memory.records import Record
from ..world.generator import World
from ..world.reader import Question, read

CAN_WAIT = 0.05  # value of holding evidence that will be stated again before it is needed


class HindsightForget:
    """Keep the records that answer the most future questions per token."""

    def __init__(self, world: World):
        self.questions = [q for q in world.questions.values() if q.answer is not None]
        self.last_stated: dict[str, int] = {}
        by_subject: dict[str, list[Record]] = {}
        for e in world.history.experiences:
            for subject in {c.subject for c in e.claims}:
                by_subject.setdefault(subject, []).append(Record.from_experience(e))
        for q in self.questions:
            self.last_stated[q.id] = max(r.session for r in by_subject[q.subject]
                                         if r.session <= q.after_session and read(q, [r]) == q.answer)
        self._view: StoreView | None = None
        self._rank: dict[str, float] = {}

    def __call__(self, record: Record, view: StoreView) -> float:
        if view is not self._view:
            self._view, self._rank = view, self.rank(view)
        return self._rank.get(record.id, record.confidence - 1)

    def supports(self, view: StoreView) -> dict[str, dict[str, float]]:
        """For each record, the future questions it could answer alone, with how much that matters now."""
        now, found = view.time // 100, {}
        for q in self.questions:
            if q.after_session < now:
                continue
            weight = CAN_WAIT if self.last_stated[q.id] > now else 1.0
            for rid in {r.id for r, _ in view.claims_about(q.subject, q.attribute)}:
                if read(q, [view.get(rid)]) == q.answer:
                    found.setdefault(rid, {})[q.id] = weight
        return found

    def rank(self, view: StoreView) -> dict[str, float]:
        """Greedy order: the first pick gets the highest rank. Records never picked are left out."""
        found, order = self.supports(view), []
        cost = {rid: view.get(rid).cost for rid in found}
        while found:
            best = max(found, key=lambda rid: (sum(found[rid].values()) / cost[rid], rid))
            covered = found.pop(best)
            order.append(best)
            found = {rid: left for rid, qs in found.items()
                     if (left := {q: w for q, w in qs.items() if q not in covered})}
        return {rid: float(len(order) - i) for i, rid in enumerate(order)}


class HindsightReader(MemorySystem):
    """Picks whichever stored record makes the reader right."""

    def __init__(self, questions: dict[str, Question], *args, **kw):
        super().__init__(*args, **kw)
        self.questions = questions

    def ask(self, query: Query) -> Retrieved:
        q = self.questions[query.id]
        if q.answer is None:
            return Retrieved((), True)
        for rid in dict.fromkeys(r.id for r, _ in self.store.claims_about(q.subject, q.attribute)):
            record = self.store.get(rid)
            if read(q, [record]) == q.answer:
                return Retrieved((record,), False)
        return super().ask(query)
