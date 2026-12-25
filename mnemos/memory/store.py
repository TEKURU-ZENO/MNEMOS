"""Live memory. Tracks token use, a claim index and evidence links."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace

from .events import EventLog
from .records import Claim, Record


class MemoryStore:
    def __init__(self, log: EventLog | None = None):
        self._records: dict[str, Record] = {}
        self._by_claim: dict[tuple[str, str], dict[str, None]] = defaultdict(dict)
        self._cited_by: dict[str, set[str]] = defaultdict(set)
        self._mentions: Counter[str] = Counter()
        self._agreement: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        self._log = log
        self._last_time: int | None = None
        self.tokens = 0

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, record_id: str) -> bool:
        return record_id in self._records

    def get(self, record_id: str) -> Record | None:
        return self._records.get(record_id)

    def records(self) -> tuple[Record, ...]:
        return tuple(self._records.values())

    def claims_about(self, subject: str, attribute: str) -> list[tuple[Record, int]]:
        found = []
        for rid in self._by_claim.get((subject, attribute), ()):
            rec = self._records[rid]
            found += [(rec, i) for i, c in enumerate(rec.claims) if (c.subject, c.attribute) == (subject, attribute)]
        return found

    def mentions(self, entity: str) -> int:
        """How many stored records name this entity."""
        return self._mentions[entity]

    def trust(self, source: str) -> float:
        """How often this source has agreed with others, starting from a mildly positive guess."""
        agreed, disagreed = self._agreement.get(source, (0, 0))
        return (agreed + 2) / (agreed + disagreed + 3)

    def note_source(self, source: str, claims: tuple[Claim, ...]) -> None:
        """Compare each claim with the newest one from anybody else on the same topic."""
        for c in claims:
            others = [(r.recorded_at, r.id, r.claims[i].value) for r, i in self.claims_about(c.subject, c.attribute)
                      if r.source != source and r.kind == "raw" and r.claims[i].key == c.key and r.claims[i].believed
                      and r.claims[i].exclusive and r.claims[i].overlaps(c)]
            if others and c.exclusive:
                self._agreement[source][max(others)[2] != c.value] += 1

    def put(self, record: Record, time: int, reason: str) -> None:
        """Add a record, or store a new version of an existing one."""
        self._advance(time)
        if record.id in self._records:
            self._unindex(self._records[record.id])
        self._records[record.id] = record
        self.tokens += record.cost
        self._mentions.update(record.entities)
        for c in record.claims:
            self._by_claim[(c.subject, c.attribute)][record.id] = None
        for eid in record.evidence_ids:
            self._cited_by[eid].add(record.id)
        if self._log is not None:
            self._log.append(time, "put", record.id, record, reason)

    def evict(self, record_id: str, time: int, reason: str) -> None:
        """Permanently remove a record, noting the loss on abstractions that cite it."""
        self._advance(time)
        gone = self._records[record_id]
        for aid in sorted(self._cited_by.get(record_id, ())):
            a = self._records[aid]
            self.put(replace(
                a,
                evidence_ids=tuple(e for e in a.evidence_ids if e != record_id),
                released_count=a.released_count + 1,
                released_from=min(t for t in (a.released_from, gone.recorded_at) if t is not None),
                released_to=max(t for t in (a.released_to, gone.recorded_at) if t is not None),
            ), time, "evidence released")
        self._unindex(gone)
        del self._records[record_id]
        self._cited_by.pop(record_id, None)
        if self._log is not None:
            self._log.append(time, "evict", record_id, None, reason)

    def note_skip(self, experience_id: str, time: int) -> None:
        self._advance(time)
        if self._log is not None:
            self._log.append(time, "skip", experience_id, None, "encode")

    def _advance(self, time: int) -> None:
        if self._last_time is not None and time < self._last_time:
            raise ValueError(f"time moved backwards: {time} after {self._last_time}")
        self._last_time = time

    def _unindex(self, record: Record) -> None:
        self.tokens -= record.cost
        self._mentions.subtract(record.entities)
        for c in record.claims:
            self._by_claim[(c.subject, c.attribute)].pop(record.id, None)
        for eid in record.evidence_ids:
            self._cited_by[eid].discard(record.id)
