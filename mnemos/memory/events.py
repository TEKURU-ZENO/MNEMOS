"""Append-only history of every change, for analysis only. No view can reach it."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .records import Record


@dataclass(frozen=True, slots=True)
class Event:
    time: int
    op: str  # "put", "evict" or "skip"
    record_id: str
    record: Record | None
    reason: str


class EventLog:
    def __init__(self, events: list[Event] | None = None):
        self.events: list[Event] = events or []

    def append(self, time: int, op: str, record_id: str, record: Record | None = None, reason: str = "") -> None:
        self.events.append(Event(time, op, record_id, record, reason))

    def rebuild(self, until_time: int | None = None) -> dict[str, Record]:
        """Memory as it stood at `until_time`, or now."""
        state: dict[str, Record] = {}
        for e in self.events:
            if until_time is not None and e.time > until_time:
                break  # the store only accepts changes in time order
            if e.op == "put":
                state[e.record_id] = e.record
            elif e.op == "evict":
                del state[e.record_id]
        return state

    def save(self, path: str | Path) -> None:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("DROP TABLE IF EXISTS events")
            db.execute("CREATE TABLE events (seq INTEGER PRIMARY KEY, time INTEGER, op TEXT, record_id TEXT,"
                       " record TEXT, reason TEXT)")
            db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?)", (
                (i, e.time, e.op, e.record_id,
                 json.dumps(e.record.to_dict(), ensure_ascii=False) if e.record else None, e.reason)
                for i, e in enumerate(self.events)))

    @classmethod
    def load(cls, path: str | Path) -> "EventLog":
        with closing(sqlite3.connect(path)) as db:
            rows = db.execute("SELECT time, op, record_id, record, reason FROM events ORDER BY seq").fetchall()
        return cls([Event(t, op, rid, Record.from_dict(json.loads(rec)) if rec else None, reason)
                    for t, op, rid, rec, reason in rows])
