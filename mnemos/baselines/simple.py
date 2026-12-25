"""Hand-written rules, including the ones an engineer would reach for first. Strong on purpose."""
from __future__ import annotations

import re

from ..lifecycle.consolidate import always_release, majority_writer, never, on_recurrence
from ..lifecycle.controller import Rules
from ..lifecycle.encode import store_all
from ..lifecycle.forget import random_priority, recency, role_recency
from ..lifecycle.retrieve import Query, keyword_entity, words
from ..lifecycle.update import Conflict, UpdateAction, append_only, latest_wins
from ..lifecycle.views import StoreView
from ..memory.records import Claim, Experience, Record
from ..world.meaning import similarity

BELIEVABLE = 0.35  # stated confidence times track record
TIER = 1e9  # larger than any timestamp, so tiers always dominate recency
STAGES = ("encode", "update", "consolidate", "forget", "retrieve")


def flagged(text: str) -> bool:
    return "remember this" in text.lower()


def belief(item: Experience | Record, view: StoreView) -> float:
    return item.confidence * view.trust(item.source)


def states_something(e: Experience, view: StoreView) -> bool:
    return bool(e.claims)


def skip_untrusted(e: Experience, view: StoreView) -> bool:
    return bool(e.claims) and belief(e, view) >= BELIEVABLE


def skip_known(e: Experience, view: StoreView) -> bool:
    """Store only believable news. Repeated evidence for patterns is news, because votes matter."""
    return skip_untrusted(e, view) and not all(
        c.exclusive and any(r.claims[i].key == c.key and r.claims[i].value == c.value and r.claims[i].valid_until is None
                            for r, i in view.claims_about(c.subject, c.attribute))
        for c in e.claims)


def trusted_latest(conflict: Conflict, view: StoreView) -> UpdateAction:
    """The newest claim wins, unless it is clearly less believable than what it contradicts."""
    new = conflict.new_confidence * view.trust(conflict.new_source)
    old = conflict.old_confidence * view.trust(conflict.old_source)
    return UpdateAction.DISTRUST if new < 0.7 * old else latest_wins(conflict, view)


def _repeated(claim: Claim, record: Record, view: StoreView) -> bool:
    """A newer or summarizing record already says this."""
    return any(r.id != record.id and r.claims[i].key == claim.key and r.claims[i].value == claim.value
               and (r.kind == "abstract", r.recorded_at, r.id) > (record.kind == "abstract", record.recorded_at, record.id)
               for r, i in view.claims_about(claim.subject, claim.attribute))


def _tier(record: Record, view: StoreView) -> int:
    if not record.claims:
        return 0
    if record.kind == "raw" and belief(record, view) < BELIEVABLE:
        return 1
    if flagged(record.text) or record.kind == "abstract":
        return 4
    return 2 if all(_repeated(c, record, view) for c in record.claims) else 3


def keep_flagged(record: Record, view: StoreView) -> float:
    return record.recorded_at + TIER * (flagged(record.text) or record.kind == "abstract")


def tidy(record: Record, view: StoreView) -> float:
    """Drop chatter, then rumours, then repeats, then the oldest. Flagged notes and abstractions go last."""
    return _tier(record, view) * TIER + record.recorded_at


def tidy_frequent(record: Record, view: StoreView) -> float:
    """As tidy, but within a tier prefer what memory hears about most."""
    mentions = max((view.mentions(e) for e in record.entities), default=0)
    return _tier(record, view) * TIER + mentions * 1e5 + record.recorded_at


def keyword_trusted(query: Query, view: StoreView) -> dict[str, float]:
    """Keyword search that ignores sources with a poor record."""
    scores = keyword_entity(query, view)
    return {r.id: scores[r.id] * b if (b := belief(r, view)) >= BELIEVABLE or r.kind == "abstract" else 0.0
            for r in view.records()}


def by_meaning(query: Query, view: StoreView) -> dict[str, float]:
    """Trusted search that also matches topics said in other words."""
    scores = keyword_trusted(query, view)
    return {r.id: scores[r.id] * (1 + 2 * similarity(query.text, r.text)) for r in view.records()}


def time_aware(query: Query, view: StoreView) -> dict[str, float]:
    """Match who and what the question is about, then prefer facts true at the time it asks about.

    Exact wording is only a tie-breaker, so long notes are not punished for being long.
    """
    plain, wanted, asked = keyword_entity(query, view), set(query.entities), words(query.text)
    named, first = re.search(r"session (\d+)", query.text), "first hear" in query.text
    at = int(named[1]) * 100 + 99 if named else query.time
    scores = {}
    for r in view.records():
        match = len(wanted.intersection(r.entities)) + 2 * similarity(query.text, r.text) + 0.2 * plain[r.id]
        age = 1 - (r.recorded_at if r.released_from is None else r.released_from) / max(1, query.time)
        if first:  # who said it, and whether they were right, does not matter here
            match *= (3 if any(c.value in asked for c in r.claims) else 1) * (1 + age)
        elif any(not c.exclusive for c in r.claims):  # repeated outcomes: recent evidence counts most
            match *= 1.5 - age / 2 if r.kind == "raw" else 1.5
        elif r.kind == "raw" and belief(r, view) < BELIEVABLE:
            match = 0.0
        else:
            match *= belief(r, view) * (2 if any(c.holds_at(at) for c in r.claims) else 0.5)
            match *= 1 if named else 1.5 - age / 2
        scores[r.id] = match if plain[r.id] else 0.0
    return scores


def time_aware_varied(query: Query, view: StoreView) -> dict[str, float]:
    """Time-aware search that does not spend reading space on the same source repeating itself."""
    scores, seen = time_aware(query, view), set()
    for r in sorted(view.records(), key=lambda r: (-scores[r.id], r.id)):
        said = {(c.key, c.value, r.source) for c in r.claims if c.exclusive}
        if said and said <= seen:
            scores[r.id] *= 0.3
        seen |= said
    return scores


CHOICES = {
    "encode": {"all": store_all, "no chatter": states_something, "trusted": skip_untrusted, "only news": skip_known},
    "update": {"append": append_only, "latest": latest_wins, "trusted": trusted_latest},
    "consolidate": {"never": never, "recur": on_recurrence(3), "release": always_release},
    "forget": {"random": random_priority(0), "recency": recency, "user first": role_recency("user", 10),
               "flagged": keep_flagged, "tidy": tidy, "tidy frequent": tidy_frequent},
    "retrieve": {"keyword": keyword_entity, "trusted": keyword_trusted, "meaning": by_meaning, "time aware": time_aware,
                 "varied": time_aware_varied},
}
PLAINEST = ("all", "append", "never", "recency", "keyword")
DEFAULT = ("no chatter", "latest", "recur", "recency", "keyword")


def make_rules(names: tuple[str, ...], **changes) -> Rules:
    chosen = {stage: CHOICES[stage][name] for stage, name in zip(STAGES, names, strict=True)}
    return Rules(**{**chosen, "writer": majority_writer, **changes})
