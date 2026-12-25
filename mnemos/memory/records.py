"""Immutable memory records. A change always produces a new version."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .tokens import count_tokens

METADATA_COST = 8


@dataclass(frozen=True, slots=True)
class Claim:
    """One fact. Validity lives here because one record can hold several facts."""

    subject: str
    attribute: str
    value: str
    context: str | None = None
    valid_from: int = 0
    valid_until: int | None = None
    closed_at: int | None = None  # when the system learned the fact had ended
    believed: bool = True
    exclusive: bool = True  # only one value can hold at a time
    except_contexts: tuple[str, ...] = ()

    @property
    def key(self) -> tuple[str, str, str | None]:
        return (self.subject, self.attribute, self.context)

    def overlaps(self, other: "Claim") -> bool:
        return ((self.valid_until is None or other.valid_from < self.valid_until)
                and (other.valid_until is None or self.valid_from < other.valid_until))

    def holds_at(self, time: int) -> bool:
        return self.believed and self.valid_from <= time and (self.valid_until is None or time < self.valid_until)


@dataclass(frozen=True, slots=True)
class Experience:
    id: str
    session: int
    time: int
    source: str
    text: str
    claims: tuple[Claim, ...] = ()
    entities: tuple[str, ...] = ()
    stated: bool = True
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class Record:
    id: str
    kind: str  # "raw" or "abstract"
    text: str
    claims: tuple[Claim, ...]
    entities: tuple[str, ...]
    recorded_at: int
    session: int
    source: str
    stated: bool
    confidence: float
    evidence_ids: tuple[str, ...] = ()
    released_count: int = 0
    released_from: int | None = None
    released_to: int | None = None

    @property
    def cost(self) -> int:
        return count_tokens(self.text) + METADATA_COST + len(self.evidence_ids)

    @classmethod
    def from_experience(cls, e: Experience) -> "Record":
        return cls(e.id, "raw", e.text, e.claims, e.entities, e.time, e.session, e.source, e.stated, e.confidence)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Record":
        claims = tuple(Claim(**{**c, "except_contexts": tuple(c["except_contexts"])}) for c in d["claims"])
        return cls(**{**d, "claims": claims, "entities": tuple(d["entities"]),
                      "evidence_ids": tuple(d["evidence_ids"])})
