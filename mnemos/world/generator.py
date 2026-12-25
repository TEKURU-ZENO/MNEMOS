"""MNEMOS-World: simulated months of work with a known truth behind them.

Assumption built in on purpose: what gets asked is partly predictable, because important things are
mentioned more often and one-off facts are sometimes flagged. Real data has to confirm that this holds.
"""
from __future__ import annotations

import random
import zlib
from dataclasses import dataclass, field

from ..lifecycle.controller import History
from ..lifecycle.retrieve import Query
from ..memory.records import METADATA_COST, Claim, Experience, Record
from ..memory.tokens import count_tokens
from .meaning import PHRASES
from .reader import Question, read

SPLITS = ("train", "dev", "test")
# attribute: possible values. How people phrase each attribute is in meaning.py.
FACTS = {
    "train": {"language": ("python", "rust", "go", "java", "ruby"), "editor": ("vim", "emacs", "zed", "nano", "helix"),
              "city": ("pune", "oslo", "lima", "quito", "turin"), "car": ("fiat", "volvo", "skoda", "honda", "mazda"),
              "diet": ("vegan", "keto", "paleo", "halal", "kosher"),
              "sport": ("tennis", "rowing", "judo", "cricket", "rugby"),
              "instrument": ("piano", "violin", "cello", "flute", "banjo"),
              "bank": ("monzo", "chase", "hsbc", "barclays", "citi")},
    "dev": {"database": ("postgres", "mysql", "sqlite", "redis", "neo4j"),
            "framework": ("django", "flask", "rails", "svelte", "laravel"),
            "office": ("delhi", "cairo", "tokyo", "porto", "perth"),
            "phone": ("pixel", "nokia", "iphone", "sony", "motorola"),
            "pet": ("parrot", "beagle", "hamster", "gecko", "rabbit"),
            "airline": ("ryanair", "emirates", "qantas", "lufthansa", "finnair"),
            "supplier": ("staples", "ryman", "viking", "muji", "lyreco"),
            "course": ("pottery", "spanish", "welding", "drama", "sewing")},
    "test": {"browser": ("firefox", "chrome", "safari", "brave", "opera"),
             "shell": ("bash", "zsh", "fish", "nushell", "ksh"),
             "airport": ("heathrow", "changi", "narita", "schiphol", "gatwick"),
             "camera": ("leica", "canon", "nikon", "fujifilm", "pentax"),
             "drink": ("espresso", "matcha", "cocoa", "chai", "kefir"),
             "game": ("chess", "catan", "azul", "risk", "gomoku"),
             "newspaper": ("guardian", "lemonde", "elpais", "times", "hindu"),
             "hotel": ("hilton", "hyatt", "ibis", "novotel", "marriott")},
}
CONTEXTS = {"train": ("reports", "systems"), "dev": ("research", "clients"), "test": ("travel", "teaching")}
ONE_OFF = {"train": ("recovery code", "door code"), "dev": ("licence key", "invoice number"),
           "test": ("badge number", "vault pin")}
TOOLS = {"train": ("flyway", "ansible", "restic", "duckdb", "terraform", "packer"),
         "dev": ("airflow", "dagster", "spark", "kafka", "luigi", "celery"),
         "test": ("bazel", "ninja", "gradle", "maven", "meson", "scons")}
TRIVIA = {"lunch": ("pasta", "soup", "salad", "curry"), "mood": ("cheerful", "tired", "bored", "calm"),
          "music": ("jazz", "rock", "folk", "techno")}
CHAT = ("well anyway the weather was fine and we talked about lunch and the match for a while then someone told a "
        "long story about a train that was late again which made everyone laugh before the meeting started").split()
# how sure a source sounds: mean and spread. Bad colleagues sound almost as sure as good ones.
TONE = {"user": (0.85, 0.07), "assistant": (0.72, 0.10), "good": (0.72, 0.10), "bad": (0.64, 0.10)}
SYLLABLES = "ka ri mo ten lu sha vor bel ni das po mir el tan ro gi sul wen ax dor".split()
WRONG = ("rumour", "mistake")  # labels of false statements
QUESTION_MIX = {"current": 0.25, "past": 0.15, "learned": 0.10, "rare": 0.15, "transfer": 0.20, "unanswerable": 0.15}


@dataclass(frozen=True, slots=True)
class WorldConfig:
    sessions: int = 60
    per_session: int = 8
    people: int = 3  # few, as in real chat histories, so a name alone does not find the answer
    conditions: int = 10
    one_offs: int = 16
    questions: int = 40
    junk: float = 0.40  # share of trivia and chatter
    changes: float = 0.7  # chance that a fact or pattern changes, tried twice
    pattern_noise: float = 0.2
    bad_source: float = 0.20  # share of notes from unreliable colleagues
    bad_wrong: float = 0.75  # how often those notes are wrong
    companions: float = 0.6  # chance a note mentions somebody else in passing
    interest: float = 1.0  # how strongly questions follow what is talked about


@dataclass(frozen=True, slots=True)
class World:
    history: History
    questions: dict[str, Question]
    labels: dict[str, str]  # hidden kind of each experience, for checks only

    @property
    def raw_tokens(self) -> int:
        return sum(count_tokens(e.text) + METADATA_COST for e in self.history.experiences)


@dataclass(slots=True)
class Slot:
    """Something true about the world, which may change over time."""

    subject: str
    attribute: str
    context: str | None
    importance: float
    segments: list[tuple[int, str]] = field(default_factory=list)  # (first session, value)

    def value(self, session: int) -> str | None:
        return next((v for start, v in reversed(self.segments) if start <= session), None)

    def start(self, session: int) -> int:
        return next(start for start, _ in reversed(self.segments) if start <= session)


class _Maker:
    def __init__(self, seed: int, split: str, config: WorldConfig):
        self.rng, self.split, self.c = random.Random(seed), split, config
        self.used: set[str] = set()
        self.people = [self.name() for _ in range(config.people)]
        self.slots = self._make_facts()
        self.ghosts = self.slots[-6:]  # only ever the subject of rumours
        self.slots = self.slots[:-6]
        self.patterns = [self._timeline(Slot(f"{self.name()}-cluster", "works_with", None, self.weight()),
                                        TOOLS[split], 0) for _ in range(config.conditions)]
        self.one_offs = self._make_one_offs()
        colleagues = [self.name() for _ in range(5)]
        self.bad, self.good = colleagues[:2], colleagues[2:]
        self.experiences: list[Experience] = []
        self.labels: dict[str, str] = {}

    # Truth

    def name(self) -> str:
        """Names are divided between splits by a fixed hash, so no name appears in two splits."""
        while True:
            n = "".join(self.rng.choices(SYLLABLES, k=3))
            if n not in self.used and SPLITS[zlib.crc32(n.encode()) % 3] == self.split:
                self.used.add(n)
                return n

    def weight(self) -> float:
        return self.rng.paretovariate(1.2)

    def _timeline(self, slot: Slot, values: tuple[str, ...], first: int) -> Slot:
        n = 1 + sum(self.rng.random() < self.c.changes for _ in range(2))
        starts = [first] + sorted(self.rng.sample(range(first + 6, self.c.sessions - 4), n - 1))
        slot.segments = list(zip(starts, self.rng.sample(values, n)))
        return slot

    def _make_facts(self) -> list[Slot]:
        slots = []
        for person in self.people:
            for attribute in sorted(FACTS[self.split]):
                weight = self.weight()
                contexts = CONTEXTS[self.split] if self.rng.random() < 0.3 else (None,)
                for context in contexts:
                    slots.append(self._timeline(Slot(person, attribute, context, weight * self.rng.uniform(0.5, 1.5)),
                                                FACTS[self.split][attribute],
                                                self.rng.randrange(self.c.sessions // 3)))
        self.rng.shuffle(slots)
        return slots

    def _make_one_offs(self) -> dict[int, list[Slot]]:
        told: dict[int, list[Slot]] = {}
        for _ in range(self.c.one_offs):
            s = self.rng.randrange(self.c.sessions - 5)
            slot = Slot(f"{self.name()}-project", self.rng.choice(ONE_OFF[self.split]), None, 1.0,
                        [(s, str(self.rng.randrange(1000, 9999)))])
            told.setdefault(s, []).append(slot)
        return told

    # Experiences

    def add(self, session: int, label: str, text: str, claims=(), entities=(), source=None) -> None:
        rng = self.rng
        n = sum(1 for e in reversed(self.experiences[-40:]) if e.session == session)
        source = source or rng.choices(("user", "assistant", rng.choice(self.good)), (0.5, 0.2, 0.3))[0]
        mean, spread = TONE[source if source in TONE else "bad" if source in self.bad else "good"]
        confidence = round(min(0.98, max(0.3, rng.gauss(mean, spread))), 2)
        chat = " ".join(rng.choices(CHAT, k=rng.randint(0, 45)))
        if rng.random() < self.c.companions:
            other = rng.choice(self.people)
            if other not in entities:
                chat, entities = f"{chat} with {other}".strip(), (*entities, other)
        eid = f"{session}-{n}"
        self.labels[eid] = label
        self.experiences.append(Experience(eid, session, session * 100 + n, source, f"{text} {chat}".strip(),
                                           tuple(claims), tuple(entities), confidence=confidence))

    def say(self, slot: Slot, value: str, session: int, label: str, since: int | None = None, source=None) -> None:
        n = sum(1 for e in reversed(self.experiences[-40:]) if e.session == session)
        phrase = self.rng.choice(PHRASES[slot.attribute][0])
        where = f" for {slot.context}" if slot.context else ""
        when = f" since session {since}" if since is not None else ""
        self.add(session, label, f"Note that {slot.subject} {phrase}{where} is {value}{when}.",
                 [Claim(slot.subject, slot.attribute, value, slot.context,
                        valid_from=session * 100 + n if since is None else since * 100)], [slot.subject], source)

    def pick(self, slots: list[Slot], session: int, strength: float = 1.0) -> Slot | None:
        live = [s for s in slots if s.segments[0][0] <= session]
        return self.rng.choices(live, [s.importance ** strength for s in live])[0] if live else None

    def tell_session(self, session: int) -> None:
        told = [lambda s=s: self.tell_one_off(s, session) for s in self.one_offs.get(session, ())]
        told += [lambda: self.tell_something(session)] * max(0, self.c.per_session - len(told))
        self.rng.shuffle(told)
        for tell in told:
            tell()

    def tell_one_off(self, slot: Slot, session: int) -> None:
        lead = "Important, remember this: the" if self.rng.random() < 0.5 else "The"
        value = slot.segments[0][1]
        self.add(session, "rare", f"{lead} {slot.subject} {slot.attribute} is {value}.",
                 [Claim(slot.subject, slot.attribute, value, valid_from=session * 100)], [slot.subject], "user")

    def tell_something(self, session: int) -> None:
        rng, roll = self.rng, self.rng.random()
        if roll < self.c.junk / 2:
            return self.add(session, "chatter", " ".join(rng.choices(CHAT, k=8)))
        if roll < self.c.junk:
            person, attribute = rng.choice(self.people), rng.choice(sorted(TRIVIA))
            value = rng.choice(TRIVIA[attribute])
            lead = "Important, remember this: " if rng.random() < 0.05 else ""
            return self.add(session, "trivia", f"{lead}{person} {attribute} was {value}.",
                            [Claim(person, attribute, value, valid_from=session * 100, exclusive=False)], [person])
        if roll < self.c.junk + self.c.bad_source:
            unknown = rng.random() < 0.4  # a topic nobody reliable ever speaks about
            slot = self.pick(self.ghosts if unknown else self.slots, session)
            if slot:
                true = slot.value(session)
                wrong = unknown or rng.random() < self.c.bad_wrong
                value = rng.choice([v for v in FACTS[self.split][slot.attribute] if v != true]) if wrong else true
                return self.say(slot, value, session, "rumour" if wrong else "fact", source=rng.choice(self.bad))
        if rng.random() < 0.4:
            slot = self.pick(self.patterns, session)
            good = slot.value(session)
            tool = good if rng.random() >= self.c.pattern_noise else rng.choice(
                [t for t in TOOLS[self.split] if t != good])
            return self.add(session, "pattern", f"Task {rng.randrange(1000)} on {slot.subject}: {tool} worked.",
                            [Claim(slot.subject, "works_with", tool, valid_from=session * 100, exclusive=False)],
                            [slot.subject])
        slot = self.pick(self.slots, session)
        if slot is None:
            return self.add(session, "chatter", " ".join(rng.choices(CHAT, k=8)))
        past = [i for i, (start, _) in enumerate(slot.segments[:-1]) if slot.segments[i + 1][0] <= session]
        if past and rng.random() < 0.15:
            start, value = slot.segments[rng.choice(past)]
            return self.say(slot, value, session, "late", since=start)
        value = slot.value(session)
        if rng.random() < 0.03:
            wrong = rng.choice([v for v in FACTS[self.split][slot.attribute] if v != value])
            return self.say(slot, wrong, session, "mistake", source="assistant")
        self.say(slot, value, session, "fact", since=slot.start(session) if rng.random() < 0.3 else None)

    # Questions

    def ask(self, kind: str, session: int) -> tuple[Question, str] | None:
        rng, now = self.rng, session * 100 + 99
        qid = f"q{rng.getrandbits(48):012x}"
        if kind == "rare":
            told = [s for t, slots in self.one_offs.items() if t <= session for s in slots]
            if not told:
                return None
            slot = rng.choice(told)
            return (Question(qid, kind, slot.subject, slot.attribute, None, now, session, slot.segments[0][1]),
                    f"What is the {slot.subject} {slot.attribute}?")
        if kind == "transfer":
            slot = self.pick(self.patterns, session, self.c.interest)
            seen = sum(e.claims[0].subject == slot.subject for e in self.experiences
                       if self.labels[e.id] == "pattern" and slot.start(session) <= e.session <= session)
            if seen < 3:
                return None
            return (Question(qid, kind, slot.subject, slot.attribute, None, now, session, slot.value(session)),
                    f"Which tool should work for new task {rng.randrange(1000, 2000)} on {slot.subject}?")
        slot = self.pick(self.ghosts if kind == "unanswerable" else self.slots, session, self.c.interest)
        if slot is None:
            return None
        phrase = rng.choice(PHRASES[slot.attribute][0])
        topic = f"{slot.subject} {phrase}" + (f" for {slot.context}" if slot.context else "")
        base = (qid, kind, slot.subject, slot.attribute, slot.context)
        if kind == "unanswerable":
            return Question(*base, now, session, None), f"What is {topic}?"
        if kind == "current":
            return Question(*base, now, session, slot.value(session)), f"What is {topic}?"
        said = [(e, c) for e in self.experiences if e.session <= session and self.labels[e.id] in ("fact", "late")
                for c in e.claims if c.key == (slot.subject, slot.attribute, slot.context)]
        if not said:
            return None
        e, claim = rng.choice(said)
        if kind == "learned":
            first = min(x.session for x in self.experiences
                        for c in x.claims if c.key == claim.key and c.value == claim.value)
            return (Question(*base, now, session, first, claim.value),
                    f"In which session did you first hear that {topic} is {claim.value}?")
        ends = [start for start, _ in slot.segments if start * 100 > claim.valid_from]
        end = min([ends[0] * 100 - 1] if ends else [], default=now)
        if end >= now or end < claim.valid_from:
            return None  # still true, so not a question about the past
        at = rng.randint(claim.valid_from, end)
        return Question(*base, at, session, claim.value), f"What was {topic} back in session {at // 100}?"


def make_world(seed: int, split: str = "train", config: WorldConfig = WorldConfig()) -> World:
    m = _Maker(seed, split, config)
    for session in range(config.sessions):
        m.tell_session(session)
    records = [Record.from_experience(e) for e in m.experiences]
    kinds, weights = tuple(QUESTION_MIX), tuple(QUESTION_MIX.values())
    questions, queries = {}, []
    while len(questions) < config.questions:
        kind, session = m.rng.choices(kinds, weights)[0], m.rng.randrange(config.sessions // 3, config.sessions)
        for _ in range(40):  # keep the mix steady by retrying the same kind
            made = m.ask(kind, session)
            if made and _fair(made[0], records, m.labels):
                q, text = made
                questions[q.id] = q
                queries.append(Query(q.id, session, session * 100 + 99, text, (q.subject,)))
                break
            session = m.rng.randrange(config.sessions // 3, config.sessions)
    return World(History(f"{split}-{seed}", tuple(m.experiences), tuple(queries)), questions, m.labels)


def _fair(q: Question, records: list[Record], labels: dict[str, str]) -> bool:
    """The answer must have been stated by the time it is asked."""
    told = [r for r in records if r.session <= q.after_session and any(c.subject == q.subject for c in r.claims)]
    if q.kind == "unanswerable":
        return read(q, [r for r in told if labels[r.id] not in WRONG]) is None
    return any(read(q, [r]) == q.answer for r in told)
