"""Seeded random histories for stress tests and timing. Not the research world, which comes in G1."""
from __future__ import annotations

import random

from ..lifecycle.controller import History
from ..lifecycle.retrieve import Query
from ..memory.records import Claim, Experience

PEOPLE = ("asha", "ravi", "meera", "tom", "lena", "omar")
VALUES = {"language": ("python", "rust", "go"), "editor": ("vim", "emacs", "zed")}
TASKS = ("migration", "deploy", "backup", "import")
TOOLS = ("flyway", "ansible", "restic", "duckdb")
CHAT = "well anyway the weather was fine and we talked about lunch and the match for a while".split()


def random_history(seed: int, sessions: int = 15, per_session: int = 8, start: int = 0) -> History:
    rng = random.Random(seed)
    experiences, queries, time = [], [], start * 100
    for s in range(start, start + sessions):
        time = max(time, s * 100)
        for i in range(per_session):
            time += rng.randint(0, 5)
            experiences.append(_experience(rng, f"{s}-{i}", s, time))
        person, attribute = rng.choice(PEOPLE), rng.choice(tuple(VALUES))
        queries.append(Query(f"q{s}", s, time, f"what {attribute} does {person} use", (person,)))
    return History(f"random-{seed}", tuple(experiences), tuple(queries))


def _experience(rng: random.Random, id: str, session: int, time: int) -> Experience:
    source, confidence = rng.choice((("user", 0.9), ("assistant", 0.7), ("rumour", 0.3)))
    chat = " ".join(rng.choices(CHAT, k=rng.randint(3, 40)))
    kind, claims = rng.random(), []
    if kind < 0.45:
        person, attribute = rng.choice(PEOPLE), rng.choice(tuple(VALUES))
        since = max(0, time - rng.choice((0, 0, 0, 150)))  # some facts are learned late
        claims.append(Claim(person, attribute, rng.choice(VALUES[attribute]),
                            rng.choice((None, None, "work", "home")), valid_from=since))
    if 0.35 < kind < 0.75:
        task = rng.choice(TASKS)
        good = TOOLS[TASKS.index(task)]
        claims.append(Claim(task, "works_with", good if rng.random() < 0.8 else rng.choice(TOOLS),
                            valid_from=time, exclusive=False))
    facts = ". ".join(f"{c.subject} {c.attribute} {c.value} {c.context or ''}".strip() for c in claims)
    return Experience(id, session, time, source, f"{facts}. {chat}" if facts else chat, tuple(claims),
                      tuple(dict.fromkeys(c.subject for c in claims)), confidence=confidence)
