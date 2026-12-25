"""Different ways of saying the same thing, and a stand-in for embedding search over them.

Real text gets real embeddings at G3. Here a phrase book plays that part. Like real embeddings it is
imperfect: closely related topics look partly alike.
"""
from __future__ import annotations

import re
from functools import lru_cache

# attribute: (ways to say it, related attribute it is easily confused with). The two ways share no words.
PHRASES = {
    "language": (("coding language", "preferred syntax"), "editor"),
    "editor": (("editor", "code writing app"), "language"),
    "city": (("home city", "place of residence"), "bank"),
    "bank": (("bank", "money account provider"), "city"),
    "car": (("usual car", "daily vehicle"), "sport"),
    "sport": (("favourite sport", "athletic pastime"), "car"),
    "diet": (("diet", "eating plan"), "instrument"),
    "instrument": (("musical instrument", "thing played on stage"), "diet"),
    "database": (("database", "data store"), "framework"),
    "framework": (("web framework", "site toolkit"), "database"),
    "office": (("office", "work location"), "supplier"),
    "supplier": (("paper supplier", "stationery vendor"), "office"),
    "phone": (("mobile phone", "handset model"), "airline"),
    "airline": (("airline", "flying carrier"), "phone"),
    "pet": (("pet", "animal at home"), "course"),
    "course": (("evening course", "night class"), "pet"),
    "browser": (("browser", "web viewer"), "shell"),
    "shell": (("shell", "command prompt"), "browser"),
    "airport": (("home airport", "usual departure hub"), "hotel"),
    "hotel": (("hotel chain", "lodging brand"), "airport"),
    "camera": (("camera", "photo gear"), "newspaper"),
    "newspaper": (("newspaper", "daily press"), "camera"),
    "drink": (("morning drink", "breakfast beverage"), "game"),
    "game": (("board game", "tabletop favourite"), "drink"),
}
RELATED = 0.5


@lru_cache(maxsize=200_000)
def topics(text: str) -> frozenset[str]:
    said = f" {' '.join(re.findall(r'[a-z0-9]+', text.lower()))} "
    return frozenset(a for a, (ways, _) in PHRASES.items() if any(f" {w} " in said for w in (*ways, a)))


def similarity(a: str, b: str) -> float:
    """1 for the same topic, 0.5 for a related one, otherwise 0."""
    x, y = topics(a), topics(b)
    if x & y:
        return 1.0
    return RELATED if any(PHRASES[t][1] in y for t in x) or any(PHRASES[t][1] in x for t in y) else 0.0
