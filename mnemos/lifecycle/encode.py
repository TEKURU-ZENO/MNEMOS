"""Stage 1: is this experience worth storing?"""
from __future__ import annotations

from typing import Callable

from ..memory.records import Experience
from .views import StoreView

EncodeRule = Callable[[Experience, StoreView], bool]


def store_all(experience: Experience, view: StoreView) -> bool:
    return True


def skip_chatter(experience: Experience, view: StoreView) -> bool:
    return bool(experience.claims or experience.entities)
