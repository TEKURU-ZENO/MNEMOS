"""Training, development and sealed test worlds."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .generator import World, WorldConfig, make_world

START = {"train": 0, "dev": 10_000_000, "test": 20_000_000}
OPENINGS = Path(__file__).resolve().parents[2] / "test_openings.log"


def seed_for(split: str, index: int, reason: str | None = None, log: Path = OPENINGS) -> int:
    if split == "test":
        if not reason:
            raise PermissionError("test worlds are sealed; give a reason, which will be logged")
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} world {index}: {reason}\n")
    return START[split] + index


def load_world(split: str, index: int, config: WorldConfig = WorldConfig(), reason: str | None = None) -> World:
    return make_world(seed_for(split, index, reason), split, config)
