"""The world was frozen on 2026-12-24, before any training. Changing it invalidates every result so far."""
import hashlib

import pytest

from mnemos.world.splits import load_world

FROZEN = {
    ("train", 0): "9a30d1dcca05f3aa",
    ("train", 1): "709dcf759085813b",
    ("train", 400): "f6a987eb58619139",
    ("dev", 0): "2ae5dcd6e2bb38ec",
    ("dev", 1): "18be85f6d63ccd54",
    ("dev", 400): "d1865fb958a8ab49",
}


@pytest.mark.parametrize("split, index", FROZEN)
def test_worlds_are_exactly_as_frozen(split, index):
    w = load_world(split, index)
    seen = repr((w.history, sorted(w.questions.items()), sorted(w.labels.items())))
    assert hashlib.sha256(seen.encode()).hexdigest()[:16] == FROZEN[split, index]
