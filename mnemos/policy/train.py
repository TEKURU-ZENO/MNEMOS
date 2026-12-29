"""Three ways to train the same controller on the same number of simulated histories."""
from __future__ import annotations

import warnings

import numpy as np

from .guided import GUIDED_SIZE
from .linear import FEATURES, HEADS, SIZE, SLICES, start_weights

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import cma

STAGES = tuple(FEATURES)
ARMS = ("isolated", "sequential", "joint")
STEP = 0.4  # initial search width


def parts(size: int) -> dict[str, np.ndarray]:
    """Which weights belong to each stage, and to all of them. Rule weights sit after the others."""
    if size not in (SIZE, GUIDED_SIZE):
        raise ValueError(f"no controller has {size} weights")
    found, at = {"all": np.arange(size)}, SIZE
    for stage in STAGES:
        own = np.arange(SLICES[stage].start, SLICES[stage].stop)
        if size == GUIDED_SIZE:
            own = np.concatenate([own, np.arange(at, at + HEADS[stage])])
            at += HEADS[stage]
        found[stage] = own
    return found


class Run:
    """One arm with one seed. Each round proposes candidates and is told how well they did."""

    def __init__(self, arm: str, seed: int, rounds: int, population: int = 16, start: np.ndarray | None = None,
                 step: float | dict[str, float] = STEP):
        if rounds % (2 * len(STAGES)):
            raise ValueError("rounds must divide evenly between two passes over the stages")
        self.arm, self.seed, self.rounds, self.population, self.step = arm, seed, rounds, population, step
        self.start = start_weights() if start is None else start.copy()
        self.weights = self.start.copy()  # the best estimate so far
        self._parts = parts(len(self.start))
        self.done = 0
        self._random = np.random.RandomState(1 + 1000 * seed + 10 * ARMS.index(arm))  # its own, so runs never mix
        self._searches: dict[str, cma.CMAEvolutionStrategy] = {}

    def _stage(self) -> str:
        if self.arm == "joint":
            return "all"
        if self.arm == "isolated":  # take turns, so a partly trained run is still meaningful
            return STAGES[self.done % len(STAGES)]
        return STAGES[self.done // (self.rounds // (2 * len(STAGES))) % len(STAGES)]

    def propose(self) -> list[np.ndarray]:
        stage = self._stage()
        part = self._parts[stage]
        starting = self.arm == "sequential" and self.done % (self.rounds // (2 * len(STAGES))) == 0
        if stage not in self._searches or starting:
            second_pass = self.arm == "sequential" and self.done >= self.rounds // 2
            step = self.step[stage] if isinstance(self.step, dict) else self.step
            self._searches[stage] = cma.CMAEvolutionStrategy(
                self.weights[part], step / 2 if second_pass else step,
                {"seed": np.nan, "randn": self._random.randn, "popsize": self.population, "verbose": -9})
        self._asked = self._searches[stage].ask()
        # isolated training must not see what the other stages have learned
        base = self.start if self.arm == "isolated" else self.weights
        out = []
        for x in self._asked:
            w = base.copy()
            w[part] = x
            out.append(w)
        return out

    def tell(self, scores: np.ndarray) -> None:
        search = self._searches[self._stage()]
        search.tell(self._asked, [-float(s) for s in scores])
        self.weights = self.weights.copy()
        self.weights[self._parts[self._stage()]] = search.result.xfavorite
        self.done += 1
