"""G2 pilot and its longer follow-up: does training the stages jointly look promising enough for the full run?"""
from __future__ import annotations

import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..baselines.simple import make_rules
from ..policy.linear import linear_rules, start_weights
from ..policy.train import ARMS, Run
from .headroom import KINDS, SHARES, accuracy, grade, world

TRAIN_POOL = range(10_000, 10_200)  # training worlds not used for anything else
QUARTERS = (0.25, 0.5, 0.75, 1.0)
FEWEST, MOST = 2, 6  # training worlds per round
SAVE_EVERY = 10  # rounds
LONGEST_ROUND = 300  # seconds; anything beyond this is the computer sleeping, not work
LONGER = dict(rounds=400, arms=("sequential", "joint"), seeds=(3, 4, 5), first=500, minutes=115,
              train_pool=range(11_000, 13_400))


def _grades(task: tuple[str, int, np.ndarray]) -> np.ndarray:
    split, index, weights = task
    w, rules = world(split, index), linear_rules(weights)
    return np.array([grade(w, rules, s) for s in SHARES])


def _simple(task: tuple[str, int, list[tuple[str, ...]]]) -> np.ndarray:
    split, index, names = task
    return np.array([grade(world(split, index), make_rules(n), s) for n, s in zip(names, SHARES)])


def worlds_that_fit(speed: float, seconds_left: float, rounds_left: int, candidates: int) -> int:
    """How many worlds each candidate can be tried on without overrunning."""
    return int(np.clip(speed * seconds_left / (rounds_left * candidates), FEWEST, MOST))


def train(pool, rounds: int, seeds: tuple[int, ...], seconds: float, out: Path, arms: tuple[str, ...] = ARMS,
          train_pool: range = TRAIN_POOL) -> tuple[dict, list[int], bool]:
    """All runs advance together, so every arm has always used the same number of simulations.

    The number of worlds per round follows the measured speed, and is the same for every arm.
    Progress is saved regularly; calling this again with the same settings carries on from there.
    """
    order = {s: np.random.default_rng(100 + s).permutation(np.resize(train_pool, rounds * MOST)) for s in seeds}
    settings, progress = (rounds, seeds, arms, train_pool), out / "progress.pkl"
    runs = [Run(arm, seed, rounds) for seed in seeds for arm in arms]
    saved, used, spent, speed = {}, [], 0.0, 0.0
    if progress.exists():
        was, runs, saved, used, spent, speed = pickle.loads(progress.read_bytes())
        if was != settings:
            raise ValueError(f"{progress} belongs to a run with other settings")
        print(f"carrying on after round {len(used)}", flush=True)
    for step in range(len(used), rounds):
        left, began, tasks, sizes = seconds - spent, time.time(), [], []
        if left < 0:
            return saved, used, False
        worlds = worlds_that_fit(speed, 0.95 * left, rounds - step, len(runs) * runs[0].population)
        at = sum(used)
        for r in runs:
            todo = [("train", int(i), w) for w in r.propose() for i in order[r.seed][at:at + worlds]]
            tasks += todo
            sizes.append(len(todo))
        scores = np.array([accuracy(g).mean() for g in pool.map(_grades, tasks, chunksize=worlds)])
        took = min(time.time() - began, LONGEST_ROUND)
        spent += took
        now = len(tasks) / took
        speed = now if step < 3 else 0.7 * speed + 0.3 * now  # the first rounds include start-up
        used.append(worlds)
        for r, part in zip(runs, np.split(scores, np.cumsum(sizes)[:-1])):
            r.tell(part.reshape(r.population, worlds).mean(axis=1))
        for q in QUARTERS:
            if step + 1 == round(q * rounds):
                saved.update({(r.arm, r.seed, q): r.weights.copy() for r in runs})
                np.savez(out / "weights.npz", **{f"{a}_{s}_{int(100 * k)}": w for (a, s, k), w in saved.items()})
        if step == 0 or (step + 1) % SAVE_EVERY == 0:
            part_done = out / "progress.tmp"
            part_done.write_bytes(pickle.dumps((settings, runs, saved, used, spent, speed)))
            part_done.replace(progress)
            each = {a: round(100 * float(np.mean([p.mean() for r, p in zip(runs, np.split(scores, len(runs)))
                                                  if r.arm == a])), 1) for a in arms}
            print(f"round {step + 1}/{rounds}, {spent:.0f}s, {worlds} worlds, mean candidate score {each}", flush=True)
    return saved, used, True


def spread(x: np.ndarray, draws: int = 10_000) -> tuple[float, float, float]:
    """Mean and 95% interval of a seed x world table, resampling both."""
    rng, means = np.random.default_rng(0), np.empty(draws)
    for d in range(draws):
        rows = rng.integers(len(x), size=len(x))
        means[d] = x[rows][:, rng.integers(x.shape[1], size=x.shape[1])].mean()
    return float(x.mean()), *map(float, np.percentile(means, (2.5, 97.5)))


def decide(lead: tuple[float, float, float], last_gain: float) -> str:
    go, no_go = lead[0] >= 0.015, lead[2] < 0.03 and last_gain < 0.01
    return "Unclear" if go == no_go else "Go" if go else "No-go"


def decide_longer(lead: tuple[float, float, float], leads: list[float]) -> str:
    """The rule fixed in the longer run's plan. `leads` holds the lead at each quarter of training."""
    if lead[0] >= 0.03 and leads[2] - leads[3] <= 0.01:
        return "Holds"
    return "Gone" if lead[2] < 0.03 else "Not settled"


def run(out: Path, rounds: int, seeds: tuple[int, ...] = (0, 1, 2), first: int = 400, count: int = 100,
        workers: int = 8, minutes: float = 46, split: str = "dev", best: list | None = None,
        arms: tuple[str, ...] = ARMS, train_pool: range = TRAIN_POOL) -> dict:
    begin = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if best is None:
        best = [tuple(v) for v in json.loads(Path("results/g1b/headroom.json").read_text())["best_simple"].values()]
    with ProcessPoolExecutor(workers) as pool:
        saved, used, finished = train(pool, rounds, seeds, 60 * minutes, out, arms, train_pool)
        if not finished:
            print("STOPPED at the time limit; the arms are incomplete, so no comparison is made")
            return {}
        names, tests = list(saved), range(first, first + count)
        tasks = [(split, i, saved[n]) for i in tests for n in names]
        graded = np.array(list(pool.map(_grades, tasks, chunksize=9))).reshape(count, len(names), len(SHARES),
                                                                                len(KINDS), 2)
        plain = {"best simple": np.array(list(pool.map(_simple, [(split, i, best) for i in tests]))),
                 "starting weights": np.array(list(pool.map(_grades, [(split, i, start_weights()) for i in tests])))}
    acc = accuracy(graded)  # world x checkpoint x storage

    def arm(a: str, q: float = 1.0) -> np.ndarray:  # seed x world x storage
        return np.stack([acc[:, names.index((a, s, q))] for s in seeds])
    final = {a: arm(a) for a in arms}
    base = {k: accuracy(v) for k, v in plain.items()}
    rival = max((a for a in arms if a != "joint"), key=lambda a: final[a].mean())
    lead = spread((final["joint"] - final[rival]).mean(axis=2))
    curve = {a: [float(arm(a, q).mean()) for q in QUARTERS] for a in arms}
    leads = [j - o for j, o in zip(curve["joint"], curve[rival])]
    decision = (decide(lead, curve["joint"][3] - curve["joint"][2]) if "isolated" in arms
                else decide_longer(lead, leads))
    report = {
        "rounds": rounds, "seeds": seeds, "worlds_per_round": used, "simulations_per_run": sum(used) * 16 * 3,
        "accuracy": {**{k: [*map(float, v.mean(axis=0)), float(v.mean())] for k, v in base.items()},
                     **{a: [*map(float, v.mean(axis=(0, 1))), float(v.mean())] for a, v in final.items()}},
        "per_seed": {a: [float(x) for x in v.mean(axis=(1, 2))] for a, v in final.items()},
        "joint_minus": {a: spread((final["joint"] - final[a]).mean(axis=2)) for a in arms if a != "joint"},
        "minus_best_simple": {a: spread((final[a] - base["best simple"]).mean(axis=2)) for a in arms},
        "by_kind": {a: {k: float(graded[:, [names.index((a, s, 1.0)) for s in seeds], :, i, 0].sum()
                                 / graded[:, [names.index((a, s, 1.0)) for s in seeds], :, i, 1].sum())
                        for i, k in enumerate(KINDS)} for a in arms}
        | {k: {kind: float(v[:, :, i, 0].sum() / v[:, :, i, 1].sum()) for i, kind in enumerate(KINDS)}
           for k, v in plain.items()},
        "curve": curve, "rival": rival, "lead": lead, "leads": leads, "decision": decision,
        "minutes": (time.time() - begin) / 60,  # since the last start
    }
    (out / "pilot.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(out / "pilot_accuracy.npz", names=np.array([f"{a}_{s}_{q}" for a, s, q in names]), accuracy=acc,
                        **{k.replace(" ", "_"): v for k, v in base.items()})
    show(report)
    return report


def show(r: dict) -> None:
    def pts(x):
        return f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    print(f"\n{'accuracy %':<18}" + "".join(f"{s:>8.0%}" for s in SHARES) + f"{'mean':>8}   by seed")
    for k, v in r["accuracy"].items():
        print(f"{k:<18}" + "".join(f"{100 * a:>8.1f}" for a in v)
              + "   " + " ".join(f"{100 * s:.1f}" for s in r["per_seed"].get(k, [])))
    print("\nminus best simple: " + ", ".join(f"{a} {pts(v)}" for a, v in r["minus_best_simple"].items()))
    print("joint minus:       " + ", ".join(f"{a} {pts(v)}" for a, v in r["joint_minus"].items()))
    print("\nlearning curve % (quarter, half, three quarters, end)")
    for a, v in r["curve"].items():
        print(f"  {a:<12}" + " ".join(f"{100 * x:.1f}" for x in v))
    print(f"  {'joint lead':<12}" + " ".join(f"{100 * x:+.1f}" for x in r["leads"]))
    print(f"\n{'by question %':<18}" + "".join(f"{k:>14}" for k in KINDS))
    for a, v in r["by_kind"].items():
        print(f"{a:<18}" + "".join(f"{100 * v[k]:>14.1f}" for k in KINDS))
    print(f"\nlead over {r['rival']}: {pts(r['lead'])}  ->  {r['decision'].upper()}")
    print(f"{r['simulations_per_run']} simulated histories per run, {r['minutes']:.1f} minutes in all")
