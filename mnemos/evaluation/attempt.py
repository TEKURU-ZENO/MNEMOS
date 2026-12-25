"""The single time-limited attempt to beat the best simple rules by 5 points.

Every number that decides the outcome was fixed in docs/superpowers/plans/2026-12-25-g2-controller-attempt.md.
"""
from __future__ import annotations

import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..baselines.simple import make_rules
from ..policy.guided import guided_rules, guided_start
from ..policy.linear import SIZE, linear_rules
from ..policy.train import Run
from .headroom import KINDS, SHARES, accuracy, grade, interval, world
from .pilot import LONGEST_ROUND, SAVE_EVERY

TARGET, HALFWAY = 0.05, 0.02
FEWEST, MOST = 4, 10  # training worlds per candidate and round
BEST = (("all", "trusted", "release", "tidy", "trusted"),  # best simple rules at 5%, 15% and 30%, from G1b
        ("trusted", "trusted", "recur", "tidy", "varied"),
        ("trusted", "trusted", "recur", "tidy", "time aware"))
STEPS = {"plain": 0.4, "rule": 0.05}  # a wide first step would throw the head start away
RUNS = tuple((k, kind, copy) for k, kinds in enumerate((("plain", "rule"), ("plain", "rule"), ("rule",)))
             for copy in (0, 1) for kind in kinds)  # storage limit, start, training seed
ATTEMPT = dict(runs=RUNS, rounds=300, minutes=105, train_pool=range(14_000, 17_000), validation=range(400, 500),
               comparison=range(600, 700), old="results/g2-longer/weights.npz")
OLD_PICKS = ("joint_4_100", "sequential_3_100", None)  # chosen in the diagnosis; None is the simple rules


def label(run: tuple[int, str, int]) -> str:
    return f"{SHARES[run[0]]:.0%} {run[1]} {'AB'[run[2]]}"


def choose(validation: dict[str, float], simple: float) -> str:
    best = max(validation, key=validation.__getitem__)
    return best if validation[best] > simple else "simple"


def halfway(lead: float) -> bool:
    """May training go on?"""
    return lead >= HALFWAY


def verdict(lead: tuple[float, float, float]) -> str:
    return "Pass" if lead[0] >= TARGET and lead[1] > 0 else "Stop"


def worlds_that_fit(speed: float, seconds_left: float, rounds_left: int, candidates: int) -> int:
    return int(np.clip(speed * seconds_left / (rounds_left * candidates), FEWEST, MOST))


def _grades(task: tuple[str, int, int, tuple[str, ...], np.ndarray | None]) -> np.ndarray:
    split, index, k, names, weights = task
    rules = (make_rules(names) if weights is None else linear_rules(weights) if len(weights) == SIZE
             else guided_rules(weights, names))
    return grade(world(split, index), rules, SHARES[k])


def _measure(pool, options: list[tuple[int, np.ndarray | None]], split: str, worlds: range) -> np.ndarray:
    """Grades of every option (storage limit, weights) on every world: option x world x kind x 2."""
    tasks = [(split, i, k, BEST[k], w) for i in worlds for k, w in options]
    got = np.array(list(pool.map(_grades, tasks, chunksize=len(options))))
    return got.reshape(len(worlds), len(options), *got.shape[1:]).swapaxes(0, 1)


def _select(pool, runs: tuple, weights: list[np.ndarray], split: str, worlds: range) -> dict:
    """Pick an option for each limit on the validation worlds."""
    options = [(k, None) for k in range(len(SHARES))] + [(r[0], w) for r, w in zip(runs, weights)]
    acc = accuracy(_measure(pool, options, split, worlds)).mean(axis=1)
    simple, scores = acc[:len(SHARES)], {label(r): float(a) for r, a in zip(runs, acc[len(SHARES):])}

    def pick(allowed) -> list[str]:
        return [choose({label(r): scores[label(r)] for r in runs if r[0] == k and r[2] in allowed}, float(simple[k]))
                for k in range(len(SHARES))]
    chosen = pick((0, 1))
    lead = float(np.mean([0.0 if c == "simple" else scores[c] - simple[k] for k, c in enumerate(chosen)]))
    return {"simple": simple.tolist(), "scores": scores, "chosen": chosen, "lead": lead,
            "chosen_by_seed": {"A": pick((0,)), "B": pick((1,))}}


def run(out: Path, pool=None, split: str = "dev", workers: int = 8, **changes) -> dict:
    """Runs ATTEMPT. `changes` and `split` are for tests and trials."""
    out.mkdir(parents=True, exist_ok=True)
    done = out / "attempt.json"
    if done.exists():
        raise FileExistsError(f"{done} exists: there is only one attempt")
    if pool is None:
        with ProcessPoolExecutor(workers) as own:
            return run(out, own, split, **changes)
    s = {**ATTEMPT, **changes}
    runs, rounds, minutes, train_pool, validation, comparison, old = (s[k] for k in ATTEMPT)
    settings = (runs, rounds, train_pool, validation, comparison, split)
    progress = out / "progress.pkl"
    order = [np.random.default_rng(200 + c).permutation(np.resize(train_pool, rounds * MOST))
             for c in (0, 1)]
    searches = [Run("joint", 100 + i, rounds, start=guided_start(kind), step=STEPS[kind])
                for i, (_, kind, _) in enumerate(runs)]
    used, spent, speed = [], 0.0, 0.0
    if progress.exists():
        was, searches, used, spent, speed = pickle.loads(progress.read_bytes())
        if was != settings:
            raise ValueError(f"{progress} belongs to an attempt with other settings")
        print(f"carrying on after round {len(used)}", flush=True)

    def save() -> None:
        part_done = out / "progress.tmp"
        part_done.write_bytes(pickle.dumps((settings, searches, used, spent, speed)))
        part_done.replace(progress)

    def finish(report: dict) -> dict:
        np.savez(out / "weights.npz", **{label(r): s.weights for r, s in zip(runs, searches)})
        report = {"rounds_done": len(used), "worlds_per_round": used, "histories_per_run": 16 * sum(used),
                  "minutes": spent / 60, **report}
        part_done = out / "attempt.tmp"
        part_done.write_text(json.dumps(report, indent=2), encoding="utf-8")
        part_done.replace(done)
        show(report)
        return report

    for step in range(len(used), rounds):
        left = 60 * minutes - spent
        if step and left <= 0:
            print(f"time is up after round {step}", flush=True)
            break
        if step == rounds // 2:
            half = _select(pool, runs, [s.weights for s in searches], split, validation)
            print(f"halfway: {half['chosen']}, lead on validation worlds {100 * half['lead']:+.1f}", flush=True)
            if not halfway(half["lead"]):
                return finish({"outcome": "Stop", "stopped_halfway": True, "validation": half})
        began = time.time()
        worlds, at = worlds_that_fit(speed, 0.95 * left, rounds - step, sum(s.population for s in searches)), sum(used)
        tasks = [("train", int(i), k, BEST[k], w) for (k, _, copy), s in zip(runs, searches) for w in s.propose()
                 for i in order[copy][at:at + worlds]]
        scores = np.array([accuracy(g) for g in pool.map(_grades, tasks, chunksize=worlds)])
        scores = scores.reshape(len(runs), -1, worlds).mean(axis=2)
        for s, mine in zip(searches, scores):
            s.tell(mine)
        took = min(time.time() - began, LONGEST_ROUND)
        spent, now = spent + took, len(tasks) / max(took, 1e-9)
        speed = now if step < 3 else 0.7 * speed + 0.3 * now  # the first rounds include start-up
        used.append(worlds)
        if step == 0 or (step + 1) % SAVE_EVERY == 0:
            save()
            print(f"round {step + 1}/{rounds}, {spent:.0f}s, {worlds} worlds, mean candidate score "
                  + ", ".join(f"{label(r)} {100 * m:.1f}" for r, m in zip(runs, scores.mean(axis=1))), flush=True)
    save()
    picked = _select(pool, runs, [s.weights for s in searches], split, validation)
    print(f"chosen on validation worlds: {picked['chosen']}, lead there {100 * picked['lead']:+.1f}", flush=True)
    return finish(_compare(pool, runs, [s.weights for s in searches], picked, split, comparison, old))


def _compare(pool, runs: tuple, weights: list[np.ndarray], picked: dict, split: str, worlds: range,
             old: str | None) -> dict:
    n, names = len(SHARES), [label(r) for r in runs]
    options = [(k, None) for k in range(n)] + [(r[0], w) for r, w in zip(runs, weights)]
    if old:
        stored = np.load(old)
        options += [(k, None if p is None else stored[p]) for k, p in enumerate(OLD_PICKS)]
    grades = _measure(pool, options, split, worlds)
    acc = accuracy(grades)  # option x world
    simple = acc[:n]

    def gain(rows: list[int]) -> np.ndarray:  # limit x world
        return acc[rows] - simple

    def where(chosen: list[str]) -> list[int]:
        return [k if c == "simple" else n + names.index(c) for k, c in enumerate(chosen)]
    rows = where(picked["chosen"])
    lead = interval(gain(rows).mean(axis=0))

    def kinds(rows: list[int]) -> dict[str, float]:
        total = grades[rows].sum(axis=(0, 1))
        return {k: float(right / max(1, asked)) for k, (right, asked) in zip(KINDS, total)}
    return {
        "outcome": verdict(lead), "stopped_halfway": False, "chosen": picked["chosen"], "lead": lead,
        "lead_by_limit": gain(rows).mean(axis=1).tolist(), "accuracy": acc[rows].mean(axis=1).tolist(),
        "simple": simple.mean(axis=1).tolist(), "by_kind": {"chosen": kinds(rows), "simple": kinds(list(range(n)))},
        "each_run": {m: float(acc[n + j].mean() - simple[r[0]].mean()) for j, (m, r) in enumerate(zip(names, runs))},
        "by_seed": {s: {"chosen": c, "lead": interval(gain(where(c)).mean(axis=0))}
                    for s, c in picked["chosen_by_seed"].items()},
        "old_picks": interval(gain(list(range(n + len(runs), 2 * n + len(runs)))).mean(axis=0)) if old else None,
        "validation": picked,
    }


def show(r: dict) -> None:
    def pts(x):
        return f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    print(f"\n{r['rounds_done']} rounds, {r['histories_per_run']} histories per run, {r['minutes']:.0f} minutes of training")
    if r["stopped_halfway"]:
        print("stopped at the halfway check; the comparison worlds were not opened")
    else:
        print(f"{'accuracy %':<16}" + "".join(f"{s:>8.0%}" for s in SHARES) + f"{'mean':>8}")
        for name in ("simple", "accuracy"):
            print(f"{'chosen' if name == 'accuracy' else name:<16}" + "".join(f"{100 * x:>8.1f}" for x in r[name])
                  + f"{100 * np.mean(r[name]):>8.1f}")
        print("chosen: " + ", ".join(r["chosen"]))
        for name, kinds in r["by_kind"].items():
            print(f"{name:<8}" + ", ".join(f"{k} {100 * v:.1f}" for k, v in kinds.items()))
        print("each run against the simple rules: " + ", ".join(f"{k} {100 * v:+.1f}" for k, v in r["each_run"].items()))
        for s, x in r["by_seed"].items():
            print(f"with training seed {s} only: {pts(x['lead'])}  {x['chosen']}")
        if r["old_picks"]:
            print(f"weights picked in the diagnosis: {pts(r['old_picks'])}")
        print(f"lead over the best simple rules: {pts(r['lead'])}")
    print(f"OUTCOME: {r['outcome'].upper()}")
