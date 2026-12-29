"""Does training the five stages together beat training them separately or in sequence? (claim P1)

The pass rule and every setting were fixed in docs/superpowers/plans/2026-12-29-g2-joint-comparison.md.
"""
from __future__ import annotations

import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..policy.guided import guided_start
from ..policy.train import ARMS, Run
from .attempt import BEST, _grades
from .headroom import KINDS, SHARES, accuracy
from .pilot import LONGEST_ROUND, QUARTERS, spread

MARK, SHRINK = 0.03, 0.01
HOURS = 12  # of running, then it pauses without a verdict
SAVE_EVERY = 5  # rounds
POPULATION = 16
# The largest first step that costs a stage no more than 0.05 costs joint training. Measured in the plan.
STEPS = {"all": 0.05, "encode": 0.1, "update": 0.4, "consolidate": 0.4, "forget": 0.1, "retrieve": 0.1}
JOINT = dict(arms=ARMS, seeds=(0, 1, 2, 3, 4), rounds=300, worlds=7, train_pool=range(17_000, 20_000),
             comparison=range(700, 900))


def verdict(over_sequential, over_isolated, leads: list[float]) -> str:
    """Leads are (mean, low, high). `leads` holds the lead over sequential at each quarter of training."""
    both = (over_sequential, over_isolated)
    if all(x[0] >= MARK and x[1] > 0 for x in both) and leads[-2] - leads[-1] <= SHRINK:
        return "Holds"
    return "Ruled out" if any(x[2] < MARK for x in both) else "Not shown"


def training_order(seed: int, pool: range, rounds: int, worlds: int) -> np.ndarray:
    if len(pool) < rounds * worlds:
        raise ValueError("not enough training worlds to avoid repeats")
    return np.random.default_rng(300 + seed).permutation(pool)[:rounds * worlds]


def _replace(path: Path, content: bytes) -> None:
    part_done = path.with_suffix(".tmp")
    part_done.write_bytes(content)
    part_done.replace(path)


def run(out: Path, pool=None, workers: int = 8, hours: float = HOURS, split: str = "dev", **changes) -> dict:
    """Runs JOINT. `changes` and `split` are for tests and trials. Returns {} if it pauses at the time limit."""
    out.mkdir(parents=True, exist_ok=True)
    done = out / "joint.json"
    if done.exists():
        raise FileExistsError(f"{done} exists: there is only one comparison")
    if pool is None:
        with ProcessPoolExecutor(workers) as own:
            return run(out, own, workers, hours, split, **changes)
    s = {**JOINT, **changes}
    arms, seeds, rounds, worlds, train_pool, comparison = (s[k] for k in JOINT)
    settings, progress = (arms, seeds, rounds, worlds, train_pool, comparison, split, STEPS), out / "progress.pkl"
    keys = [(seed, k, arm) for seed in seeds for k in range(len(SHARES)) for arm in arms]
    searches = {(seed, k, arm): Run(arm, 200 + 10 * k + seed, rounds, POPULATION, guided_start("rule"), STEPS)
                for seed, k, arm in keys}
    saved, step, spent = {}, 0, 0.0
    if progress.exists():
        was, searches, saved, step, spent = pickle.loads(progress.read_bytes())
        if was != settings:
            raise ValueError(f"{progress} belongs to a run with other settings")
        print(f"carrying on after round {step}", flush=True)
    order = {seed: training_order(seed, train_pool, rounds, worlds) for seed in seeds}
    while step < rounds:
        if spent >= 3600 * hours:
            print(f"PAUSED after round {step}: {hours} hours used, no verdict", flush=True)
            return {}
        began = time.time()
        tasks = [("train", int(i), k, BEST[k], w) for seed, k, arm in keys for w in searches[seed, k, arm].propose()
                 for i in order[seed][step * worlds:(step + 1) * worlds]]
        scores = np.array([accuracy(g) for g in pool.map(_grades, tasks, chunksize=2 * worlds)])
        scores = scores.reshape(len(keys), POPULATION, worlds).mean(axis=2)
        for key, mine in zip(keys, scores):
            searches[key].tell(mine)
        step += 1
        spent += min(time.time() - began, LONGEST_ROUND)
        for q, part in enumerate(QUARTERS):
            if step == round(part * rounds):
                saved.update({(*key, q): searches[key].weights.copy() for key in keys})
        if step % SAVE_EVERY == 0 or step == rounds:
            _replace(progress, pickle.dumps((settings, searches, saved, step, spent)))
        if step == 1 or step % SAVE_EVERY == 0:
            means = {a: 100 * np.mean([x.mean() for key, x in zip(keys, scores) if key[2] == a]) for a in arms}
            speed = len(tasks) / max(time.time() - began, 1e-9)
            print(f"{time.strftime('%d %b %H:%M')} round {step}/{rounds}, {spent / 3600:.2f}h, {speed:.0f} histories/s, "
                  "mean candidate score " + ", ".join(f"{a} {m:.1f}" for a, m in means.items()), flush=True)
    names = [(seed, k, arm, q) for arm in arms for seed in seeds for k in range(len(SHARES)) for q in range(len(QUARTERS))]
    np.savez(out / "weights.npz", **{f"{arm}_{seed}_{SHARES[k]:.0%}_{QUARTERS[q]:.0%}": saved[seed, k, arm, q]
                                     for seed, k, arm, q in names})
    options = [(k, None) for k in range(len(SHARES))] + [(n[1], saved[n]) for n in names]
    tasks = [(split, i, k, BEST[k], w) for i in comparison for k, w in options]
    got = np.array(list(pool.map(_grades, tasks, chunksize=30)))
    got = got.reshape(len(comparison), len(options), *got.shape[1:]).swapaxes(0, 1)  # option x world x kind x 2
    # one fixed memory layout, so the report rebuilt from the saved scores is identical to the last digit
    simple, grades = np.ascontiguousarray(got[:len(SHARES)]), np.ascontiguousarray(got[len(SHARES):])
    grades = grades.reshape(len(arms), len(seeds), len(SHARES), len(QUARTERS), *grades.shape[1:])
    np.savez_compressed(out / "comparison.npz", grades=grades, simple=simple, worlds=np.array(comparison))
    report = {"rounds": rounds, "histories_per_run": rounds * POPULATION * worlds, "hours": spent / 3600,
              **summarise(grades, simple)}
    _replace(done, json.dumps(report, indent=2).encode())
    show(report)
    return report


def summarise(grades: np.ndarray, simple: np.ndarray) -> dict:
    """The whole report from raw scores.

    grades: arm x seed x limit x quarter x world x question kind x (right, asked). simple: the same without
    arm, seed and quarter.
    """
    acc = dict(zip(ARMS, accuracy(grades)))  # each seed x limit x quarter x world
    final, base = {a: x[:, :, -1] for a, x in acc.items()}, accuracy(simple)  # seed x limit x world, limit x world
    others = [a for a in ARMS if a != "joint"]

    def interval(x: np.ndarray) -> list[float]:  # seed x world
        return list(spread(x))
    lead = {a: interval((final["joint"] - final[a]).mean(axis=1)) for a in others}
    by_quarter = {a: (acc["joint"] - acc[a]).mean(axis=(0, 1, 3)).tolist() for a in others}

    def kinds(x: np.ndarray) -> dict[str, float]:  # ... x kind x 2
        right, asked = x.reshape(-1, *x.shape[-2:]).sum(axis=0).T
        return {k: float(r / max(1, n)) for k, r, n in zip(KINDS, right, asked)}
    return {
        "verdict": verdict(lead["sequential"], lead["isolated"], by_quarter["sequential"]),
        "lead": lead, "lead_by_quarter": by_quarter,
        "lead_by_seed": {a: (final["joint"] - final[a]).mean(axis=(1, 2)).tolist() for a in others},
        "lead_by_limit": {a: [interval((final["joint"] - final[a])[:, k]) for k in range(len(SHARES))] for a in others},
        "accuracy": {"simple": base.mean(axis=1).tolist(), **{a: x.mean(axis=(0, 2)).tolist() for a, x in final.items()}},
        "accuracy_by_quarter": {a: x.mean(axis=(0, 1, 3)).tolist() for a, x in acc.items()},
        "accuracy_by_seed": {a: x.mean(axis=2).tolist() for a, x in final.items()},  # seed x limit
        "over_simple": {a: interval((x - base).mean(axis=1)) for a, x in final.items()},
        "over_simple_by_limit": {a: [interval((x - base)[:, k]) for k in range(len(SHARES))] for a, x in final.items()},
        "by_kind": {"simple": kinds(simple), **{a: kinds(grades[i][:, :, -1]) for i, a in enumerate(ARMS)}},
    }


def show(r: dict) -> None:
    def pts(x):
        return f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"

    def row(x):
        return " ".join(f"{100 * v:+.1f}" for v in x)
    print(f"\n{r['rounds']} rounds, {r['histories_per_run']} histories per run, {r['hours']:.1f} hours of training")
    print(f"{'accuracy %':<12}" + "".join(f"{s:>8.0%}" for s in SHARES) + f"{'mean':>8}   over the simple rules")
    for a, v in r["accuracy"].items():
        print(f"{a:<12}" + "".join(f"{100 * x:>8.1f}" for x in (*v, np.mean(v)))
              + (f"   {pts(r['over_simple'][a])}" if a in r["over_simple"] else ""))
    print("by question kind")
    for a, v in r["by_kind"].items():
        print(f"  {a:<12}" + ", ".join(f"{k} {100 * x:.1f}" for k, x in v.items()))
    for a, x in r["lead"].items():
        print(f"joint over {a}: {pts(x)}\n  by quarter {row(r['lead_by_quarter'][a])}\n  by seed    "
              f"{row(r['lead_by_seed'][a])}\n  by limit   " + ", ".join(map(pts, r["lead_by_limit"][a])))
    print(f"VERDICT: {r['verdict'].upper()}")
