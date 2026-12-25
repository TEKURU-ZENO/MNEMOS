"""Gate G1: is there anything for a learned policy to win?"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from ..baselines.hindsight import HindsightForget, HindsightReader
from ..baselines.simple import CHOICES, DEFAULT, PLAINEST, STAGES, make_rules
from ..lifecycle.controller import MemorySystem, Rules, run_history
from ..lifecycle.retrieve import retrieve
from ..lifecycle.views import StoreView
from ..policy.features import NAMES, record_features
from ..world.generator import QUESTION_MIX, World
from ..world.reader import read
from ..world.splits import load_world

SHARES = (0.05, 0.15, 0.30)
READ_LIMIT = 256
KINDS = tuple(QUESTION_MIX)
Names = tuple[str, ...]

world = lru_cache(maxsize=256)(load_world)


def grade(w: World, rules: Rules, share: float, hindsight_reading: bool = False) -> np.ndarray:
    """Right answers and questions asked, per question kind."""
    limit = int(w.raw_tokens * share)
    args = (rules, limit, READ_LIMIT)
    system = (HindsightReader(w.questions, *args, keep_log=False) if hindsight_reading
              else MemorySystem(*args, keep_log=False))
    out = np.zeros((len(KINDS), 2))
    for qid, got in run_history(system, w.history).items():
        q = w.questions[qid]
        out[KINDS.index(q.kind)] += (read(q, got.records) == q.answer, 1)
    return out


def accuracy(grades: np.ndarray) -> np.ndarray:
    """Share right, from an array ending in (kind, right/asked)."""
    right, asked = grades.sum(axis=-2)[..., 0], grades.sum(axis=-2)[..., 1]
    return right / asked


def interval(differences: np.ndarray, seed: int = 0, draws: int = 10_000) -> tuple[float, float, float]:
    """Mean with a 95% bootstrap interval, resampling whole worlds."""
    picks = np.random.default_rng(seed).integers(len(differences), size=(draws, len(differences)))
    return (float(differences.mean()), *map(float, np.percentile(differences[picks].mean(axis=1), (2.5, 97.5))))


class _AskEvery(MemorySystem):
    """Answers with several retrieval rules at once. Asking changes nothing, so one pass serves them all."""

    def ask(self, query):
        view = StoreView(self.store, self.storage_limit, query.time)
        return [retrieve(query, view, rule, self.read_limit) for rule in CHOICES["retrieve"].values()]


def _table(task: tuple[str, int, list[Names]]) -> np.ndarray:
    split, index, names = task
    w, order, grades = world(split, index), list(CHOICES["retrieve"]), {}
    for memory in dict.fromkeys(n[:-1] for n in names):
        for s, share in enumerate(SHARES):
            system = _AskEvery(make_rules((*memory, order[0])), int(w.raw_tokens * share), READ_LIMIT, keep_log=False)
            out = np.zeros((len(order), len(KINDS), 2))
            for qid, answers in run_history(system, w.history).items():
                q = w.questions[qid]
                for i, got in enumerate(answers):
                    out[i, KINDS.index(q.kind)] += (read(q, got.records) == q.answer, 1)
            for i, name in enumerate(order):
                grades[(*memory, name), s] = out[i]
    return np.array([[grades[n, s] for s in range(len(SHARES))] for n in names])


def table(pool, split: str, worlds: range, names: list[Names]) -> np.ndarray:
    """Array of world x rules x storage x kind x (right, asked)."""
    return np.array(list(pool.map(_table, [(split, i, names) for i in worlds])))


def choose(scores: dict[Names, float]) -> dict[str, Names]:
    """Three ways to pick one rule per stage from the same results."""
    def best_for(stage: int, base: Names) -> Names:
        return max((base[:stage] + (o,) + base[stage + 1:] for o in CHOICES[STAGES[stage]]), key=scores.__getitem__)
    isolated = tuple(best_for(s, DEFAULT)[s] for s in range(len(STAGES)))
    sequential = DEFAULT
    for _ in range(2):
        for s in range(len(STAGES)):
            sequential = best_for(s, sequential)
    return {"isolated": isolated, "sequential": sequential, "joint": max(scores, key=scores.__getitem__)}


def interaction_share(scores: np.ndarray) -> dict[str, float]:
    """Share of the variation between rule sets due to each stage alone, and to stages depending on each other."""
    centred, axes = scores - scores.mean(), range(scores.ndim)
    total = float((centred ** 2).sum())
    alone = {stage: float((centred.mean(axis=tuple(i for i in axes if i != a)) ** 2).sum()
                          * scores.size / scores.shape[a] / total) for a, stage in enumerate(STAGES)}
    return {**alone, "stages depending on each other": 1 - sum(alone.values())}


def _samples(task: tuple[int, Names]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features of stored records, whether each could answer a future question, and whether hindsight keeps it."""
    index, names = task
    w = world("train", index)
    hindsight, x, useful, kept = HindsightForget(w), [], [], []
    system = MemorySystem(make_rules(names), int(w.raw_tokens * 0.30), READ_LIMIT, keep_log=False)
    items: dict[int, list] = {}
    for e in w.history.experiences:
        items.setdefault(e.session, []).append(e)
    for session in sorted(items):
        for e in items[session]:
            system.observe(e)
        view = system._view()
        if session % 6 == 5:
            could, keeps = hindsight.supports(view), hindsight.rank(view)
            for r in view.records():
                x.append(record_features(r, view))
                useful.append(r.id in could)
                kept.append(r.id in keeps)
        system.end_session(session, items[session][-1].time)
    return np.array(x), np.array(useful), np.array(kept)


class LinearForget:
    """Expected usefulness per token, from a logistic model over visible features."""

    def __init__(self, mean, scale, weights, bias):
        self.mean, self.scale, self.weights, self.bias = mean, scale, weights, bias

    def __call__(self, record, view) -> float:
        z = float(((np.array(record_features(record, view)) - self.mean) / self.scale) @ self.weights + self.bias)
        return -float(np.logaddexp(0, -z)) - float(np.log(record.cost))


def fit_probe(pool, names: Names, worlds: range) -> tuple[LinearForget, dict[str, float], float]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    parts = list(pool.map(_samples, [(i, names) for i in worlds]))
    x, useful, kept = (np.concatenate(p) for p in zip(*parts))
    single = {n: max(a, 1 - a) for n, a in ((n, roc_auc_score(useful, x[:, i])) for i, n in enumerate(NAMES))}
    mean, scale = x.mean(axis=0), np.where(x.std(axis=0) > 0, x.std(axis=0), 1)
    model = LogisticRegression(max_iter=1000).fit((x - mean) / scale, kept)
    combined = roc_auc_score(kept, model.decision_function((x - mean) / scale))
    return LinearForget(mean, scale, model.coef_[0], float(model.intercept_[0])), single, float(combined)


def _compare(task: tuple[str, int, dict[str, Names], list[Names], LinearForget]) -> dict[str, np.ndarray]:
    split, index, picks, tuned, probe = task
    w = world(split, index)
    best = [make_rules(n) for n in tuned]
    seen = replace(make_rules(("all", "append", "never", "recency", tuned[-1][4])), forget=HindsightForget(w))
    unlimited = replace(seen, encode=best[-1].encode, forget=best[-1].forget)
    runs = {name: [grade(w, make_rules(n), s) for s in SHARES] for name, n in picks.items()}
    runs["best simple"] = [grade(w, b, s) for b, s in zip(best, SHARES)]
    for i, stage in enumerate(STAGES):
        runs[f"plain {stage}"] = [grade(w, make_rules((*n[:i], PLAINEST[i], *n[i + 1:])), s)
                                  for n, s in zip(tuned, SHARES)]
    runs["probe"] = [grade(w, replace(b, forget=probe), s) for b, s in zip(best, SHARES)]
    runs["hindsight storage"] = [grade(w, seen, s) for s in SHARES]
    runs["hindsight reading"] = [grade(w, b, s, True) for b, s in zip(best, SHARES)]
    runs["hindsight both"] = [grade(w, seen, s, True) for s in SHARES]
    runs["unlimited storage"] = [grade(w, unlimited, 10.0)] * len(SHARES)
    return {k: np.array(v) for k, v in runs.items()}


def run(out: Path, split: str = "dev", first_world: int = 300, count: int = 100, screen: int = 6, confirm: int = 40,
        workers: int = 6) -> dict:
    start, names = time.time(), list(product(*(CHOICES[s] for s in STAGES)))
    with ProcessPoolExecutor(workers) as pool:
        first = accuracy(table(pool, "train", range(screen), names)).mean(axis=0)  # rule set x storage
        scores = dict(zip(names, map(float, first.mean(axis=1))))
        print(f"screened {len(names)} rule sets in {time.time() - start:.0f}s", flush=True)
        picks = {**choose(scores), "recency": DEFAULT}
        # A few worlds cannot pick a winner among hundreds, so the leaders are confirmed on fresh ones.
        leaders = sorted({int(i) for column in first.T for i in np.argsort(-column)[:20]})
        second = accuracy(table(pool, "train", range(screen, screen + confirm), [names[i] for i in leaders])).mean(axis=0)
        tuned = [names[leaders[int(i)]] for i in second.argmax(axis=0)]
        probe, single, combined = fit_probe(pool, tuned[-1], range(screen + confirm, screen + confirm + 24))
        results = list(pool.map(_compare, [(split, first_world + i, picks, tuned, probe) for i in range(count)]))
    grades = {k: np.array([r[k] for r in results]) for k in results[0]}  # world x storage x kind x 2
    acc = {k: accuracy(v) for k, v in grades.items()}
    diff = {k: interval((acc[k] - acc["best simple"]).mean(axis=1)) for k in acc if k != "best simple"}
    for other in ("isolated", "sequential"):
        diff[f"joint - {other}"] = interval((acc["joint"] - acc[other]).mean(axis=1))
    report = {
        "picks": picks, "best_simple": dict(zip(map(str, SHARES), tuned)), "worlds": {"screen": screen, "confirm": confirm, "split": split, "first": first_world, "count": count}, "read_limit": READ_LIMIT,
        "accuracy": {k: [*map(float, v.mean(axis=0)), float(v.mean())] for k, v in acc.items()},
        "by_kind": {k: {kind: float(v[:, :, i, 0].sum() / v[:, :, i, 1].sum()) for i, kind in enumerate(KINDS)}
                    for k, v in grades.items()},
        "difference_from_best": diff, "single_feature_auc": single, "combined_auc": combined,
        "probe_weights": dict(zip(NAMES, map(float, probe.weights))), "variation": interaction_share(first.mean(axis=1).reshape([len(CHOICES[s]) for s in STAGES])),
        "difference_by_storage": {k: [interval((acc[k] - acc["best simple"])[:, i]) for i in range(len(SHARES))]
                                  for k in ("probe", "hindsight both", "unlimited storage")},
        "seconds": time.time() - start,
    }
    report["marks"] = marks(report)
    out.mkdir(parents=True, exist_ok=True)
    (out / "headroom.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(out / "headroom_grades.npz", screen=first, **{k.replace(" ", "_"): v for k, v in grades.items()})
    show(report)
    return report


def marks(r: dict) -> dict[str, tuple[float, bool]]:
    """The three pass marks fixed in the G1b plan, in points and AUC."""
    room = 100 * r["difference_from_best"]["hindsight both"][0]
    worth = {f"{s} is worth 3 points": -100 * r["difference_from_best"][f"plain {s}"][0] for s in STAGES}
    leak = max(r["single_feature_auc"].values())
    return {"room of 10 points": (room, room >= 10), **{k: (v, v >= 3) for k, v in worth.items()},
            "largest AUC at most 0.75": (leak, leak <= 0.75)}


def show(r: dict) -> None:
    print("\nrule sets (encode, update, consolidate, forget, retrieve)")
    for k, v in r["picks"].items():
        print(f"  {k:<18} {', '.join(v)}")
    for k, v in r["best_simple"].items():
        print(f"  best simple @{float(k):<4.0%} {', '.join(v)}")
    print(f"\n{'accuracy %':<20}" + "".join(f"{s:>8.0%}" for s in SHARES) + f"{'mean':>8}   vs best simple [95%]")
    for k, v in sorted(r["accuracy"].items(), key=lambda x: x[1][-1]):
        d = r["difference_from_best"].get(k)
        print(f"{k:<20}" + "".join(f"{100 * a:>8.1f}" for a in v)
              + (f"   {100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]" if d else ""))
    for k in ("joint - isolated", "joint - sequential"):
        d = r["difference_from_best"][k]
        print(f"{k}: {100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]")
    print(f"\n{'by question %':<20}" + "".join(f"{k:>14}" for k in KINDS))
    for k, v in r["by_kind"].items():
        print(f"{k:<20}" + "".join(f"{100 * v[kind]:>14.1f}" for kind in KINDS))
    print("\ngap to best simple by storage limit:")
    for k, v in r["difference_by_storage"].items():
        print(f"  {k:<18}" + "".join(f"  {100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]" for d in v))
    print("why rule sets differ: " + ", ".join(f"{k} {v:.0%}" for k, v in r["variation"].items()))
    print("\nsingle-feature AUC for 'could answer a future question':")
    print("  " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(r["single_feature_auc"].items(), key=lambda x: -x[1])))
    print(f"all features together, for 'hindsight keeps it': {r['combined_auc']:.2f}")
    print("\npass marks:")
    for k, (value, passed) in r["marks"].items():
        print(f"  {'PASS' if passed else 'FAIL'}  {k:<30}{value:.2f}")
    print(f"finished in {r['seconds']:.0f}s")
