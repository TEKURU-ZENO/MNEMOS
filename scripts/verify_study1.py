"""Recheck the frozen Study 1 results: python scripts/verify_study1.py (one to two minutes, needs results/).

Never opens development worlds 600 to 699 or the sealed test worlds.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mnemos.evaluation import attempt as A  # noqa: E402
from mnemos.evaluation.headroom import accuracy, interval  # noqa: E402
from mnemos.evaluation.joint import summarise  # noqa: E402
from mnemos.evaluation.pilot import spread  # noqa: E402
from mnemos.policy.guided import guided_start  # noqa: E402
from mnemos.policy.train import Run  # noqa: E402

RESULTS = ROOT / "results"


def load(path: str) -> dict:
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def same(a, b) -> bool:
    return bool(np.allclose(a, b, atol=1e-9))


def fingerprints() -> bool:
    files = json.loads((ROOT / "docs/study1/manifest.json").read_text(encoding="utf-8"))["files"]
    return all(hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h for f, h in files.items())


def headroom(name: str) -> bool:
    r, g = load(f"{name}/headroom.json"), np.load(RESULTS / name / "headroom_grades.npz")
    acc = {k.replace("_", " "): accuracy(g[k]) for k in g.files if g[k].ndim == 4}
    best = acc["best simple"]
    return (all(same([*v.mean(axis=0), v.mean()], r["accuracy"][k]) for k, v in acc.items())
            and all(same(interval((v - best).mean(axis=1)), r["difference_from_best"][k])
                    for k, v in acc.items() if k != "best simple"))


def pilot(name: str) -> bool:
    r, z = load(f"{name}/pilot.json"), np.load(RESULTS / name / "pilot_accuracy.npz")
    names, seeds = list(z["names"]), range(r["seeds"]) if isinstance(r["seeds"], int) else r["seeds"]
    final = {a: np.stack([z["accuracy"][:, names.index(f"{a}_{s}_1.0")] for s in seeds]) for a in r["per_seed"]}
    return (all(same([*v.mean(axis=(0, 1)), v.mean()], r["accuracy"][a]) for a, v in final.items())
            and all(same(spread((v - z["best_simple"]).mean(axis=2)), r["minus_best_simple"][a]) for a, v in final.items())
            and same(spread((final["joint"] - final[r["rival"]]).mean(axis=2)), r["lead"]))


def joint_comparison() -> bool:
    r, z = load("g2-joint/joint.json"), np.load(RESULTS / "g2-joint/comparison.npz")
    return all(r[k] == v for k, v in summarise(z["grades"], z["simple"]).items())


def attempt_arithmetic() -> bool:
    r = load("g2-attempt/attempt.json")
    return (same(np.mean(r["lead_by_limit"]), r["lead"][0]) and A.verdict(r["lead"]) == r["outcome"]
            and same(np.subtract(r["accuracy"], r["simple"]), r["lead_by_limit"]))


def attempt_validation(pool) -> bool:
    w = np.load(RESULTS / "g2-attempt/weights.npz")
    return A._select(pool, A.RUNS, [w[A.label(x)] for x in A.RUNS], "dev", A.ATTEMPT["validation"]) == \
        load("g2-attempt/attempt.json")["validation"]


def attempt_first_round(pool) -> bool:
    """Replay the first training round from the seeds alone and compare it with the log."""
    n, rounds = load("g2-attempt/attempt.json")["worlds_per_round"][0], A.ATTEMPT["rounds"]
    order = [np.random.default_rng(200 + c).permutation(np.resize(A.ATTEMPT["train_pool"], rounds * A.MOST)) for c in (0, 1)]
    searches = [Run("joint", 100 + i, rounds, start=guided_start(kind), step=A.STEPS[kind])
                for i, (_, kind, _) in enumerate(A.RUNS)]
    tasks = [("train", int(i), k, A.BEST[k], w) for (k, _, c), s in zip(A.RUNS, searches) for w in s.propose()
             for i in order[c][:n]]
    got = np.array([accuracy(g) for g in pool.map(A._grades, tasks, chunksize=n)]).reshape(len(A.RUNS), -1).mean(axis=1)
    line = next(x for x in (RESULTS / "g2-attempt/output.txt").read_text(encoding="utf-8").splitlines()
                if x.startswith("round 1/"))
    return [f"{100 * x:.1f}" for x in got] == re.findall(r"[AB] (\d+\.\d)", line)


def main() -> int:
    with ProcessPoolExecutor(8) as pool:
        saved = {
            "saved files are the frozen ones": pool.submit(fingerprints),
            "G1 results from raw grades": pool.submit(headroom, "g1"),
            "G1b results from raw grades": pool.submit(headroom, "g1b"),
            "pilot results from raw accuracies": pool.submit(pilot, "g2-pilot"),
            "longer run results from raw accuracies": pool.submit(pilot, "g2-longer"),
            "joint comparison from raw grades": pool.submit(joint_comparison),
            "attempt arithmetic and verdict": pool.submit(attempt_arithmetic),
        }
        simulated = {
            "attempt validation scores, simulated again": attempt_validation(pool),
            "attempt first training round, replayed": attempt_first_round(pool),
        }
        checks = {k: f.result() for k, f in saved.items()} | simulated
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'}  {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
