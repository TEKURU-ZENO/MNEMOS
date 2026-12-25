"""How fast is this machine? The answers set the world size and training budget."""
from __future__ import annotations

import json
import random
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

from ..lifecycle.consolidate import majority_writer, on_recurrence
from ..lifecycle.controller import MemorySystem, Rules, run_history
from ..lifecycle.encode import store_all
from ..lifecycle.forget import recency
from ..lifecycle.retrieve import keyword_entity
from ..lifecycle.update import reliable_latest
from ..memory.records import METADATA_COST
from ..memory.tokens import count_tokens
from .random_history import random_history

RULES = dict(encode=store_all, update=reliable_latest, consolidate=on_recurrence(3), forget=recency,
             retrieve=keyword_entity, writer=majority_writer)
OLLAMA = "http://localhost:11434/api/generate"
CLAIMS = {"type": "object", "required": ["claims"], "properties": {"claims": {"type": "array", "items": {
    "type": "object", "required": ["subject", "attribute", "value"],
    "properties": {k: {"type": "string"} for k in ("subject", "attribute", "value", "context")}}}}}


def raw_size(history) -> int:
    return sum(count_tokens(e.text) + METADATA_COST for e in history.experiences)


def _simulate(seed: int, sessions: int, share: float, repeats: int) -> float:
    """Seconds per run, once token counts are cached as they are during training."""
    history = random_history(seed, sessions=sessions, per_session=10)
    limit = int(raw_size(history) * share)
    run_history(MemorySystem(Rules(**RULES), limit, keep_log=False), history)
    start = time.perf_counter()
    for _ in range(repeats):
        run_history(MemorySystem(Rules(**RULES), limit, keep_log=False), history)
    return (time.perf_counter() - start) / repeats


def memory_speed(workers: int = 6) -> None:
    print("experiences  storage  ms per history")
    for sessions, repeats in ((25, 10), (50, 6), (100, 3)):
        for share in (0.05, 0.15, 0.30):
            print(f"{sessions * 10:>11}  {share:>6.0%}  {_simulate(0, sessions, share, repeats) * 1000:>14.1f}")
    count, repeats = workers * 2, 10
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_simulate, range(workers), [5] * workers, [0.15] * workers, [1] * workers))  # start-up
        start = time.perf_counter()
        list(pool.map(_simulate, range(count), [50] * count, [0.15] * count, [repeats] * count))
        rate = count * (repeats + 1) / (time.perf_counter() - start)
    print(f"{workers} processes, 500 experiences, 15% storage: {rate:.0f} histories per second")


def _session_text(seed: int, tokens: int = 2300) -> str:
    rng, lines = random.Random(seed), []
    while sum(count_tokens(x) for x in lines) < tokens:
        history = random_history(rng.randrange(10**9), sessions=1)
        lines += [f"{e.source}: {e.text}" for e in history.experiences]
    return "\n".join(lines)


def extraction_speed(model: str = "gemma4:e4b", sessions: int = 4) -> None:
    prompt = ("List the lasting facts stated in this chat as claims (subject, attribute, value, optional context). "
              "Ignore small talk. Do not repeat a fact.\n\n")
    for i in range(sessions):
        body = {"model": model, "prompt": f"Chat {i}\n{prompt}{_session_text(i)}", "stream": False, "think": False,
                "format": CLAIMS, "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1200}}
        request = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=90) as reply:
            d = json.load(reply)
        try:
            found = f"{len(json.loads(d['response'])['claims'])} claims"
        except (json.JSONDecodeError, KeyError):
            found = "INVALID OUTPUT"
        read, write = d.get("prompt_eval_duration", 0) / 1e9, d["eval_duration"] / 1e9
        print(f"session {i}: read {d.get('prompt_eval_count', 0)} tokens in {read:.1f}s, wrote {d['eval_count']} in "
              f"{write:.1f}s, load {d['load_duration'] / 1e9:.1f}s, {found}, finished: {d.get('done_reason')}", flush=True)
