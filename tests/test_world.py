import re
from collections import Counter
from dataclasses import replace

import pytest

from mnemos.memory.records import Claim, Record
from mnemos.world.generator import WRONG, WorldConfig, make_world
from mnemos.world.reader import Question, read
from mnemos.world.splits import load_world, seed_for

WORLDS = [load_world("train", i) for i in range(12)]


def rec(value, time, confidence=0.9, kind="raw", **kw):
    claim = {k: kw.pop(k) for k in ("context", "valid_from", "valid_until", "except_contexts", "believed") if k in kw}
    claim.setdefault("valid_from", time)
    return Record(f"{kind}-{value}-{time}", kind, "text", (Claim("asha", "language", value, **claim),), ("asha",),
                  time, time // 100, "user", True, confidence, **kw)


def q(kind="current", at=5000, **kw):
    return Question("q", kind, "asha", "language", kw.pop("context", None), at, 50, kw.pop("answer", None), **kw)


def test_reader_uses_dates_and_support():
    records = [rec("python", 100), rec("rust", 900)]
    assert read(q(), records) == "rust"
    assert read(q("past", at=500), records) == "python"
    assert read(q("past", at=50), records) is None
    assert read(q(), records + [rec("cobol", 1000, 0.6)]) == "rust"
    assert read(q(), [rec("cobol", 1000, 0.6)]) == "cobol"
    assert read(q(), [rec("cobol", 1000, 0.4)]) is None
    assert read(q(), [rec("python", 100, valid_until=800)]) is None
    assert read(q(), [rec("python", 100, believed=False)]) is None


def test_reader_needs_independent_support_not_repetition():
    old, unsure = rec("python", 100), [rec("cobol", 900, 0.6), rec("cobol", 950, 0.6)]
    assert read(q(), [old, *unsure]) == "python"
    assert read(q(), [old, unsure[0], replace(unsure[1], source="tom")]) == "cobol"


def test_reader_respects_context():
    records = [rec("python", 100, except_contexts=("systems",)), rec("rust", 90, context="systems")]
    assert read(q(context="systems"), records) == "rust"
    assert read(q(context="web"), records) == "python"
    assert read(q(context="systems"), records[:1]) is None
    assert read(q(), records[1:]) is None


def test_reader_votes_on_recent_evidence_and_counts_what_an_abstraction_stands_for():
    old = [rec("flyway", t) for t in range(100, 110)]
    new = [rec("restic", t) for t in range(900, 903)]
    assert read(q("transfer"), old[:3] + new[:1]) == "flyway"
    assert read(q("transfer"), old + new) == "restic"
    summary = rec("flyway", 500, kind="abstract", released_count=6, released_from=100, released_to=400)
    assert read(q("transfer"), [summary, new[0]]) == "flyway"


def test_reader_finds_when_it_learned_something():
    assert read(q("learned", value="rust"), [rec("rust", 900), rec("rust", 400), rec("rust", 200, 0.3, believed=False)]) == 2
    summary = rec("rust", 900, kind="abstract", released_count=2, released_from=300, released_to=800)
    assert read(q("learned", value="rust"), [summary]) == 3


def test_same_seed_same_world_and_different_seeds_differ():
    assert load_world("train", 3) == load_world("train", 3)
    assert load_world("train", 3).history != load_world("train", 4).history


def test_every_answer_was_stated_before_it_is_asked():
    for w in WORLDS:
        for question in w.questions.values():
            told = [Record.from_experience(e) for e in w.history.experiences if e.session <= question.after_session]
            if question.kind == "unanswerable":
                true = [r for r in told if w.labels[r.id] not in WRONG]
                assert question.answer is None and read(question, true) is None
            else:
                assert question.answer is not None
                assert any(read(question, [r]) == question.answer for r in told), question


def test_unlimited_competent_reading_is_nearly_right():
    """If a reader given every true statement fails, the question itself is unfair."""
    right = Counter()
    for w in WORLDS:
        for question in w.questions.values():
            told = [Record.from_experience(e) for e in w.history.experiences
                    if e.session <= question.after_session
                    and (question.kind == "learned" or w.labels[e.id] not in WRONG)]
            right[question.kind, read(question, told) == question.answer] += 1
    for kind in {k for k, _ in right}:
        assert right[kind, True] / (right[kind, True] + right[kind, False]) > 0.8, (kind, right)


def test_query_shown_to_memory_hides_type_and_answer():
    for w in WORLDS:
        for query in w.history.queries:
            question = w.questions[query.id]
            assert not hasattr(query, "kind") and question.kind not in query.id
            if isinstance(question.answer, str):
                assert question.answer not in re.findall(r"[\w-]+", query.text)


def test_worlds_contain_every_ingredient():
    kinds = Counter(x.kind for w in WORLDS for x in w.questions.values())
    assert set(kinds) == {"current", "past", "learned", "rare", "transfer", "unanswerable"}
    assert min(kinds.values()) >= 20
    labels = Counter(v for w in WORLDS for v in w.labels.values())
    assert set(labels) >= {"fact", "late", "pattern", "rare", "trivia", "chatter", "rumour", "mistake"}
    assert all(len(w.questions) == 40 for w in WORLDS)


def test_splits_share_no_names():
    def names(split):
        return {x for i in range(15) for e in load_world(split, i).history.experiences for x in e.entities}
    dev, train = names("dev"), names("train")
    assert dev and train and not dev & train


def test_shift_raises_junk():
    def junk(w):
        return sum(v in ("trivia", "chatter") for v in w.labels.values()) / len(w.labels)
    assert junk(make_world(1, "train", replace(WorldConfig(), junk=0.65))) > junk(make_world(1, "train")) + 0.15


def test_test_worlds_are_sealed(tmp_path):
    with pytest.raises(PermissionError):
        seed_for("test", 0)
    log = tmp_path / "openings.log"
    seed_for("test", 0, reason="final run", log=log)
    assert "final run" in log.read_text(encoding="utf-8")


def test_bad_sources_sound_alike_but_have_a_worse_record():
    from sklearn.metrics import roc_auc_score
    from mnemos.baselines.simple import make_rules
    from mnemos.lifecycle.controller import MemorySystem, run_history
    wrong, sure, trust = [], [], []
    for w in WORLDS:
        system = MemorySystem(make_rules(("all", "append", "never", "recency", "keyword")), 10**9, keep_log=False)
        run_history(system, w.history)
        bad = {e.source for e in w.history.experiences if w.labels[e.id] == "rumour"}
        assert len(bad) == 2
        for e in w.history.experiences:
            if e.claims and e.claims[0].exclusive and w.labels[e.id] != "rare":
                wrong.append(e.source in bad)
                sure.append(-e.confidence)
                trust.append(-system.store.trust(e.source))
    assert 0.6 < roc_auc_score(wrong, sure) < 0.9 < roc_auc_score(wrong, trust)


def test_the_same_fact_is_said_in_words_that_do_not_overlap():
    from mnemos.world.generator import FACTS
    from mnemos.world.meaning import PHRASES, similarity, topics
    assert {a for split in FACTS.values() for a in split} == set(PHRASES)
    for attribute, ((one, two), related) in PHRASES.items():
        assert not set(one.split()) & set(two.split())
        assert topics(one) == topics(two) == {attribute}
        assert similarity(f"What is asha {one}?", f"asha {two} is x") == 1.0
        assert similarity(one, PHRASES[related][0][0]) == 0.5
        assert similarity(f"What is asha {two}?", f"asha {attribute} x") == 1.0  # how abstractions are written
    assert similarity("coding language", "asha lunch was soup") == 0
