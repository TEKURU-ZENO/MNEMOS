from mnemos.memory.records import Claim, Experience, Record
from mnemos.memory.tokens import count_tokens


def test_cost_is_text_plus_metadata_plus_links():
    exp = Experience("e1", 0, 10, "user", "Asha prefers Python for data science")
    rec = Record.from_experience(exp)
    assert rec.cost == count_tokens(exp.text) + 8
    linked = Record("a1", "abstract", "Asha prefers Python", (), (), 10, 0, "mnemos", False, 0.9,
                    evidence_ids=("e1", "e2"))
    assert linked.cost == count_tokens("Asha prefers Python") + 8 + 2


def test_control_strings_are_counted_not_rejected():
    assert count_tokens("before <|endoftext|> after") > 0
    assert count_tokens("") == 0


def test_holds_from_start_inclusive_to_end_exclusive():
    claim = Claim("asha", "language", "python", valid_from=10, valid_until=20)
    assert [claim.holds_at(t) for t in (9, 10, 19, 20)] == [False, True, True, False]
    assert not Claim("asha", "language", "python", believed=False).holds_at(5)


def test_dict_round_trip_keeps_everything():
    exp = Experience("e1", 2, 10, "user", "આશા को Python पसंद है 🐍",
                     (Claim("asha", "language", "python", "data science", 10, 20, 21, True, False, ("x",)),),
                     ("asha",), stated=False, confidence=0.4)
    rec = Record.from_experience(exp)
    assert Record.from_dict(rec.to_dict()) == rec
    assert rec.stated is False
