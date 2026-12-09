"""Tests for scoring/: compare, judge (prompt + parsing + mock), loader, score."""

import asyncio
import json
from dataclasses import replace

import pytest

from core.types import ALL_SLOTS, CATEGORICAL_SLOTS, FREE_TEXT_SLOTS, LIST_SLOTS
from scoring import judge as jg
from scoring.compare import exact_match, normalise, set_f1
from scoring.judge import MockJudge, Verdict, build_messages, check_guidance, parse_score
from scoring.loader import KeyLoadError, load_key
from scoring.score import judge_sha256, score_prediction, validate_score
from tests.mocks import mock_key, mock_key_record, mock_predictions


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def keys_dir(tmp_path):
    d = tmp_path / "keys"
    d.mkdir()
    (d / "PMC1.json").write_text(json.dumps(mock_key_record("PMC1")), encoding="utf-8")
    return d


# ------------------------------------------------------------------ compare

def test_normalise():
    assert normalise("  No  effect on Body weight.  ") == "no effect on body weight"


def test_exact_match():
    assert exact_match("increase", "increase") == 1.0
    assert exact_match("increase", "decrease") == 0.0


@pytest.mark.parametrize("pred,ref,f1", [
    ([], [], 1.0),                                   # correctly predicted none
    (["a"], [], 0.0),
    ([], ["a"], 0.0),
    (["a", "b"], ["a", "b"], 1.0),
    (["a"], ["a", "b"], pytest.approx(2 / 3)),       # P=1, R=.5
    (["a", "c"], ["a", "b"], 0.5),                   # P=.5, R=.5
    (["x"], ["a"], 0.0),
    (["A.", " a ", "a"], ["a"], 1.0),                # normalised and de-duplicated
])
def test_set_f1(pred, ref, f1):
    assert set_f1(pred, ref)["f1"] == f1


# -------------------------------------------------------------------- judge

def test_every_free_text_slot_has_guidance():
    # If this fails after a schema change, write the new slot's line in
    # scoring/judge.py SLOT_GUIDANCE -- do not delete this test.
    assert check_guidance() == []


@pytest.mark.parametrize("text,score", [
    ("Matches the reference.\nSCORE: 2", 2),
    ("partly\nscore: 1", 1),
    ("**SCORE:** 0", 0),
    ("SCORE: 1 at first... on reflection\nSCORE: 2", 2),   # the last one wins
    ("SCORE: 7", None),                                     # off the scale
    ("I think it is right", None),
    ("", None),
])
def test_parse_score(text, score):
    assert parse_score(text) == score


def test_prompt_contains_what_the_judge_needs():
    msgs = build_messages(FREE_TEXT_SLOTS[0], "pred text", "ref text", "evidence text")
    user = msgs[-1]["content"]
    assert msgs[0]["role"] == "system"
    assert "pred text" in user and "ref text" in user and "evidence text" in user
    assert jg.SLOT_GUIDANCE[FREE_TEXT_SLOTS[0]] in user
    assert user.rstrip().endswith("SCORE: <0, 1 or 2>")


def test_prompt_clips_long_evidence_keeping_both_ends():
    text = "START" + "x" * 50_000 + "END"
    user = build_messages(FREE_TEXT_SLOTS[0], "p", "r", text)[-1]["content"]
    assert len(user) < jg.MAX_EVIDENCE_CHARS + 2000
    assert "START" in user and "END" in user          # a conclusion sits at the end
    assert "[...middle omitted...]" in user


def test_evidence_cap_fits_the_measured_dataset():
    # discussion + conclusions: longest seen 20,437 chars. Must fit unclipped.
    assert jg.MAX_EVIDENCE_CHARS >= 21_000
    assert jg.clip("y" * 20_437) == "y" * 20_437


def test_prompt_refuses_unknown_slot():
    with pytest.raises(KeyError, match="SLOT_GUIDANCE"):
        build_messages("not_a_slot", "p", "r", "e")


def test_mock_judge():
    j = MockJudge()
    s = FREE_TEXT_SLOTS[0]
    assert run(j.grade(s, "Same Thing.", "same thing", "", 0)).score == 1.0
    assert run(j.grade(s, "other", "same thing", "", 0)).score == 0.0
    assert run(j.grade(s, "", "", "", 0)).score == 0.0


# ------------------------------------------------------------------- loader

def test_load_key(keys_dir):
    k = load_key("PMC1", keys_dir)
    assert k.slots == mock_key()
    assert k.evidence_for(ALL_SLOTS[0])
    assert len(k.sha256) == 64


@pytest.mark.parametrize("bad", ["../context/PMC1", "..\\PMC1", "PMC1/../../x", "", "a b"])
def test_loader_refuses_traversal_and_junk(keys_dir, bad):
    with pytest.raises(KeyLoadError):
        load_key(bad, keys_dir)


def test_loader_refuses_missing_key(keys_dir):
    with pytest.raises(KeyLoadError, match="no key"):
        load_key("PMC404", keys_dir)


def test_loader_refuses_mismatched_id(keys_dir):
    (keys_dir / "PMC2.json").write_text(json.dumps(mock_key_record("PMC1")), encoding="utf-8")
    with pytest.raises(KeyLoadError, match="says paper_id"):
        load_key("PMC2", keys_dir)


def test_loader_refuses_missing_slot(keys_dir):
    rec = mock_key_record("PMC3")
    del rec["slots"][ALL_SLOTS[-1]]
    (keys_dir / "PMC3.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(KeyLoadError, match="slots missing"):
        load_key("PMC3", keys_dir)


def test_loader_broadcasts_string_evidence(keys_dir):
    (keys_dir / "PMC4.json").write_text(
        json.dumps(mock_key_record("PMC4", evidence="all results text")), encoding="utf-8")
    k = load_key("PMC4", keys_dir)
    assert all(k.evidence_for(s) == "all results text" for s in ALL_SLOTS)


# -------------------------------------------------------------------- score

@pytest.fixture
def key(keys_dir):
    return load_key("PMC1", keys_dir)


def test_perfect_prediction_scores_one(key):
    pred = mock_predictions(1, 1.0)[0]
    r = run(score_prediction(pred, key, MockJudge(), repeats=3))
    assert r["overall"] == 1.0
    assert all(r["slots"][s]["score"] == 1.0 for s in ALL_SLOTS)
    assert r["judge"]["calls"] == 3 * len(FREE_TEXT_SLOTS)
    assert all(len(r["slots"][s]["scores"]) == 3 for s in FREE_TEXT_SLOTS)


def test_wrong_prediction_scores_zero(key):
    pred = mock_predictions(1, 0.0)[0]
    r = run(score_prediction(pred, key, MockJudge()))
    assert r["overall"] == 0.0
    for s in CATEGORICAL_SLOTS:
        assert r["slots"][s]["method"] == "exact"
    for s in LIST_SLOTS:  # nothing equal, so the leftovers go to the judge
        assert r["slots"][s]["method"] == "semantic_items"


def test_every_slot_is_scored_by_its_group(key):
    r = run(score_prediction(mock_predictions(1)[0], key, MockJudge()))
    assert set(r["slots"]) == set(ALL_SLOTS)
    assert {r["slots"][s]["method"] for s in FREE_TEXT_SLOTS} == {"llm_judge"}


def test_absent_free_text_never_reaches_the_judge(key):
    class Exploding:
        name = "boom"

        async def grade(self, *a):
            raise AssertionError("judge called")

    s = FREE_TEXT_SLOTS[-1]
    both = replace(key, slots=replace(key.slots, **{s: None}))
    pred = replace(mock_key(), **{s: None})
    others = {x: None for x in FREE_TEXT_SLOTS}  # make every free-text slot absent
    r = run(score_prediction(replace(pred, **others),
                             replace(both, slots=replace(both.slots, **others)), Exploding()))
    assert all(r["slots"][x]["method"] == "both_absent" for x in FREE_TEXT_SLOTS)

    r = run(score_prediction(replace(mock_key(), **others), key, Exploding()))
    assert all(r["slots"][x] == {"method": "one_absent", "scores": [0.0], "score": 0.0}
               for x in FREE_TEXT_SLOTS)


def test_judge_failure_is_recorded_not_zeroed(key):
    class Flaky:
        name = "flaky"

        async def grade(self, slot, p, r, e, seed):
            return Verdict(score=None, error="unparseable") if seed % 2 else Verdict(score=1.0)

    r = run(score_prediction(mock_predictions(1)[0], key, Flaky(), repeats=3, seed=0))
    s = r["slots"][FREE_TEXT_SLOTS[0]]
    assert s["scores"] == [1.0, None, 1.0]
    assert s["score"] == 1.0                     # failures excluded from the mean
    assert r["judge"]["failures"] == len(FREE_TEXT_SLOTS)


def test_repeats_use_successive_seeds(key):
    seen = []

    class Recorder:
        name = "rec"

        async def grade(self, slot, p, r, e, seed):
            seen.append(seed)
            return Verdict(score=1.0)

    run(score_prediction(mock_predictions(1)[0], key, Recorder(), repeats=3, seed=100))
    assert sorted(set(seen)) == [100, 101, 102]


def test_judge_hash_changes_with_config():
    assert judge_sha256({"judge": {"model": "a"}}) != judge_sha256({"judge": {"model": "b"}})
    assert judge_sha256({"a": 1, "b": 2}) == judge_sha256({"b": 2, "a": 1})


def test_validate_score_rejects_extra_keys():
    with pytest.raises(ValueError, match="unexpected"):
        validate_score({"bonus": 1})


# ======================================================= semantic list matching

from scoring.compare import dedupe, exact_pairs, f1_from_matches, one_to_one  # noqa: E402
from scoring.judge import build_match_messages, parse_matches  # noqa: E402
from scoring.loader import evidence_from_sections  # noqa: E402

LIST = LIST_SLOTS[0]


@pytest.mark.parametrize("text,pairs", [
    ("P1 and R2 say the same.\nMATCHES: P1=R2", [(0, 1)]),
    ("MATCHES: P1=R2, P2=R1", [(0, 1), (1, 0)]),
    ("MATCHES: P1 - R1; P2=R2", [(0, 0), (1, 1)]),
    ("**MATCHES:** P2=R1", [(1, 0)]),
    ("MATCHES: none", []),
    ("matches: None of them", []),
    ("first try MATCHES: P1=R1\nrevised\nMATCHES: P2=R2", [(1, 1)]),   # last wins
    ("MATCHES: P1=R1, P1=R2, P2=R1", [(0, 0)]),                       # one-to-one
    ("MATCHES: P3=R1", None),        # P3 does not exist: judge misread the lists
    ("MATCHES: P1=R9", None),
    ("MATCHES: P0=R1", None),
    ("MATCHES: the first one", None),
    ("I think P1 is R1", None),       # no MATCHES line
])
def test_parse_matches(text, pairs):
    assert parse_matches(text, n_pred=2, n_ref=2) == pairs


def test_match_prompt_numbers_both_lists():
    user = build_match_messages(LIST, ["pa", "pb"], ["ra"], "ev")[-1]["content"]
    assert "P1. pa" in user and "P2. pb" in user and "R1. ra" in user
    assert jg.SLOT_GUIDANCE[LIST] in user
    assert user.rstrip().endswith("MATCHES: none")


def test_compare_helpers():
    assert dedupe(["A.", " a ", "", "b"]) == ["A.", "b"]
    assert exact_pairs(["x", "Y"], ["y", "x"]) == [(0, 1), (1, 0)]
    assert one_to_one([(0, 0), (0, 1), (1, 0), (1, 1)]) == [(0, 0), (1, 1)]
    assert f1_from_matches(0, 0, 0)["f1"] == 1.0
    assert f1_from_matches(1, 2, 2)["f1"] == 0.5


class PairJudge:
    """Returns fixed pairs for match(); records what it was asked."""
    name = "pairs"

    def __init__(self, pairs):
        self.pairs, self.asked = pairs, []

    async def grade(self, slot, p, r, e, seed):
        return Verdict(score=1.0)

    async def match(self, slot, p, r, e, seed):
        self.asked.append((list(p), list(r)))
        return Verdict(pairs=self.pairs)


def keyed(key, items):
    return replace(key, slots=replace(key.slots, **{LIST: tuple(items)}))


def pred_with(items):
    return replace(mock_key(), **{LIST: tuple(items)})


def test_paraphrased_items_score_through_the_judge(key):
    k = keyed(key, ["no change in body weight", "no effect on HbA1c"])
    p = pred_with(["HbA1c was unaffected", "body weight did not change"])
    judge = PairJudge([(0, 1), (1, 0)])
    r = run(score_prediction(p, k, judge, repeats=2))
    s = r["slots"][LIST]
    assert s["method"] == "semantic_items"
    assert s["scores"] == [1.0, 1.0] and s["score"] == 1.0
    assert s["judged_pairs"][0] == [(0, 1), (1, 0)]
    assert len(judge.asked) == 2


def test_exact_items_skip_the_judge(key):
    k = keyed(key, ["No change in weight.", "no effect on HbA1c"])
    p = pred_with(["no change in weight", "No effect on HbA1c"])
    judge = PairJudge([])
    r = run(score_prediction(p, k, judge))
    assert r["slots"][LIST]["method"] == "exact_items"
    assert r["slots"][LIST]["score"] == 1.0
    assert judge.asked == []


def test_only_leftovers_go_to_the_judge_and_indices_map_back(key):
    k = keyed(key, ["exact one", "ref two", "ref three"])
    p = pred_with(["pred two", "exact one", "pred unmatched"])
    judge = PairJudge([(0, 0)])        # leftover P1 ("pred two") = leftover R1 ("ref two")
    r = run(score_prediction(p, k, judge))
    s = r["slots"][LIST]
    assert judge.asked == [(["pred two", "pred unmatched"], ["ref two", "ref three"])]
    assert s["exact_pairs"] == [(1, 0)]
    assert s["judged_pairs"] == [[(0, 1)]]          # in full-list indices
    assert s["detail"][0]["tp"] == 2
    assert s["score"] == pytest.approx(2 / 3)       # P = 2/3, R = 2/3


def test_duplicate_predictions_cannot_inflate(key):
    k = keyed(key, ["a finding"])
    p = pred_with(["a finding", "A finding.", "a finding "])
    r = run(score_prediction(p, k, PairJudge([])))
    assert r["slots"][LIST]["score"] == 1.0         # de-duplicated to one item


@pytest.mark.parametrize("pred,ref,method,score", [
    ([], [], "both_absent", 1.0),
    (["x"], [], "one_absent", 0.0),
    ([], ["x"], "one_absent", 0.0),
])
def test_empty_lists_skip_the_judge(key, pred, ref, method, score):
    judge = PairJudge([])
    r = run(score_prediction(pred_with(pred), keyed(key, ref), judge))
    assert (r["slots"][LIST]["method"], r["slots"][LIST]["score"]) == (method, score)
    assert judge.asked == []


def test_failed_match_is_recorded_not_zeroed(key):
    class Failing(PairJudge):
        async def match(self, slot, p, r, e, seed):
            return Verdict(pairs=None, error="unparseable judge reply") if seed % 2 \
                else Verdict(pairs=[(0, 0)])

    k = keyed(key, ["ref"])
    r = run(score_prediction(pred_with(["pred"]), k, Failing([]), repeats=3, seed=0))
    s = r["slots"][LIST]
    assert s["scores"] == [1.0, None, 1.0] and s["score"] == 1.0
    assert r["judge"]["failures"] >= 1


def test_mock_judge_match_is_exact():
    v = run(MockJudge().match(LIST, ["A.", "b"], ["c", "a"], "", 0))
    assert v.pairs == [(0, 1)] and "MATCHES: P1=R2" in v.raw


# ============================================================ evidence and status

def test_evidence_is_discussion_and_conclusions():
    ev = evidence_from_sections({"results": "R", "discussion": "D", "conclusions": "C",
                                 "unclassified": "U"})
    assert ev == "## Discussion\n\nD\n\n## Conclusions\n\nC"


def test_evidence_falls_back_to_results_when_no_discussion():
    ev = evidence_from_sections({"results": "R", "discussion": "", "conclusions": " ",
                                 "unclassified": "U"})
    assert ev == "## Results\n\nR\n\n## Unclassified\n\nU"


def test_loader_reads_source_sections(keys_dir):
    rec = mock_key_record("PMC5")
    del rec["evidence"]
    rec["source_sections"] = {"results": "R", "discussion": "D", "conclusions": "", "unclassified": ""}
    (keys_dir / "PMC5.json").write_text(json.dumps(rec), encoding="utf-8")
    k = load_key("PMC5", keys_dir)
    assert all(k.evidence_for(s) == "## Discussion\n\nD" for s in ALL_SLOTS)


def test_key_status(keys_dir):
    assert load_key("PMC1", keys_dir).human_verified is False      # draft by default
    rec = mock_key_record("PMC6", annotator="two humans", agreement_checked=True)
    (keys_dir / "PMC6.json").write_text(json.dumps(rec), encoding="utf-8")
    k = load_key("PMC6", keys_dir)
    assert k.human_verified is True and k.annotator == "two humans"


def test_key_status_must_be_a_real_boolean(keys_dir):
    rec = mock_key_record("PMC7")
    rec["agreement_checked"] = "yes"
    (keys_dir / "PMC7.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(KeyLoadError, match="agreement_checked"):
        load_key("PMC7", keys_dir)


# ================================================== the dataset's keys (option B)

import pathlib  # noqa: E402

DATASET_ANSWERS = pathlib.Path(__file__).resolve().parents[2] / "dataset" / "answers"


def write_key(keys_dir, pid, **slot_overrides):
    rec = mock_key_record(pid)
    rec["slots"].update(slot_overrides)
    (keys_dir / f"{pid}.json").write_text(json.dumps(rec), encoding="utf-8")


@pytest.mark.parametrize("override,msg", [
    ({CATEGORICAL_SLOTS[0]: "up"}, "is not one of"),            # typo in the vocabulary
    ({CATEGORICAL_SLOTS[1]: None}, "is not one of"),
    ({LIST_SLOTS[0]: "one long string"}, "list of strings"),
    ({LIST_SLOTS[0]: [1, 2]}, "list of strings"),
    ({FREE_TEXT_SLOTS[1]: 42}, "text or null"),
    ({"primary_finding": None}, "not annotated"),               # unannotated paper
    ({"primary_finding": "  "}, "not annotated"),
    ({"unexpected": "old slot name"}, "unexpected ['unexpected']"),
])
def test_loader_validates_slot_values(keys_dir, override, msg):
    write_key(keys_dir, "PMC8", **override)
    with pytest.raises(KeyLoadError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        load_key("PMC8", keys_dir)


def test_null_free_text_is_a_valid_key(keys_dir):
    # 10 papers propose no mechanism and 18 state no limitation
    write_key(keys_dir, "PMC9", **{s: None for s in FREE_TEXT_SLOTS if s != "primary_finding"})
    load_key("PMC9", keys_dir)


@pytest.mark.skipif(not DATASET_ANSWERS.is_dir(), reason="dataset repo not alongside")
def test_every_dataset_answer_file_loads_as_a_key():
    files = sorted(DATASET_ANSWERS.glob("*.json"))
    assert files
    for f in files:
        k = load_key(f.stem, DATASET_ANSWERS)
        assert k.human_verified is False                 # MODEL DRAFT, rule 5
        assert "MODEL DRAFT" in (k.annotator or "")
        assert k.evidence_for("primary_finding")         # discussion/conclusions found


@pytest.mark.skipif(not DATASET_ANSWERS.is_dir(), reason="dataset repo not alongside")
def test_a_dataset_key_scores_one_against_itself():
    for f in sorted(DATASET_ANSWERS.glob("*.json"))[:10]:
        k = load_key(f.stem, DATASET_ANSWERS)
        r = run(score_prediction(k.slots, k, MockJudge()))
        assert r["overall"] == 1.0, f.stem
