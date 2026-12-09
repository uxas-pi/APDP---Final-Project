"""agents/prompt.py and agents/agent.py, against a scripted fake client.
No network, no model: everything here is what preflight may run on a laptop."""

from __future__ import annotations

import asyncio
import glob
import json
import pathlib

import pytest

from agents import prompt as P
from agents.agent import AnchorAgent, Completion, TransientLLMError, UNSET_NODE_ID, is_transient
from agents.schema import MAX_PARSE_RETRIES
from core.types import Agent, NodeResult, SlotPrediction
from tests.mocks import mock_context, mock_predictions

ROOT = pathlib.Path(__file__).resolve().parent.parent

GOOD = json.dumps({
    "primary_finding": "Compound X lowered fasting glucose.",
    "direction_of_effect": "decrease", "primary_outcome_met": "yes",
    "mechanism_proposed": "GLP-1R agonism.", "null_or_negative_results": ["Weight unchanged."],
    "authors_stated_limitation": None, "reasoning": "design",
})


class FakeClient:
    """Returns scripted Completions in order; records every call."""

    def __init__(self, *replies, prompt_tokens=100, completion_tokens=50, raises=None):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.pt, self.ct, self.raises = prompt_tokens, completion_tokens, raises

    async def complete(self, messages, *, model, temperature, top_p, max_tokens, seed):
        self.calls.append(dict(messages=messages, model=model, temperature=temperature,
                               top_p=top_p, max_tokens=max_tokens, seed=seed))
        if self.raises:
            raise self.raises
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Completion):
            return r
        return Completion(r, self.pt, self.ct, "stop")


def make(client, **kw) -> AnchorAgent:
    args = dict(model="/models/test", temperature=0.8, top_p=0.95, max_tokens=800)
    args.update(kw)
    return AnchorAgent(client, **args)


def run(agent, ctx=None, seed=7, peers=()):
    return asyncio.run(agent.run(ctx or mock_context(), seed, peers))


# ------------------------------------------------------------------ protocol

def test_agent_satisfies_the_protocol():
    assert isinstance(make(FakeClient(GOOD)), Agent)


def test_successful_run():
    c = FakeClient(GOOD)
    r = run(make(c))
    assert isinstance(r, NodeResult) and r.ok
    assert r.prediction.direction_of_effect == "decrease"
    assert r.node_id == UNSET_NODE_ID and r.agent_seed == 7
    assert (r.llm_calls, r.parse_retries, r.error) == (1, 0, None)
    assert (r.prompt_tokens, r.completion_tokens) == (100, 50)
    assert r.latency_ms >= 0 and r.tool_calls == []


def test_model_parameters_and_seed_reach_the_call():
    c = FakeClient(GOOD)
    run(make(c), seed=12345)
    call = c.calls[0]
    assert (call["model"], call["temperature"], call["top_p"], call["max_tokens"], call["seed"]) == \
        ("/models/test", 0.8, 0.95, 800, 12345)


# ------------------------------------------------------------------- retries

def test_one_bad_reply_then_good_counts_a_retry_and_both_calls():
    c = FakeClient("not json", GOOD)
    r = run(make(c))
    assert r.ok and r.parse_retries == 1 and r.llm_calls == 2
    assert (r.prompt_tokens, r.completion_tokens) == (200, 100)


def test_retry_prompt_shows_the_error_and_does_not_grow():
    c = FakeClient("not json", "still not json", GOOD)
    r = run(make(c))
    assert r.ok and r.parse_retries == 2
    first, second, third = (x["messages"] for x in c.calls)
    assert len(second) == len(third) == len(first) + 2        # original + bad reply + repair, always
    assert second[-2] == {"role": "assistant", "content": "not json"}
    assert "could not be used" in second[-1]["content"]
    assert third[-2]["content"] == "still not json"           # only the latest bad reply


def test_always_malformed_is_a_recorded_failure_not_a_drop():
    c = FakeClient("garbage")
    r = run(make(c))
    assert not r.ok and r.prediction is None
    assert r.parse_retries == MAX_PARSE_RETRIES and r.llm_calls == MAX_PARSE_RETRIES + 1
    assert r.error and r.error.startswith("parse_failed")
    assert len(c.calls) == MAX_PARSE_RETRIES + 1


def test_truncated_reply_is_treated_as_a_failure_and_retried():
    cut = Completion(GOOD, 100, 800, "length")
    c = FakeClient(cut, GOOD)
    r = run(make(c))
    assert r.ok and r.parse_retries == 1
    assert "cut off" in c.calls[1]["messages"][-1]["content"]


def test_a_valid_looking_reply_that_hit_the_limit_is_still_rejected():
    c = FakeClient(Completion(GOOD, 1, 800, "length"))
    r = run(make(c))
    assert not r.ok and "cut off" in r.error


class HTTPError(Exception):
    """Shaped like openai.APIStatusError: carries an int status_code."""

    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def test_transport_failure_is_raised_for_the_orchestrator_to_retry():
    c = FakeClient(GOOD, raises=ConnectionError("server down"))
    with pytest.raises(TransientLLMError, match="llm_call_failed: ConnectionError"):
        run(make(c))


@pytest.mark.parametrize("exc", [ConnectionError("refused"), TimeoutError("slow"),
                                 OSError("reset"), HTTPError(500), HTTPError(503),
                                 HTTPError(429), HTTPError(408)])
def test_transient_failures_are_classified_as_transient(exc):
    assert is_transient(exc)
    with pytest.raises(TransientLLMError):
        run(make(FakeClient(GOOD, raises=exc)))


@pytest.mark.parametrize("status", [400, 401, 404, 413, 422])
def test_permanent_rejection_is_recorded_not_raised(status):
    """e.g. a prompt longer than max-model-len: retrying would fail identically."""
    assert not is_transient(HTTPError(status))
    r = run(make(FakeClient(GOOD, raises=HTTPError(status))))
    assert not r.ok and r.prediction is None and r.llm_calls == 0
    assert r.error.startswith("llm_request_rejected: HTTPError")


# ----------------------------------------------- retry through the real runner

def _runner_for(client, **cfg):
    from orchestration.aggregate import Aggregator
    from orchestration.runner import Runner, RunnerConfig
    settings = dict(seed=10, max_retries=3, retry_backoff_s=0.0)
    settings.update(cfg)
    return Runner(make(client), Aggregator(), RunnerConfig(**settings))


def _single_node(runner):
    from core.types import Cell
    from topologies.independent import BUILDER
    return asyncio.run(runner.run_cell(BUILDER.build(1), mock_context(), Cell("independent", 1, "PMC1")))


class BlipClient:
    """Raises `exc` for the first `fails` calls, then answers."""

    def __init__(self, fails, exc=None):
        self.fails, self.calls = fails, 0
        self.exc = exc or ConnectionError("server restarting")

    async def complete(self, messages, **kw):
        self.calls += 1
        if self.calls <= self.fails:
            raise self.exc
        return Completion(GOOD, 100, 50, "stop")


def test_one_blip_is_retried_by_the_runner_and_the_node_succeeds():
    client = BlipClient(fails=1)
    res = _single_node(_runner_for(client))
    assert res.prediction is not None and res.node_results[0].ok
    assert client.calls == 2


def test_two_blips_within_three_attempts_still_succeed():
    client = BlipClient(fails=2)
    res = _single_node(_runner_for(client, max_retries=3))
    assert res.node_results[0].ok and client.calls == 3


def test_a_dead_server_fails_the_node_after_the_retry_budget_with_its_real_id():
    client = BlipClient(fails=99)
    res = _single_node(_runner_for(client, max_retries=3))
    node = res.node_results[0]
    assert not node.ok and res.prediction is None and client.calls == 3
    assert node.node_id == 0 and "llm_call_failed" in node.error and "attempt 3" in node.error


def test_a_permanent_rejection_is_not_retried():
    client = BlipClient(fails=99, exc=HTTPError(400))
    res = _single_node(_runner_for(client, max_retries=3))
    assert not res.node_results[0].ok and client.calls == 1
    assert res.node_results[0].error.startswith("llm_request_rejected")


def test_retries_back_off_between_attempts():
    import time
    client = BlipClient(fails=2)
    started = time.perf_counter()
    res = _single_node(_runner_for(client, max_retries=3, retry_backoff_s=0.05))
    elapsed = time.perf_counter() - started
    assert res.node_results[0].ok
    assert elapsed >= 0.05 + 0.10 - 0.01          # 0.05 s, then 0.10 s


def test_no_backoff_after_the_last_attempt():
    import time
    client = BlipClient(fails=99)
    started = time.perf_counter()
    _single_node(_runner_for(client, max_retries=2, retry_backoff_s=0.2))
    assert time.perf_counter() - started < 0.2 + 0.15   # one pause only, not two


# ------------------------------------------------------------- peers / prompt

def test_no_peers_means_no_peer_block():
    c = FakeClient(GOOD)
    run(make(c))
    assert "peer_predictions" not in c.calls[0]["messages"][1]["content"]


def test_peers_are_shown_and_their_reasoning_is_not():
    peers = tuple(mock_predictions(3, agreement=0.5))
    assert all(p.reasoning for p in peers)                       # fixtures do carry reasoning
    c = FakeClient(GOOD)
    run(make(c), peers=peers)
    text = c.calls[0]["messages"][1]["content"]
    assert "<peer_predictions>" in text and "Prediction 3:" in text
    assert "mock reasoning" not in text                          # stripped before the prompt
    assert "consensus primary_finding" in text or "dissent primary_finding" in text


def test_peer_order_is_preserved():
    a = SlotPrediction("first finding", "increase", "yes")
    b = SlotPrediction("second finding", "decrease", "no")
    c = FakeClient(GOOD)
    run(make(c), peers=(a, b))
    text = c.calls[0]["messages"][1]["content"]
    assert text.index("first finding") < text.index("second finding")


def test_more_peers_make_a_longer_prompt_linearly():
    def size(k):
        c = FakeClient(GOOD)
        run(make(c), peers=tuple(mock_predictions(k)) if k else ())
        return len(c.calls[0]["messages"][1]["content"])
    # the first peer also adds the fixed instruction paragraph; after that each
    # extra peer adds about the same amount, never more (artifact-only, no dialogue)
    s = [size(k) for k in (1, 2, 3, 4, 8)]
    steps = [s[1] - s[0], s[2] - s[1], s[3] - s[2], (s[4] - s[3]) / 4]
    assert max(steps) < 1.5 * min(steps)


def test_prompt_never_contains_paper_id_year_or_scoring_language():
    ctx = mock_context(paper_id="PMC4242424", year=2031)
    msgs = P.build_messages(ctx)
    blob = "\n".join(m["content"] for m in msgs)
    assert "PMC4242424" not in blob and "2031" not in blob
    for word in ("answer key", "ground truth", "scored", "judge"):
        assert word not in blob.lower()


def test_prompt_is_deterministic_and_delimits_the_paper():
    a = P.build_messages(mock_context())
    b = P.build_messages(mock_context())
    assert a == b
    assert "<paper>" in a[1]["content"] and "</paper>" in a[1]["content"]
    assert "Study category: in_vivo" in a[1]["content"]


def test_study_summary_is_rendered_before_the_paper_in_a_fixed_order():
    text = P.build_messages(mock_context())[1]["content"]
    assert "<study_summary>" in text and "</study_summary>" in text
    assert text.index("<study_summary>") < text.index("<paper>")
    assert text.index("Stated objective:") < text.index("Experimental units:") < text.index("Measurements taken:")
    assert "- Body weight" in text and "- OGTT" in text


def test_no_summary_block_when_the_context_has_no_summary_fields():
    from core.types import PaperContext
    bare = PaperContext("PMC1", "in_vivo", 2025, {"introduction": "i", "methods": "m"}, 2)
    text = P.build_messages(bare)[1]["content"]
    assert "study_summary" not in text and "<paper>" in text


def test_partial_summary_renders_only_what_exists():
    from dataclasses import replace
    c = replace(mock_context(), experimental_units=None, measurements_taken=())
    text = P.build_messages(c)[1]["content"]
    assert "Stated objective:" in text
    assert "Experimental units:" not in text and "Measurements taken:" not in text


def test_system_prompt_tells_the_model_about_the_summary():
    assert "<study_summary>" in P.SYSTEM_PROMPT and "contains no results" in P.SYSTEM_PROMPT


def test_system_prompt_names_every_reply_key():
    for k in P.REPLY_KEYS:
        assert f'"{k}"' in P.SYSTEM_PROMPT


def test_determinism_same_inputs_same_calls_same_result():
    c1, c2 = FakeClient(GOOD), FakeClient(GOOD)
    r1, r2 = run(make(c1), seed=3), run(make(c2), seed=3)
    assert c1.calls == c2.calls
    assert r1.prediction == r2.prediction


# ---------------------------------------------------------------- guard rails

def test_enabled_tools_are_refused():
    with pytest.raises(NotImplementedError):
        make(FakeClient(GOOD), tools_enabled=("rdkit",))


def test_zero_temperature_and_missing_model_are_refused():
    with pytest.raises(ValueError):
        make(FakeClient(GOOD), temperature=0)
    with pytest.raises(ValueError):
        make(FakeClient(GOOD), model=None)


def test_from_config_with_a_null_model_name_is_refused(tmp_path):
    import yaml
    cfg = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    cfg["model"]["name"] = None
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        AnchorAgent.from_config(path, client=FakeClient(GOOD))


def test_the_shared_config_names_the_agent_by_its_logical_served_name():
    """model.name is what every request sends as `model`, and what vLLM serves
    under (--served-model-name). A path here would differ per person."""
    agent = AnchorAgent.from_config(client=FakeClient(GOOD))
    assert agent.model == "mistral-small-3.2-24b-instruct"
    assert "/" not in agent.model
    c = FakeClient(GOOD)
    run(AnchorAgent.from_config(client=c))
    assert c.calls[0]["model"] == "mistral-small-3.2-24b-instruct"


# ----------------------------------------------------------------- real data

REAL = sorted(glob.glob(str(ROOT / "dataset" / "context" / "*.json")))


@pytest.mark.skipif(len(REAL) == 0, reason="dataset/context not present")
def test_prompt_builds_for_every_real_paper_and_stays_inside_the_window():
    from agents.loader import load_context
    longest = 0
    for f in REAL:
        pid = pathlib.Path(f).stem
        ctx = load_context(pid)
        blob = "\n".join(m["content"] for m in P.build_messages(ctx))
        assert pid not in blob
        longest = max(longest, len(blob))
    # chars/4 is the same rough estimate the dataset uses for token_count
    assert longest / 4 < 14_000, f"longest prompt is about {longest // 4} tokens"
