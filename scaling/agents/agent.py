"""
Stage 1 -- the anchor agent. Satisfies core.types.Agent.

One call = one NodeResult. The same agent runs at every n and on every
topology; what changes between them is only `peer_artifacts`.

What it does
  * builds the prompt from agents.prompt (shared text) and the context from
    agents.loader (the only path to a paper);
  * calls the model through an injected LLMClient, so tests and the mock
    dry-run never touch a network and the LLM cache can wrap the client;
  * parses the reply with agents.schema. An unusable reply is re-asked up to
    MAX_PARSE_RETRIES times; after that the node FAILS with a recorded error
    (prediction None). Nothing is dropped silently;
  * records llm_calls, prompt and completion tokens, latency and parse
    retries on every NodeResult, success or failure;
  * is deterministic given (context, peer_artifacts, seed): no randomness of
    its own, and `seed` is passed to the model call.

What it deliberately does not do
  * Tools. `tools.enabled` is [] for this study. Enabling any raises, rather
    than running without the cache and rate limit the spec requires.
  * Retry transport errors itself. A TRANSIENT failure (connection refused or
    reset, timeout, HTTP 408/429/5xx) is RAISED as TransientLLMError, so the
    orchestrator's bounded, backed-off retry in Runner._call handles it and
    counts it. A PERMANENT rejection (any other HTTP 4xx, e.g. a prompt longer
    than the server's max-model-len) is RECORDED as a failed NodeResult and
    returned, because retrying it would fail identically. Before this split,
    every failure was returned, so the runner never retried anything and one
    server blip failed a node for good.
    The (model, prompt_hash, temperature, seed) cache also belongs to the
    orchestrator, which wraps the client it hands this agent.
  * Know its node id. NodeResult.node_id is returned as -1 and the runner
    overwrites it, so a runner that forgets shows up as -1, not as a wrong id.
"""

from __future__ import annotations

import pathlib
import time
from dataclasses import dataclass
from typing import Protocol

import yaml

from agents import prompt as P
from agents.schema import MAX_PARSE_RETRIES, SchemaError, parse_prediction
from core.types import NodeResult, PaperContext, SlotPrediction

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "experiment.yaml"

UNSET_NODE_ID = -1

# HTTP statuses worth retrying: request timeout, rate limit, any server error.
_RETRYABLE_STATUS = {408, 429}


class TransientLLMError(RuntimeError):
    """The model call failed in a way that may succeed if repeated. Raised so
    the orchestrator retries it; never caught inside the agent."""


def is_transient(exc: BaseException) -> bool:
    """Classify a model-call exception. An HTTP response with a status code is
    transient only for 408, 429 and 5xx; an exception with no status code
    (connection refused or reset, DNS, timeouts) is a transport failure and is
    always transient."""
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        return True
    return status in _RETRYABLE_STATUS or status >= 500


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = "stop"


class LLMClient(Protocol):
    async def complete(self, messages: list[dict], *, model: str, temperature: float,
                       top_p: float, max_tokens: int, seed: int) -> Completion:
        ...


class OpenAIClient:
    """vLLM's OpenAI-compatible server. `openai` is imported lazily so that
    importing this module (tests, preflight) needs no network library."""

    def __init__(self, base_url: str, timeout_s: float, api_key: str = "EMPTY"):
        from openai import AsyncOpenAI
        # max_retries=0: retries are the orchestrator's job and must be counted.
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key,
                                   timeout=timeout_s, max_retries=0)

    async def complete(self, messages, *, model, temperature, top_p, max_tokens, seed):
        r = await self._client.chat.completions.create(
            model=model, messages=messages, temperature=temperature,
            top_p=top_p, max_tokens=max_tokens, seed=seed)
        choice = r.choices[0]
        usage = r.usage
        return Completion(
            text=choice.message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            finish_reason=choice.finish_reason,
        )


class AnchorAgent:
    def __init__(self, client: LLMClient, *, model: str, temperature: float,
                 top_p: float, max_tokens: int, tools_enabled: tuple[str, ...] = ()):
        if tools_enabled:
            raise NotImplementedError(
                f"tools {list(tools_enabled)} are enabled in config but this agent has none "
                "implemented. tools.enabled must be [] (cached, rate-limited tools are not built).")
        if not model:
            raise ValueError("model name is empty (config model.name is null?)")
        if temperature <= 0:
            raise ValueError("temperature must be > 0 or every agent is identical")
        self._client = client
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

    @classmethod
    def from_config(cls, config_path: str | pathlib.Path = DEFAULT_CONFIG, *,
                    client: LLMClient | None = None,
                    base_url: str | None = None) -> "AnchorAgent":
        """Build from config/experiment.yaml. Pass `base_url` to override the
        file's (each array task serves vLLM on its own port)."""
        cfg = yaml.safe_load(pathlib.Path(config_path).read_text(encoding="utf-8"))
        m = cfg["model"]
        if client is None:
            client = OpenAIClient(base_url or m["base_url"],
                                  cfg["orchestration"]["request_timeout_s"])
        return cls(client, model=m["name"], temperature=m["temperature"],
                   top_p=m["top_p"], max_tokens=m["max_tokens"],
                   tools_enabled=tuple((cfg.get("tools") or {}).get("enabled") or ()))

    async def run(self, context: PaperContext, seed: int,
                  peer_artifacts: tuple[SlotPrediction, ...] = ()) -> NodeResult:
        # Strip reasoning again here: a peer's reasoning must never reach a prompt.
        peers = tuple(p.as_artifact() for p in peer_artifacts)
        messages = P.build_messages(context, peers)
        result = NodeResult(node_id=UNSET_NODE_ID, agent_seed=seed, prediction=None)

        started = time.perf_counter()
        convo = messages
        retries = 0
        while True:
            try:
                comp = await self._client.complete(
                    convo, model=self.model, temperature=self.temperature,
                    top_p=self.top_p, max_tokens=self.max_tokens, seed=seed)
            except Exception as e:
                if is_transient(e):
                    # Let the orchestrator retry the whole call, with backoff.
                    raise TransientLLMError(
                        f"llm_call_failed: {type(e).__name__}: {e}"[:500]) from e
                # Permanent rejection: retrying would fail the same way.
                result.error = f"llm_request_rejected: {type(e).__name__}: {e}"[:500]
                break
            result.llm_calls += 1
            result.prompt_tokens += comp.prompt_tokens
            result.completion_tokens += comp.completion_tokens
            try:
                if comp.finish_reason == "length":
                    raise SchemaError("the reply was cut off at the token limit; "
                                      "keep every value shorter")
                result.prediction = parse_prediction(comp.text)
                break
            except SchemaError as e:
                if retries >= MAX_PARSE_RETRIES:
                    result.error = f"parse_failed after {retries} retries: {e}"[:500]
                    break
                retries += 1
                result.parse_retries = retries
                convo = P.build_repair_messages(messages, comp.text, str(e))
        result.latency_ms = (time.perf_counter() - started) * 1000.0
        return result
