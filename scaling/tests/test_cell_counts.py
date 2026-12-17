"""Per-cell counts the manifest reports (fix 7).

  llm_cache_hits  this cell's own hits, even with many cells in flight on one
                  shared cache (it was the process's running total)
  failed_calls    agent calls that failed for good anywhere in the cell,
                  including inside nodes that still ended ok (was invisible)
  timeouts        timed-out attempts, including the HTTP client's own
                  APITimeoutError, which the old text check missed
"""

from __future__ import annotations

import asyncio
import json

from agents.agent import AnchorAgent, Completion
from core.types import Cell, NodeResult, SlotPrediction
from orchestration.aggregate import Aggregator
from orchestration.cache import CachedClient, LLMCache
from orchestration.runner import Runner, RunnerConfig
from tests.mocks import mock_context
from topologies.chain import BUILDER as CHAIN
from topologies.independent import BUILDER as INDEPENDENT

GOOD = json.dumps({"primary_finding": "X", "direction_of_effect": "decrease",
                   "primary_outcome_met": "yes", "mechanism_proposed": None,
                   "null_or_negative_results": [], "authors_stated_limitation": None})


class Client:
    def __init__(self, fail_first=0, exc=None):
        self.calls, self.fail_first, self.exc = 0, fail_first, exc

    async def complete(self, messages, **kw):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise self.exc
        return Completion(GOOD, 10, 5, "stop")


def runner_with_cache(client, cache, **cfg):
    wrapped = CachedClient(client, cache)
    agent = AnchorAgent(wrapped, model="m", temperature=0.8, top_p=0.95, max_tokens=800)
    settings = dict(seed=100, retry_backoff_s=0.0)
    settings.update(cfg)
    return Runner(agent, Aggregator(), RunnerConfig(**settings), cache=wrapped)


def cell(graph, paper="PMC1"):
    return Cell("t", graph.number_of_nodes(), paper)


# ------------------------------------------------------------ cache hits

def test_cache_hits_are_per_cell_not_a_running_total(tmp_path):
    r = runner_with_cache(Client(), LLMCache(tmp_path / "c"))
    g = INDEPENDENT.build(4)
    first = asyncio.run(r.run_cell(g, mock_context("PMC1"), cell(g)))
    second = asyncio.run(r.run_cell(g, mock_context("PMC1"), cell(g)))
    assert first.llm_cache_hits == 0          # four different seeds, nothing cached yet
    assert second.llm_cache_hits == 4         # this cell's 4 hits, not 0 + 4 + ...
    assert r.cache.hits == 4                  # the cache's own total, for comparison


def test_cache_hits_stay_separate_for_cells_running_at_the_same_time(tmp_path):
    cache = LLMCache(tmp_path / "c")
    r = runner_with_cache(Client(), cache)
    g = INDEPENDENT.build(4)
    asyncio.run(r.run_cell(g, mock_context("PMC_WARM"), cell(g, "PMC_WARM")))   # warm one paper

    async def both():
        slots = asyncio.Semaphore(8)
        return await asyncio.gather(
            r.run_cell(g, mock_context("PMC_WARM"), cell(g, "PMC_WARM"), slots=slots),
            # A different category, so different prompt text. (The prompt never
            # contains the paper id, so two mock papers with identical text
            # would rightly share cache entries.)
            r.run_cell(g, mock_context("PMC_COLD", category="clinical"),
                       cell(g, "PMC_COLD"), slots=slots))

    warm, cold = asyncio.run(both())
    assert warm.llm_cache_hits == 4 and cold.llm_cache_hits == 0


def test_cache_hits_are_null_when_the_cache_is_off(tmp_path):
    r = runner_with_cache(Client(), LLMCache(None, enabled=False))
    g = INDEPENDENT.build(2)
    assert asyncio.run(r.run_cell(g, mock_context(), cell(g))).llm_cache_hits is None


def test_cache_hits_are_null_when_no_cache_is_wired():
    agent = AnchorAgent(Client(), model="m", temperature=0.8, top_p=0.95, max_tokens=800)
    r = Runner(agent, Aggregator(), RunnerConfig(seed=0))
    g = INDEPENDENT.build(2)
    assert asyncio.run(r.run_cell(g, mock_context(), cell(g))).llm_cache_hits is None


# ------------------------------------------------------- failed calls

class CriticFails:
    """Agent 0 fails whenever it is shown peers, i.e. as the critic on 0->1.
    Node 1 still ends ok, so node_failures cannot see these failures."""

    async def run(self, context, seed, peer_artifacts=()):
        if seed == 0 and peer_artifacts:
            return NodeResult(node_id=-1, agent_seed=seed, prediction=None, error="parse_failed")
        return NodeResult(node_id=-1, agent_seed=seed, llm_calls=1,
                          prediction=SlotPrediction("x", "increase", "yes"))


def test_failed_exchange_calls_inside_an_ok_node_are_counted(tmp_path):
    r = Runner(CriticFails(), Aggregator(), RunnerConfig(seed=0, max_rounds_per_edge=3))
    res = asyncio.run(r.run_cell(CHAIN.build(2), mock_context(), Cell("chain", 2, "P"), tmp_path))
    assert all(n.ok for n in res.node_results)        # node_failures would say 0
    assert res.failed_calls == 3                       # one failed critic call per round


def test_failed_calls_survive_a_resume(tmp_path):
    r = Runner(CriticFails(), Aggregator(), RunnerConfig(seed=0, max_rounds_per_edge=3))
    asyncio.run(r.run_cell(CHAIN.build(2), mock_context(), Cell("chain", 2, "P"), tmp_path))
    again = asyncio.run(r.run_cell(CHAIN.build(2), mock_context(), Cell("chain", 2, "P"), tmp_path))
    assert again.resumed_from_checkpoint == 2
    assert again.failed_calls == 3


def test_a_call_that_fails_after_every_retry_is_one_failed_call():
    r = runner_with_cache(Client(fail_first=99, exc=ConnectionError("down")),
                          LLMCache(None, enabled=False), max_retries=3)
    g = INDEPENDENT.build(1)
    res = asyncio.run(r.run_cell(g, mock_context(), cell(g)))
    assert res.failed_calls == 1 and res.timeouts == 0


def test_failed_calls_reach_the_manifest(tmp_path):
    from metrics.manifest import build_manifest
    owner = tmp_path / "owner.yaml"
    owner.write_text("owner: uzayr\ntopology: chain\n")
    ctx = tmp_path / "ctx"
    ctx.mkdir()
    (ctx / "P.json").write_text("{}")
    r = Runner(CriticFails(), Aggregator(), RunnerConfig(seed=0))
    res = asyncio.run(r.run_cell(CHAIN.build(2), mock_context(), Cell("chain", 2, "P")))
    m = build_manifest(cell=res.cell, graph=res.graph, node_results=res.node_results,
                       aggregation_stats=res.aggregation_stats, started_at=res.started_at,
                       ended_at=res.ended_at, context_dir=ctx, timeouts=res.timeouts,
                       failed_calls=res.failed_calls, owner_path=owner)
    assert m["reliability"]["failed_calls"] == 3 and m["reliability"]["node_failures"] == 0


# ----------------------------------------------------------- timeouts

class APITimeoutError(Exception):
    """Named like openai's, with its message, and no status code."""


def test_the_http_clients_timeout_is_counted_even_when_a_retry_recovers():
    r = runner_with_cache(Client(fail_first=1, exc=APITimeoutError("Request timed out.")),
                          LLMCache(None, enabled=False), max_retries=3)
    g = INDEPENDENT.build(1)
    res = asyncio.run(r.run_cell(g, mock_context(), cell(g)))
    assert res.prediction is not None
    assert res.timeouts == 1 and res.failed_calls == 0


def test_the_runners_own_timeout_is_counted():
    class Slow:
        def __init__(self):
            self.calls = 0

        async def run(self, context, seed, peer_artifacts=()):
            self.calls += 1
            if self.calls == 1:
                await asyncio.sleep(1.0)
            return NodeResult(node_id=-1, agent_seed=seed, llm_calls=1,
                              prediction=SlotPrediction("x", "increase", "yes"))

    r = Runner(Slow(), Aggregator(), RunnerConfig(seed=0, request_timeout_s=0.05,
                                                  max_retries=2, retry_backoff_s=0.0))
    g = INDEPENDENT.build(1)
    res = asyncio.run(r.run_cell(g, mock_context(), cell(g)))
    assert res.prediction is not None and res.timeouts == 1


def test_a_connection_error_is_not_a_timeout():
    r = runner_with_cache(Client(fail_first=1, exc=ConnectionError("refused")),
                          LLMCache(None, enabled=False), max_retries=3)
    g = INDEPENDENT.build(1)
    assert asyncio.run(r.run_cell(g, mock_context(), cell(g))).timeouts == 0
