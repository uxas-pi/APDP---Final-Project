"""File-backed LLM response cache. Vrishab owns this file.

Keyed on (model, prompt_hash, temperature, seed), per CLAUDE.md "Conventions".

WHY A CACHE IS NOT AN OPTIMISATION HERE
---------------------------------------
n=4 and n=128 must answer against the same model outputs for the same inputs,
or the scaling curve partly measures sampling noise. The cache is what makes a
re-run reproduce rather than re-sample. It also makes a resumed sweep cheap,
but that is the lesser reason.

Not an async class on purpose: reads and writes are small local file
operations, and keeping them synchronous avoids an await inside the agent's
hot path for something that takes microseconds.

The agent owns the call, so the agent owns the cache. The runner constructs
one and hands it over; see agents/agent.py (Uzayr).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
import threading


def prompt_hash(prompt: str) -> str:
    """Stable hash of prompt text. Line endings normalised so a Windows and a
    Linux machine agree."""
    return hashlib.sha256(prompt.replace("\r\n", "\n").encode("utf-8")).hexdigest()


class LLMCache:
    """A content-addressed store of model responses.

    Thread-safe for concurrent writes from same-depth nodes. Entries are
    written atomically, so a crash mid-write cannot leave a truncated response
    that a later run would happily treat as a hit.
    """

    def __init__(self, root: pathlib.Path | str | None, *, enabled: bool = True) -> None:
        self.enabled = enabled and root is not None
        self.root = pathlib.Path(root) if root is not None else None
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    def key(self, *, model: str, prompt: str, temperature: float, seed: int) -> str:
        parts = f"{model}|{prompt_hash(prompt)}|{temperature!r}|{seed}"
        return hashlib.sha256(parts.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> pathlib.Path:
        # Shard by the first two characters: 200k entries in one directory is
        # slow on most filesystems and miserable on a network mount.
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.exists():
            with self._lock:
                self.misses += 1
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # A corrupt entry is a miss, not a crash. It will be overwritten.
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            self.hits += 1
        return payload

    def put(self, key: str, value: dict) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(value, handle, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            pathlib.Path(tmp).unlink(missing_ok=True)
            raise

    @property
    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "enabled": self.enabled,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total else 0.0,
        }


class CachedClient:
    """Wraps an agents.agent.LLMClient so its completions are cached.

    agents/agent.py states that node-level retry and the
    (model, prompt_hash, temperature, seed) cache "belong to the orchestrator,
    which wraps the client it hands this agent". This is that wrapper: the
    agent is unchanged and unaware it is being cached.

    Duck-typed against the LLMClient protocol rather than importing it, so
    orchestration does not take a dependency on agents. The shape must match:

        async def complete(messages, *, model, temperature, top_p,
                           max_tokens, seed) -> Completion
    """

    def __init__(self, client, cache: LLMCache) -> None:
        self._client = client
        self._cache = cache

    @property
    def hits(self) -> int:
        """LLM calls served from cache. metrics.manifest wants this as
        llm_cache_hits, counted separately from tool-cache hits."""
        return self._cache.hits

    async def complete(self, messages: list[dict], *, model: str, temperature: float,
                       top_p: float, max_tokens: int, seed: int):
        # Key on the whole message list. Keying on the user turn alone would
        # collide across prompt revisions and silently serve answers produced
        # by a previous version of agents/prompt.py.
        prompt = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        key = self._cache.key(model=model, prompt=prompt,
                              temperature=temperature, seed=seed)

        hit = self._cache.get(key)
        if hit is not None:
            return _as_completion(hit)

        result = await self._client.complete(
            messages, model=model, temperature=temperature, top_p=top_p,
            max_tokens=max_tokens, seed=seed)
        self._cache.put(key, {
            "text": result.text,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "finish_reason": result.finish_reason,
        })
        return result


def _as_completion(payload: dict):
    """Rebuild the agent's Completion from a cached payload.

    Imported locally so that importing orchestration.cache does not pull in
    agents, and so a cached reply is the same type as a fresh one.
    """
    from agents.agent import Completion

    return Completion(
        text=payload["text"],
        prompt_tokens=payload.get("prompt_tokens", 0),
        completion_tokens=payload.get("completion_tokens", 0),
        finish_reason=payload.get("finish_reason"),
    )
