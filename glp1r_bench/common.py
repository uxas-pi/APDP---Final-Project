"""Shared helpers: paths, config, hashing, JSONL I/O, HTTP with bounded retry."""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import requests

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "collection.json"
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"
AUDIT_DIR = DATA / "audit"
MANIFEST_PATH = DATA / "manifest.jsonl"
# What a published clone ships: the same records, limited to the dataset's papers.
# Used automatically when the full working manifest is not present.
MANIFEST_DATASET_PATH = DATA / "manifest_dataset.jsonl"


def manifest_path() -> Path:
    return MANIFEST_PATH if MANIFEST_PATH.exists() else MANIFEST_DATASET_PATH


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_config(path: Path = CONFIG_PATH) -> dict:
    raw = path.read_bytes()
    cfg = json.loads(raw)
    # Config version = content hash, so any edit is visible in job records.
    cfg["_config_version"] = sha256_bytes(raw)[:12]
    return cfg


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i} is not valid JSON: {e}") from e
    return out


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_jsonl_atomic(path: Path, recs: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


class HttpError(Exception):
    def __init__(self, msg: str, status: int | None = None, attempts: int = 0):
        super().__init__(msg)
        self.status = status
        self.attempts = attempts


RETRY_STATUS = {429, 500, 502, 503, 504}


def make_session(cfg: dict) -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = cfg["http"]["user_agent"]
    return s


_tls = threading.local()


def thread_session(cfg: dict) -> requests.Session:
    """One Session per worker thread (requests.Session is not guaranteed thread-safe)."""
    if getattr(_tls, "session", None) is None:
        _tls.session = make_session(cfg)
    return _tls.session


class _Fetched:
    """Minimal response object returned by http_get (body fully read)."""
    def __init__(self, status_code: int, content: bytes):
        self.status_code, self.content = status_code, content

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", "replace")

    def json(self):
        return json.loads(self.content)


def _read_with_deadline(r, deadline: float) -> bytes:
    """Read a streamed body, aborting if total wall time passes the deadline.

    requests' own timeout only bounds the gap between bytes, so a server that
    trickles data can otherwise hold a connection open indefinitely.
    """
    if not hasattr(r, "iter_content"):  # test doubles
        return r.content
    chunks = []
    try:
        for chunk in r.iter_content(chunk_size=65536):
            chunks.append(chunk)
            if time.monotonic() > deadline:
                raise requests.Timeout("total deadline exceeded while reading body")
    finally:
        r.close()
    return b"".join(chunks)


def http_get(
    session: requests.Session,
    url: str,
    cfg: dict,
    params: dict | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[_Fetched, int]:
    """GET with connect/read timeouts, a hard total deadline per attempt, and
    bounded exponential backoff.

    Returns (response, attempts). Raises HttpError after the last attempt.
    Non-retryable 4xx responses raise immediately.
    """
    h = cfg["http"]
    last_err = ""
    status = None
    for attempt in range(1, h["max_attempts"] + 1):
        try:
            deadline = time.monotonic() + h["total_deadline_seconds"]
            r = session.get(url, params=params, stream=True,
                            timeout=(h["connect_timeout_seconds"], h["timeout_seconds"]))
            status = r.status_code
            body = _read_with_deadline(r, deadline)
            if status == 200:
                return _Fetched(status, body), attempt
            last_err = f"HTTP {status}: {body[:200]!r}"
            if r.status_code not in RETRY_STATUS:
                raise HttpError(last_err, status, attempt)
        except requests.RequestException as e:
            last_err = f"{type(e).__name__}: {e}"
            status = None
        if attempt < h["max_attempts"]:
            sleep(h["backoff_base_seconds"] * (2 ** (attempt - 1)) + random.uniform(0, 0.5))
    raise HttpError(last_err, status, h["max_attempts"])
