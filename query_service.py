# -*- coding: utf-8 -*-
"""Canonical OfferClaw query execution shared by Web, CLI, and WeChat."""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextvars import copy_context
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time
from typing import Any, Iterator

from model_call_context import model_call_scope, remaining_seconds


QUERY_SERVICE_VERSION = "offerclaw.query-service.v1"
DEFAULT_REPLY_CHARS = 1800
_FINGERPRINT_FILES = (
    "query_service.py", "rag_api.py", "rag_gate.py", "rag_multi_source.py",
    "rag_query_plan.py", "semantic_query_planner.py", "wechat_data_bridge.py",
    "wechat_dispatch.py",
)
_WARMUP_LOCK = threading.Lock()
_WARMUP_STATUS: dict[str, Any] = {
    "status": "not_started",
    "embedding": "not_started",
    "reranker": "not_started",
    "elapsed_ms": 0.0,
}
_QUERY_RUNTIME_LOCK = threading.Lock()
_QUERY_RUNTIME: _BoundedQueryRuntime | None = None


class _BoundedQueryRuntime:
    """Bound concurrent queries, including work that outlives its caller's wait."""

    def __init__(self) -> None:
        workers = max(1, int(os.environ.get("OFFERCLAW_QUERY_WORKERS", "4") or 4))
        queued = max(0, int(os.environ.get("OFFERCLAW_QUERY_QUEUE", "8") or 8))
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="offerclaw-query")
        self.capacity = threading.BoundedSemaphore(workers + queued)

    def submit(self, fn: Any, *, deadline: float) -> Future[Any] | None:
        wait = min(0.1, max(0.0, deadline - time.monotonic()))
        if not self.capacity.acquire(timeout=wait):
            return None
        try:
            future = self.executor.submit(copy_context().run, fn)
        except Exception:
            self.capacity.release()
            raise
        future.add_done_callback(lambda _future: self.capacity.release())
        return future


def _query_runtime() -> _BoundedQueryRuntime:
    global _QUERY_RUNTIME
    with _QUERY_RUNTIME_LOCK:
        if _QUERY_RUNTIME is None:
            _QUERY_RUNTIME = _BoundedQueryRuntime()
        return _QUERY_RUNTIME


def _query_budget(timeout_seconds: float | None) -> float:
    try:
        configured = max(0.05, float(os.environ.get("OFFERCLAW_QUERY_TIMEOUT_SECONDS", "180") or 180))
    except (TypeError, ValueError):
        configured = 180.0
    requested = configured if timeout_seconds is None else min(configured, max(0.05, float(timeout_seconds)))
    return remaining_seconds(requested)


def _timeout_payload(question: str) -> dict[str, Any]:
    return {
        "query": question, "answer": "本次查询超时，回答未完成。请稍后重试。",
        "mode": "query_timeout", "in_kb": False, "sources": [],
        "source_status": {}, "coverage": {}, "freshness": "",
        "decision": "error", "answer_action": "abstain",
    }


def _timeout_events() -> Iterator[dict[str, Any]]:
    yield {"type": "meta", "mode": "query_timeout", "in_kb": False,
           "sources": [], "source_status": {}, "coverage": {},
           "query_service_version": QUERY_SERVICE_VERSION}
    yield {"type": "error", "code": "query_timeout",
           "error": "本次查询超时，回答未完成。请稍后重试。", "incomplete": True}


def query_runtime_status() -> dict[str, Any]:
    return dict(_WARMUP_STATUS)


def warm_query_runtime() -> dict[str, Any]:
    """Load the local embedding and reranker before the service accepts traffic."""
    if _WARMUP_STATUS.get("status") == "ready":
        return query_runtime_status()
    with _WARMUP_LOCK:
        if _WARMUP_STATUS.get("status") == "ready":
            return query_runtime_status()
        started = time.perf_counter()
        _WARMUP_STATUS.update({
            "status": "warming", "embedding": "loading", "reranker": "not_started",
        })
        try:
            from day1_api_starter import load_local_env
            from rag_tools import get_embedding_config, get_embeddings_batch

            load_local_env()
            embedding = get_embedding_config()
            if embedding.get("provider") != "local":
                raise RuntimeError("query service requires the local embedding provider")
            get_embeddings_batch(["OfferClaw query runtime warmup"], max_retries=1)
            _WARMUP_STATUS["embedding"] = "ready"

            from rag_rerank import _load_reranker, rerank_enabled
            from rag_retrieval_trace import retrieval_profile_registry

            if rerank_enabled():
                profile = retrieval_profile_registry()["baseline"]
                reranker = _load_reranker(profile.reranker_model)
                if reranker is None:
                    raise RuntimeError("local reranker could not be loaded")
                reranker.predict([["warmup", "warmup"]])
                _WARMUP_STATUS["reranker"] = "ready"
            else:
                _WARMUP_STATUS["reranker"] = "disabled"
            _WARMUP_STATUS.update({
                "status": "ready",
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            })
        except Exception as exc:
            _WARMUP_STATUS.update({
                "status": "failed",
                "error_type": type(exc).__name__,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            })
            raise
    return query_runtime_status()


def repository_fingerprint(root: str | Path | None = None) -> str:
    base = Path(root) if root else Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in _FINGERPRINT_FILES:
        path = base / name
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes() if path.is_file() else b"missing")
        digest.update(b"\0")
    return digest.hexdigest()


def split_reply_parts(text: str, max_chars: int = DEFAULT_REPLY_CHARS) -> list[str]:
    """Split complete replies at paragraph/line boundaries without dropping text."""
    value = str(text or "").strip()
    if not value:
        return []
    if max_chars < 200:
        raise ValueError("max_chars is too small")
    parts: list[str] = []
    current = ""
    blocks = value.splitlines(keepends=True)
    for block in blocks:
        while len(block) > max_chars:
            if current:
                parts.append(current.rstrip())
                current = ""
            cut = block.rfind(" ", 0, max_chars + 1)
            if cut < max_chars // 2:
                cut = max_chars
            parts.append(block[:cut].rstrip())
            block = block[cut:].lstrip()
        if len(current) + len(block) > max_chars and current:
            parts.append(current.rstrip())
            current = block
        else:
            current += block
    if current.strip():
        parts.append(current.rstrip())
    return [part for part in parts if part]


@dataclass
class QueryExecutionResult:
    payload: dict[str, Any]
    model_usage: dict[str, Any]
    data_version: str
    trace_id: str
    status: str

    @property
    def answer(self) -> str:
        return str(self.payload.get("answer") or "")

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.payload,
            "status": self.status,
            "data_version": self.data_version,
            "model_usage": self.model_usage,
            "trace_id": self.trace_id,
            "query_service_version": QUERY_SERVICE_VERSION,
        }

    def wechat_dict(self) -> dict[str, Any]:
        sources = [str(value) for value in self.payload.get("sources") or [] if str(value)]
        answer = self.answer.strip()
        failed = self.status == "timeout" or self.payload.get("mode") in {
            "planning_error", "query_busy", "query_timeout", "retrieval_error",
        }
        if failed:
            complete = answer
        else:
            complete = ""
        as_of = self.payload.get("freshness") or dt.datetime.now().astimezone().isoformat(
            timespec="seconds"
        )
        if isinstance(as_of, dict):
            as_of = as_of.get("as_of") or as_of.get("updated_at") or ""
        footer = (
            f"数据来源：Windows OfferClaw 真实数据｜截至 {as_of or '时间未记录'}"
            f"｜数据版本 {self.data_version[:16]}\n"
            f"OfferClaw 模型调用 {self.model_usage.get('offerclaw_calls', 0)}"
            "｜OpenClaw 模型调用 0"
        )
        if not failed:
            complete = f"{answer}\n\n{footer}" if answer else footer
        return {
            "schema_version": "offerclaw.wechat-query.response.v1",
            "status": self.status,
            "answer": complete,
            "reply_parts": split_reply_parts(complete),
            "service_mode": self.payload.get("service_mode")
            or (self.payload.get("intent_frame") or {}).get("service_mode") or "",
            "routes": self.payload.get("routes") or [],
            "sources": sources,
            "freshness": self.payload.get("freshness") or as_of,
            "data_version": self.data_version,
            "model_usage": self.model_usage,
            "trace_id": self.trace_id,
            "mode": self.payload.get("mode") or "",
            "answer_action": self.payload.get("answer_action") or "answer",
            "resolved_entities": self.payload.get("resolved_entities") or {},
            "intent_frame": self.payload.get("intent_frame") or {},
        }


def _data_version(result: dict[str, Any]) -> str:
    from business_read_service import authoritative_data_version

    authoritative = authoritative_data_version()
    value = {
        "authoritative": authoritative,
        "index": result.get("index_fingerprint") or "",
        "sources": sorted(str(item) for item in result.get("sources") or []),
    }
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def execute_query(question: str, top_k: int = 5, *, context: list[str] | None = None,
                  conversation_id: str = "", timeout_seconds: float | None = None,
                  trace_id: str = "") -> QueryExecutionResult:
    question = str(question or "").strip()
    if not question:
        raise ValueError("question cannot be empty")
    if len(question) > 12_000:
        raise ValueError("question is too long")
    if not 1 <= int(top_k) <= 20:
        raise ValueError("top_k must be between 1 and 20")
    if not trace_id:
        trace_id = "query_" + hashlib.sha256(
            f"{conversation_id}|{question}|{dt.datetime.now().timestamp()}".encode("utf-8")
        ).hexdigest()[:20]
    try:
        budget = _query_budget(timeout_seconds)
    except TimeoutError:
        return QueryExecutionResult(_timeout_payload(question), {}, "", trace_id, "timeout")
    deadline = time.monotonic() + budget

    def run() -> QueryExecutionResult:
        if time.monotonic() >= deadline:
            raise TimeoutError("OfferClaw query deadline exhausted")
        from rag_gate import gated_query
        with model_call_scope(timeout_seconds=max(0.05, deadline - time.monotonic())) as usage:
            payload = gated_query(
                question, int(top_k), context=context, conversation_id=conversation_id,
            )
            data_version = "" if payload.get("mode") == "planning_error" else _data_version(payload)
        mode = str(payload.get("mode") or "")
        status = ("error" if mode == "planning_error" else
                  "partial" if mode in {"retrieval_error", "general_fallback"} else "ok")
        return QueryExecutionResult(payload, usage.to_dict(), data_version, trace_id, status)

    future = _query_runtime().submit(run, deadline=deadline)
    if future is None:
        return QueryExecutionResult(
            {**_timeout_payload(question), "answer": "当前查询繁忙，请稍后重试。",
             "mode": "query_busy"}, {}, "", trace_id, "partial",
        )
    try:
        result = future.result(timeout=max(0.0, deadline - time.monotonic()))
        if time.monotonic() >= deadline:
            raise FutureTimeout()
        return result
    except (FutureTimeout, TimeoutError):
        future.cancel()
        return QueryExecutionResult(_timeout_payload(question), {}, "", trace_id, "timeout")


def iter_query_events(question: str, top_k: int = 5, *, context: list[str] | None = None,
                      conversation_id: str = "",
                      timeout_seconds: float | None = None) -> Iterator[dict[str, Any]]:
    """Canonical streaming event source. Consumers own channel-specific persistence."""
    import inspect
    try:
        budget = _query_budget(timeout_seconds)
    except TimeoutError:
        yield from _timeout_events()
        return
    deadline = time.monotonic() + budget
    cancelled = threading.Event()
    events: Queue[dict[str, Any]] = Queue(maxsize=32)

    def produce() -> None:
        if time.monotonic() >= deadline:
            return
        from rag_gate import gated_query_stream
        parameters = inspect.signature(gated_query_stream).parameters
        kwargs: dict[str, Any] = {}
        if "context" in parameters:
            kwargs["context"] = context
        if "conversation_id" in parameters:
            kwargs["conversation_id"] = conversation_id
        with model_call_scope(timeout_seconds=max(0.05, deadline - time.monotonic())):
            for event in gated_query_stream(question, top_k, **kwargs):
                if cancelled.is_set() or time.monotonic() >= deadline:
                    return
                if event.get("type") == "meta":
                    event = {**event, "query_service_version": QUERY_SERVICE_VERSION}
                    if event.get("mode") != "planning_error":
                        event["data_version"] = _data_version(event)
                while not cancelled.is_set() and time.monotonic() < deadline:
                    try:
                        events.put(event, timeout=0.05)
                        break
                    except Full:
                        continue

    future = _query_runtime().submit(produce, deadline=deadline)
    if future is None:
        yield {"type": "error", "code": "query_busy",
               "error": "当前查询繁忙，请稍后重试。", "incomplete": True}
        return
    completed = False
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                yield from _timeout_events()
                return
            try:
                event = events.get(timeout=min(0.05, remaining))
            except Empty:
                if future.done():
                    future.result()
                    if not completed:
                        yield {"type": "error", "code": "query_incomplete",
                               "error": "本次查询未完成。", "incomplete": True}
                    return
                continue
            if time.monotonic() >= deadline:
                continue
            yield event
            if event.get("type") in {"done", "error"}:
                completed = True
                return
    finally:
        cancelled.set()
        future.cancel()


__all__ = [
    "DEFAULT_REPLY_CHARS", "QUERY_SERVICE_VERSION", "QueryExecutionResult",
    "execute_query", "iter_query_events", "query_runtime_status",
    "repository_fingerprint", "split_reply_parts", "warm_query_runtime",
]
