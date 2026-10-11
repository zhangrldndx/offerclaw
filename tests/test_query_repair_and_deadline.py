"""The top question box repairs internal plans once and has a bounded answer lifetime."""
from __future__ import annotations

import json
from threading import Event
import time
import types
import sys

import pytest

import query_service
from model_call_context import model_call_scope
from semantic_query_planner import plan_semantically


def _answer(route="product_help.guide"):
    return json.dumps({
        "decision": "answer", "interaction_kind": "query",
        "turn_relation": "standalone", "service_mode": "guide",
        "tasks": [{"task_id": "t1", "subquery": "如何记录投递",
                   "answer_routes": [route], "context_routes": [],
                   "filters": {}, "depends_on": []}],
        "capability_ids": ["application"], "clarification": "",
    }, ensure_ascii=False)


def _caller(outputs, seen):
    responses = iter(outputs)

    def invoke(messages, _max_tokens, _temperature, _model):
        seen.append(messages)
        return next(responses)

    return invoke


def test_unknown_route_is_repaired_once_with_original_question_and_contract():
    seen = []
    outcome = plan_semantically(
        "怎么记录新的投递？", caller=_caller([
            _answer("product_help.guid"), _answer(),
        ], seen), timeout_seconds=1,
    )
    assert outcome.plan is not None
    assert outcome.plan.tasks[0].answer_routes == ["product_help.guide"]
    assert outcome.meta.calls == 2 and outcome.meta.repair_used
    feedback = json.dumps(seen[1], ensure_ascii=False)
    assert "怎么记录新的投递？" in feedback
    assert "product_help.guid" in feedback
    assert "unknown_route" in feedback
    assert "product_help.guide" in feedback


def test_repair_still_invalid_stops_after_two_calls():
    seen = []
    outcome = plan_semantically(
        "怎么记录新的投递？", caller=_caller([
            _answer("product_help.guid"), _answer("product_help.guid"),
        ], seen), timeout_seconds=1,
    )
    assert outcome.plan is None
    assert outcome.meta.calls == len(seen) == 2
    assert "unknown_route:product_help.guid" in outcome.validation_errors


def test_format_repair_consumes_the_only_repair_chance():
    seen = []
    outcome = plan_semantically(
        "怎么记录新的投递？", caller=_caller([
            "not-json", _answer("product_help.guid"),
        ], seen), timeout_seconds=1,
    )
    assert outcome.plan is None
    assert outcome.meta.calls == len(seen) == 2
    assert outcome.meta.repair_used


@pytest.mark.parametrize("invalid", ["", "{}"])
def test_empty_or_missing_fields_use_the_same_repair(invalid):
    seen = []
    outcome = plan_semantically(
        "怎么记录投递？", caller=_caller([invalid, _answer()], seen),
        timeout_seconds=1,
    )
    assert outcome.plan is not None
    assert outcome.meta.calls == len(seen) == 2


def test_repair_gets_a_new_full_call_budget():
    seen = []
    responses = iter([_answer("product_help.guid"), _answer()])

    def slow(messages, *_args):
        seen.append(messages)
        time.sleep(0.08)
        return next(responses)

    started = time.monotonic()
    outcome = plan_semantically("怎么记录投递？", caller=slow, timeout_seconds=0.13)
    elapsed = time.monotonic() - started
    assert outcome.plan is not None
    assert outcome.meta.calls == len(seen) == 2
    assert elapsed > 0.13


def test_repair_does_not_reset_the_enclosing_query_deadline():
    release = Event()
    calls = 0

    def slow(_messages, *_args):
        nonlocal calls
        calls += 1
        if calls == 1:
            time.sleep(0.08)
            return _answer("product_help.guid")
        release.wait(0.5)
        return _answer()

    try:
        started = time.monotonic()
        with model_call_scope(timeout_seconds=0.13):
            outcome = plan_semantically("怎么记录投递？", caller=slow, timeout_seconds=0.3)
        assert outcome.plan is None
        assert outcome.meta.calls == 2
        assert time.monotonic() - started < 0.25
    finally:
        release.set()


@pytest.mark.parametrize(("bad_payload", "expected_error"), [
    (lambda: _answer("product_help.guid"), "unknown_route"),
    (lambda: json.dumps({**json.loads(_answer()), "service_mode": "explain"},
                        ensure_ascii=False), "operation_not_allowed_for_explain"),
    (lambda: json.dumps({**json.loads(_answer("application_state.list_current")),
                         "service_mode": "recall", "capability_ids": [], "tasks": [{
        **json.loads(_answer("application_state.list_current"))["tasks"][0],
        "depends_on": ["missing_task"],
    }]}, ensure_ascii=False), "invalid_dependency"),
])
def test_each_business_validation_error_uses_the_same_single_repair(
        bad_payload, expected_error):
    seen = []
    outcome = plan_semantically(
        "怎么记录投递？", caller=_caller([bad_payload(), _answer()], seen),
        timeout_seconds=1,
    )
    assert outcome.plan is not None
    assert outcome.meta.calls == len(seen) == 2
    assert expected_error in json.dumps(seen[1], ensure_ascii=False)


def test_final_query_plan_validation_can_use_the_same_repair(monkeypatch):
    import conversation_context
    import rag_query_plan

    monkeypatch.setenv("RAG_ROUTE_MAX_ROUTES", "1")
    monkeypatch.setattr(conversation_context, "resolve_conversation_context",
                        lambda *_args, **_kwargs: types.SimpleNamespace(
                            to_dict=lambda: {"status": "none"}))
    two = json.dumps({
        "decision": "answer", "interaction_kind": "query",
        "turn_relation": "standalone", "service_mode": "recall",
        "tasks": [{"task_id": "t1", "subquery": "我的画像与项目",
                   "answer_routes": ["profile_plan.get_profile", "project_memory.list_catalog"],
                   "context_routes": [], "filters": {}, "depends_on": []}],
        "capability_ids": [], "clarification": "",
    }, ensure_ascii=False)
    one = json.dumps({**json.loads(two), "tasks": [{
        **json.loads(two)["tasks"][0], "answer_routes": ["profile_plan.get_profile"],
    }]}, ensure_ascii=False)
    seen = []

    def planner(prompt):
        seen.append(prompt)
        return two if len(seen) == 1 else one

    plan = rag_query_plan.plan_query("我的画像是什么？", llm_call=planner)
    assert plan.decision == "answer"
    assert plan.confidence_factors["llm_calls"] == len(seen) == 2
    assert "too_many_routes" in seen[1]


def test_valid_clarification_is_not_repaired():
    clarification = json.dumps({
        "decision": "clarify", "interaction_kind": "query",
        "turn_relation": "standalone", "service_mode": "recall",
        "tasks": [], "capability_ids": [],
        "clarification": "请说明是哪一家公司的投递。",
    }, ensure_ascii=False)
    seen = []
    outcome = plan_semantically(
        "那条投递怎么样？", caller=_caller([clarification], seen), timeout_seconds=1,
    )
    assert outcome.plan is not None and outcome.plan.decision == "clarify"
    assert outcome.meta.calls == len(seen) == 1


def test_internal_planning_failure_is_not_user_clarification(monkeypatch):
    import conversation_context
    import rag_query_plan

    monkeypatch.setattr(conversation_context, "resolve_conversation_context",
                        lambda *_args, **_kwargs: types.SimpleNamespace(
                            to_dict=lambda: {"status": "none"}))
    plan = rag_query_plan.plan_query(
        "怎么记录投递？", llm_call=lambda _prompt: _answer("product_help.guid"),
    )
    assert plan.decision == "error"
    assert plan.routes == []
    assert "内部" in plan.clarification
    assert "请说明主要想了解" not in plan.clarification


def test_planning_error_stream_does_not_read_a_source(monkeypatch):
    import rag_gate
    import rag_multi_source
    import rag_query_plan

    plan = rag_query_plan._semantic_failure_fallback(
        "怎么记录投递？", rag_query_plan._semantic_base_plan("怎么记录投递？"),
        semantic_ranker=None, reason="unknown_route:product_help.guid",
    )
    monkeypatch.setattr(rag_query_plan, "plan_query", lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(rag_multi_source, "execute_plan", lambda *_args, **_kwargs:
                        (_ for _ in ()).throw(AssertionError("no read before valid plan")))
    events = list(rag_gate.gated_query_stream("怎么记录投递？"))
    assert next(ev for ev in events if ev["type"] == "meta")["mode"] == "planning_error"
    assert events[-1]["type"] == "error"
    assert not any(ev["type"] == "done" for ev in events)
    sync = rag_gate.gated_query("怎么记录投递？")
    assert sync["mode"] == "planning_error"
    assert sync["answer_action"] == "abstain"
    assert sync["sources"] == []


def test_sync_query_times_out_without_using_late_answer(monkeypatch):
    release = Event()
    entered = Event()

    def blocked(_question, _top_k, **_kwargs):
        entered.set()
        release.wait(0.5)
        return {"answer": "迟到的成功回答", "mode": "multi_source", "sources": ["secret"]}

    monkeypatch.setitem(sys.modules, "rag_gate", types.SimpleNamespace(gated_query=blocked))
    try:
        started = time.monotonic()
        result = query_service.execute_query("查一下", timeout_seconds=0.06)
        assert entered.is_set()
        assert time.monotonic() - started < 0.3
        assert result.status == "timeout"
        assert result.payload["mode"] == "query_timeout"
        assert result.payload["sources"] == []
        assert "超时" in result.answer
    finally:
        release.set()


def test_expired_outer_scope_stops_before_starting_a_query(monkeypatch):
    monkeypatch.setitem(sys.modules, "rag_gate", types.SimpleNamespace(
        gated_query=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("expired query must not run"))))
    with model_call_scope(timeout_seconds=1) as usage:
        usage.deadline = time.monotonic() - 1
        result = query_service.execute_query("查一下", timeout_seconds=1)
    assert result.status == "timeout"
    assert result.payload["mode"] == "query_timeout"


def test_invalid_plan_does_not_read_data_version(monkeypatch):
    def forbidden(_payload):
        raise AssertionError("invalid plan must not read data version")

    monkeypatch.setattr(query_service, "_data_version", forbidden)
    monkeypatch.setitem(sys.modules, "rag_gate", types.SimpleNamespace(
        gated_query=lambda *_args, **_kwargs: {
            "mode": "planning_error", "answer": "内部规划失败", "sources": [],
        },
        gated_query_stream=lambda *_args, **_kwargs: iter([
            {"type": "meta", "mode": "planning_error", "sources": []},
            {"type": "error", "code": "planning_error", "error": "内部规划失败"},
        ]),
    ))
    result = query_service.execute_query("查一下", timeout_seconds=1)
    assert result.status == "error"
    assert result.data_version == ""
    events = list(query_service.iter_query_events("查一下", timeout_seconds=1))
    assert [event["type"] for event in events] == ["meta", "error"]
    assert "data_version" not in events[0]


def test_stream_timeout_keeps_partial_content_and_rejects_late_events(monkeypatch):
    release = Event()

    def blocked(_question, _top_k, **_kwargs):
        yield {"type": "meta", "mode": "personal_grounded", "sources": []}
        yield {"type": "delta", "text": "已收到的部分内容"}
        release.wait(0.5)
        yield {"type": "delta", "text": "迟到内容"}
        yield {"type": "done"}

    monkeypatch.setitem(sys.modules, "rag_gate", types.SimpleNamespace(gated_query_stream=blocked))
    monkeypatch.setattr(query_service, "_data_version", lambda _event: "test-version")
    try:
        events = list(query_service.iter_query_events("查一下", timeout_seconds=0.06))
        assert [ev["text"] for ev in events if ev["type"] == "delta"] == ["已收到的部分内容"]
        assert events[-1]["type"] == "error"
        assert events[-1]["code"] == "query_timeout"
        assert events[-1]["incomplete"] is True
        assert not any(ev["type"] == "done" for ev in events)
    finally:
        release.set()


def test_stream_timeout_during_planning_reports_no_successful_read(monkeypatch):
    release = Event()

    def blocked(_question, _top_k, **_kwargs):
        release.wait(0.5)
        yield {"type": "meta", "mode": "personal_grounded", "sources": ["late"]}
        yield {"type": "done"}

    monkeypatch.setitem(sys.modules, "rag_gate", types.SimpleNamespace(gated_query_stream=blocked))
    try:
        events = list(query_service.iter_query_events("查一下", timeout_seconds=0.06))
        assert [ev["type"] for ev in events] == ["meta", "error"]
        assert events[0]["mode"] == "query_timeout"
        assert events[0]["sources"] == []
    finally:
        release.set()


def test_query_worker_capacity_remains_bounded_after_timeout(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("OFFERCLAW_QUERY_WORKERS", "1")
    monkeypatch.setenv("OFFERCLAW_QUERY_QUEUE", "0")
    runtime = query_service._BoundedQueryRuntime()
    monkeypatch.setattr(query_service, "_QUERY_RUNTIME", runtime)
    release = Event()
    entered = Event()

    def blocked(_question, _top_k, **_kwargs):
        entered.set()
        release.wait(0.5)
        return {"answer": "late", "mode": "multi_source", "sources": []}

    monkeypatch.setitem(sys.modules, "rag_gate", types.SimpleNamespace(gated_query=blocked))
    try:
        with ThreadPoolExecutor(max_workers=1) as caller_pool:
            first = caller_pool.submit(query_service.execute_query, "第一个", timeout_seconds=0.06)
            assert entered.wait(0.2)
            second = query_service.execute_query("第二个", timeout_seconds=0.06)
            assert second.payload["mode"] == "query_busy"
            assert first.result().status == "timeout"
    finally:
        release.set()
        runtime.executor.shutdown(wait=True, cancel_futures=True)


def test_empty_successful_stream_is_not_a_timeout(monkeypatch):
    def empty(_question, _top_k, **_kwargs):
        yield {"type": "meta", "mode": "personal_grounded", "sources": []}
        yield {"type": "delta", "text": "没有找到记录。"}
        yield {"type": "done"}

    monkeypatch.setitem(sys.modules, "rag_gate", types.SimpleNamespace(gated_query_stream=empty))
    monkeypatch.setattr(query_service, "_data_version", lambda _event: "test-version")
    events = list(query_service.iter_query_events("查一下", timeout_seconds=1))
    assert events[-1]["type"] == "done"
    assert events[0]["mode"] == "personal_grounded"
    assert events[0]["sources"] == []


def test_default_query_timeout_is_configurable(monkeypatch):
    monkeypatch.setenv("OFFERCLAW_QUERY_TIMEOUT_SECONDS", "0.2")
    assert 0.15 <= query_service._query_budget(None) <= 0.2
    assert 0.05 <= query_service._query_budget(0.05) < 0.1


def test_api_stream_forwards_timeout_error_without_done(monkeypatch):
    from fastapi.testclient import TestClient
    import rag_api
    import rag_gate

    recorded = []
    monkeypatch.setattr(rag_api, "_record_conversation",
                        lambda role, text, status, **_kwargs: recorded.append((role, text, status)))
    monkeypatch.setattr(query_service, "_data_version", lambda _event: "test-version")

    def timed_out(_question, _top_k, **_kwargs):
        yield {"type": "meta", "mode": "query_timeout", "sources": [], "in_kb": False}
        yield {"type": "delta", "text": "部分内容"}
        yield {"type": "error", "code": "query_timeout", "incomplete": True,
               "error": "本次查询超时，回答未完成。"}

    monkeypatch.setattr(rag_gate, "gated_query_stream", timed_out)
    response = TestClient(rag_api.app).post("/api/stream", json={"query": "查一下"})
    events = [json.loads(line[6:]) for line in response.text.splitlines()
              if line.startswith("data: ")]
    assert [ev["type"] for ev in events] == ["meta", "delta", "error"]
    assert events[-1]["code"] == "query_timeout"
    assert ("assistant", "部分内容", "failed") in recorded


def test_api_stream_enforces_the_query_deadline_while_retrieval_blocks(monkeypatch):
    from fastapi.testclient import TestClient
    import rag_api
    import rag_gate

    release = Event()
    monkeypatch.setenv("OFFERCLAW_QUERY_TIMEOUT_SECONDS", "0.06")
    monkeypatch.setattr(rag_api, "_record_conversation", lambda *_args, **_kwargs: None)

    def blocked(_question, _top_k, **_kwargs):
        yield {"type": "stage", "stage": "planning", "status": "active",
               "label": "正在规划"}
        release.wait(0.5)
        yield {"type": "meta", "mode": "personal_grounded", "sources": ["late"]}
        yield {"type": "done"}

    monkeypatch.setattr(rag_gate, "gated_query_stream", blocked)
    try:
        started = time.monotonic()
        response = TestClient(rag_api.app).post("/api/stream", json={"query": "查一下"})
        assert time.monotonic() - started < 0.3
        events = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ")]
        assert events[-2]["mode"] == "query_timeout"
        assert events[-1]["code"] == "query_timeout"
        assert not any(ev["type"] == "done" for ev in events)
        assert not any("late" in ev.get("sources", []) for ev in events)
    finally:
        release.set()


def test_sync_api_timeout_is_not_saved_as_a_successful_turn(monkeypatch):
    from fastapi.testclient import TestClient
    import conversation_context
    import rag_api

    recorded = []
    monkeypatch.setattr(rag_api, "_record_conversation",
                        lambda role, text, status, **_kwargs: recorded.append((role, status)))
    monkeypatch.setattr(conversation_context, "record_successful_turn",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(
                            AssertionError("timeout must not become successful context")))
    monkeypatch.setattr(query_service, "execute_query", lambda *_args, **_kwargs:
                        query_service.QueryExecutionResult(
                            query_service._timeout_payload("查一下"), {}, "", "test-trace", "timeout"))
    response = TestClient(rag_api.app).post("/api/query", json={"query": "查一下"})
    assert response.status_code == 200
    assert response.json()["mode"] == "query_timeout"
    assert response.json()["status"] == "timeout"
    assert ("assistant", "failed") in recorded
    assert ("assistant", "completed") not in recorded


def test_timeout_wechat_result_has_no_real_data_footer():
    result = query_service.QueryExecutionResult(
        query_service._timeout_payload("查一下"), {}, "", "test-trace", "timeout",
    )
    response = result.wechat_dict()
    assert response["status"] == "timeout"
    assert "本次查询超时" in response["answer"]
    assert "Windows OfferClaw 真实数据" not in response["answer"]
