# -*- coding: utf-8 -*-
"""2026-10-11 一轮代码审计（面试准备时对照 Agent 知识点逐题复核）发现的问题修复回归。

每个测试对应一条当时核实过的缺陷：否定句偏好反转、派生记忆被复活、ReAct / MCP 参数
不是对象时 500、熔断器半开卡死、SOP 生命周期被重置、执行容量 key 不匹配、trace_id 路径
穿越、话题词垃圾、重试参数被环境变量反向覆盖、工具层参数校验 / 结果投影等。
"""
from __future__ import annotations

import json
import os
import sys
import time

import pytest
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import memory_layers as ml  # noqa: E402
from memory_store import MemoryStore  # noqa: E402


def _user_message(epi, text, message_id):
    return epi.append({"kind": "conversation_message", "role": "user", "content": text,
                       "state": "sent", "message_id": message_id,
                       "actor": "user", "source": "top_chat"})


def _preferences(sem):
    return [row for row in sem.store.list_semantic(include_inactive=True)
            if row["memory_key"].startswith("explicit_preference:")]


# ---------- 记忆：偏好极性 ----------

@pytest.mark.parametrize("text, polarity, topic", [
    ("我不希望去外包", "negative", "去外包"),
    ("我不偏好大厂", "negative", "大厂"),
    ("我不再长期关注嵌入式", "negative", "嵌入式"),
    ("我不考虑远程岗位。", "negative", "远程岗位"),
    ("我希望去北京", "positive", "去北京"),
    ("我排除外包公司", "negative", "外包公司"),
])
def test_negated_preferences_are_stored_with_negative_polarity(tmp_path, text, polarity, topic):
    epi, sem = ml.EpisodicMemory(str(tmp_path)), ml.SemanticMemory(str(tmp_path))
    _user_message(epi, text, "m1")
    ml.distill_to_semantic(epi, sem)
    rows = _preferences(sem)
    assert len(rows) == 1
    assert rows[0]["value"]["polarity"] == polarity
    assert rows[0]["value"]["topic"] == topic


def test_requests_to_the_assistant_are_not_preferences(tmp_path):
    epi, sem = ml.EpisodicMemory(str(tmp_path)), ml.SemanticMemory(str(tmp_path))
    _user_message(epi, "我希望你帮我改一下简历", "m1")
    _user_message(epi, "希望能帮我看看这段 JD", "m2")
    ml.distill_to_semantic(epi, sem)
    assert _preferences(sem) == []


# ---------- 记忆：删除后不复活 ----------

def test_deleted_semantic_memory_is_not_resurrected_by_distillation(tmp_path):
    epi, sem = ml.EpisodicMemory(str(tmp_path)), ml.SemanticMemory(str(tmp_path))
    _user_message(epi, "我不考虑远程岗位。", "m1")
    ml.distill_to_semantic(epi, sem)
    row = _preferences(sem)[0]
    assert sem.store.delete_object("semantic", row["memory_id"], "user request")
    ml.distill_to_semantic(epi, sem)
    again = sem.store.get_semantic(row["memory_key"], target_context_id=row["target_context_id"])
    assert again["memory_id"] == row["memory_id"] and again["lifecycle"] == "deleted"
    assert again["value"] == {}          # 删除时已物理清空正文
    assert [r for r in sem.store.list_semantic(include_inactive=True)
            if r["memory_id"] == row["memory_id"]] == []


def test_explicit_set_can_revive_a_deleted_key(tmp_path):
    sem = ml.SemanticMemory(str(tmp_path))
    sem.set("pref:x", {"polarity": "positive"})
    memory_id = sem.store.get_semantic("pref:x")["memory_id"]
    assert sem.store.delete_object("semantic", memory_id, "test")
    sem.store.upsert_semantic("pref:x", {"polarity": "negative"})      # 自动写入：仍 deleted
    assert sem.store.get_semantic("pref:x")["lifecycle"] == "deleted"
    sem.set("pref:x", {"polarity": "negative"})                        # 显式写入：复活
    assert sem.store.get_semantic("pref:x")["lifecycle"] == "active"


def test_deleting_an_event_scrubs_its_payload(tmp_path):
    epi = ml.EpisodicMemory(str(tmp_path))
    event = _user_message(epi, "我的手机号 13800000000 别记", "m1")
    assert epi.store.delete_object("event", event["event_id"], "forget me")
    raw = epi.store.get_event(event["event_id"], include_deleted=True)
    assert raw is not None and raw.get("scrubbed") is True
    assert "13800000000" not in json.dumps(raw, ensure_ascii=False)


# ---------- 记忆：SOP 生命周期与真实结果 ----------

def test_sop_redistillation_keeps_manual_lifecycle(tmp_path):
    proc = ml.ProceduralMemory(str(tmp_path))
    proc.add("apply_direction:Agent", body="b", trigger={"direction": "Agent"}, lifecycle="active")
    proc.add("apply_direction:Agent", body="b2", trigger={"direction": "Agent"})   # 再次蒸馏
    assert proc.get("apply_direction:Agent")["lifecycle"] == "active"
    sop_id = proc.get("apply_direction:Agent")["sop_id"]
    assert proc.store.delete_object("sop", sop_id, "test")
    proc.add("apply_direction:Agent", body="b3", trigger={"direction": "Agent"})
    assert proc.get("apply_direction:Agent") is None     # deleted 不会被重建成 candidate


def test_application_outcome_feeds_sop_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("OFFERCLAW_MEMORY_DIR", str(tmp_path))
    import application_jd_store
    monkeypatch.setattr(application_jd_store, "load_match_snapshot",
                        lambda jd_id, jd_version_id, match_id="": {"direction": "Agent"})
    proc = ml.ProceduralMemory(str(tmp_path))
    proc.add("apply_direction:Agent", body="b", trigger={"direction": "Agent"})
    for status, code, previous in (("面试中", "interviewing", "已投递"), ("已拒绝", "rejected", "面试中")):
        ml.record_business_event(
            "application_changed",
            {"application_id": "app_1", "status": status, "status_code": code,
             "company": "c", "position": "p", "jd_id": "jd_1", "jd_version_id": "jdv_1",
             "previous": {"status": previous}},
            actor="user", source="applications_store", entity_type="application",
            entity_id="app_1", business_date="2026-10-11",
        )
    sop = proc.store.get_sop("apply_direction:Agent")
    assert sop["success_weight"] == 1 and sop["failure_weight"] == 1


# ---------- 记忆：话题词、执行容量 ----------

def test_topic_tokens_use_word_segmentation():
    tokens = ml._topic_tokens("我最近经常关注 LangGraph 调试")
    assert "langgraph" in tokens and "调试" in tokens
    assert not any(len(token) > 4 for token in tokens if token.isascii() is False)
    assert "我最近经常关注" not in tokens


def test_plan_capacity_reads_observed_execution_capacity():
    import career_multi_agent as agents
    profile = {"工作日每日可投入小时": "4", "周末每日可投入小时": "6"}
    memory = {"semantic": [{"memory_key": "execution:observed_capacity",
                            "value": {"observed_days": 5, "median_minutes": 90, "completion_rate": 0.6}}]}
    assert agents._plan_capacity(profile, memory) == {"weekday": 1.5, "weekend": 6.0}
    too_few = {"semantic": [{"memory_key": "execution:observed_capacity",
                             "value": {"observed_days": 2, "median_minutes": 90}}]}
    assert agents._plan_capacity(profile, too_few)["weekday"] == 4.0


# ---------- MCP ----------

def test_mcp_positional_params_and_responses_do_not_500():
    from mcp_server import INVALID_PARAMS, handle_mcp_message
    status, payload = handle_mcp_message(
        b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":["list_applications"]}')
    assert status == 200 and payload["error"]["code"] == INVALID_PARAMS
    status, payload = handle_mcp_message(b'{"jsonrpc":"2.0","id":7,"result":{}}')
    assert status == 202 and payload is None


def test_mcp_tools_list_carries_annotations_and_default_is_latest_version():
    from mcp_server import DEFAULT_PROTOCOL_VERSION, handle_mcp_message
    assert DEFAULT_PROTOCOL_VERSION == "2025-06-18"
    _status, payload = handle_mcp_message(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}')
    tools = {tool["name"]: tool for tool in payload["result"]["tools"]}
    assert tools["list_applications"]["annotations"]["readOnlyHint"] is True
    assert tools["today_advice"]["annotations"]["readOnlyHint"] is False


# ---------- 熔断器 ----------

def test_half_open_probe_slot_is_released_when_provider_is_not_reached(monkeypatch):
    import structured_llm as sl
    monkeypatch.setenv("STRUCTURED_LLM_CIRCUIT_OPEN_SECONDS", "30")
    breaker = sl._CircuitBreaker()
    breaker._open_until = time.monotonic() - 0.01          # 刚过熔断期 → 半开
    allowed, state = breaker.allow()
    assert (allowed, state) == (True, "half_open")
    assert breaker.allow() == (False, "half_open")           # 探测进行中，其他请求拒绝
    breaker.record(None, state)                              # 没碰到 provider：只释放探测槽位
    assert breaker.allow() == (True, "half_open")            # 之前这里会永远返回 False


def test_lane_queue_timeout_in_half_open_does_not_wedge_breaker(monkeypatch):
    import structured_llm as sl
    monkeypatch.setenv("STRUCTURED_LLM_CIRCUIT_OPEN_SECONDS", "30")
    breaker = sl._CircuitBreaker()
    breaker._open_until = time.monotonic() - 0.01
    lane = sl._BoundedLane("t", workers=1, queued=0)
    assert lane.capacity.acquire(timeout=0)                  # 占满容量 → 下一次只能排队超时
    try:
        result = lane.run(lambda: "x", deadline=time.monotonic() + 1, queue_timeout=0.01,
                          breaker=breaker)
        assert result.status == "queue_timeout"
        assert breaker.allow() == (True, "half_open")
    finally:
        lane.capacity.release()
        lane.shutdown()


# ---------- 网关重试参数 ----------

def test_explicit_max_retries_wins_over_environment(monkeypatch):
    from day1_api_starter import chat_completion
    monkeypatch.setenv("LLM_MAX_RETRIES", "4")
    monkeypatch.setattr("time.sleep", lambda *_: None)
    calls = []

    def fake_post(*_a, **_k):
        calls.append(1)
        raise requests.exceptions.ConnectionError("down")

    monkeypatch.setattr("day1_api_starter.requests.post", fake_post)
    with pytest.raises(requests.exceptions.ConnectionError):
        chat_completion("http://x/chat/completions", {}, {"model": "m"}, timeout=1, max_retries=1)
    assert len(calls) == 1
    calls.clear()
    with pytest.raises(requests.exceptions.ConnectionError):
        chat_completion("http://x/chat/completions", {}, {"model": "m"}, timeout=1)
    assert len(calls) == 4


# ---------- 工具层 ----------

def test_tool_validates_arguments_before_calling():
    from tools_registry import REGISTRY, Tool
    out = REGISTRY.get("list_applications").call(limit="5")
    assert out["error"] == "invalid_arguments" and "limit" in out["detail"]
    out = REGISTRY.get("list_applications").call(limit=0)
    assert out["error"] == "invalid_arguments"

    def broken(text: str):
        return len(text) + None          # 工具内部的 TypeError

    tool = Tool("broken", "x", {"type": "object", "properties": {"text": {"type": "string"}},
                                "required": ["text"]}, broken)
    out = tool.call(text="a")
    assert out["error"].startswith("tool_internal_error")


def test_tool_timeout_env_is_tolerant_and_pool_is_shared(monkeypatch):
    import tools_registry
    monkeypatch.setenv("TOOL_TIMEOUT", "not-a-number")
    assert tools_registry._tool_timeout(None) == 30.0
    pool_a, _ = tools_registry._tool_pool()
    pool_b, _ = tools_registry._tool_pool()
    assert pool_a is pool_b


def test_extract_jd_tool_projects_analysis_instead_of_dumping_it():
    from tools_registry import REGISTRY
    out = REGISTRY.get("extract_jd").call(
        raw="岗位名称：AI 应用开发实习生\n公司：示例\n工作地点：上海\n技术要求：Python / LangGraph / RAG\n")
    assert "jd_analysis" not in out
    assert "analysis_summary" in out and "keywords" in out["analysis_summary"]


# ---------- ReAct 循环（假模型，不触网）----------

def _assistant(content=None, calls=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"message": message}]}


def _call(name, arguments, call_id="c1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


@pytest.fixture()
def react_env(monkeypatch):
    import day1_api_starter
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ZHIPU_API_KEY", "")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    captured = {"payloads": []}

    def install(responses):
        it = iter(responses)

        def fake(url, headers, payload, *, timeout, max_retries=None, stream=False):
            captured["payloads"].append(payload)
            item = next(it)
            if isinstance(item, Exception):
                raise item
            return item

        monkeypatch.setattr(day1_api_starter, "chat_completion", fake)
        return captured
    return install


def test_react_non_object_arguments_become_an_observation(react_env):
    from react_agent import run
    captured = react_env([
        _assistant(calls=[_call("list_applications", "[]")]),
        _assistant(content="已列出"),
    ])
    out = run("列投递", mode="llm")
    assert out["stop_reason"] == "final" and out["answer"] == "已列出"
    assert "invalid_arguments:list_applications" in out["errors"]
    tool_messages = [m for m in captured["payloads"][1]["messages"] if m.get("role") == "tool"]
    assert len(tool_messages) == 1 and "invalid_arguments" in tool_messages[0]["content"]


def test_react_repeated_action_stops_and_summarises(react_env):
    from react_agent import run
    same = _assistant(calls=[_call("list_applications", '{"limit": 2}')])
    captured = react_env([same, same, same, _assistant(content="总结")])
    out = run("列投递", mode="llm", max_steps=5)
    assert out["stop_reason"] == "repeated_action"
    assert len(out["tool_calls"]) == 1                      # 第 2、3 次没有真的执行
    assert out["answer"] == "总结" and out["summary_call"] is True
    assert captured["payloads"][-1]["tool_choice"] == "none"


def test_react_llm_error_is_not_leaked_and_does_not_degrade(react_env):
    from react_agent import run
    error = requests.exceptions.HTTPError("http://internal-host/secret")
    error.response = type("R", (), {"status_code": 502})()
    react_env([error])
    out = run("今天该做什么？", mode="llm")
    assert out["mode"] == "llm" and out["stop_reason"] == "llm_error"
    assert out["errors"] == ["llm_call_failed:HTTPError:502"]
    assert "internal-host" not in json.dumps(out, ensure_ascii=False)


def test_react_max_steps_marks_cutoff_and_counts_rounds(react_env):
    from react_agent import run
    captured = react_env([
        _assistant(calls=[_call("list_applications", '{"limit": 1}')]),
        _assistant(calls=[_call("list_applications", '{"limit": 3}', "c2")]),
        _assistant(content="进度说明"),
    ])
    out = run("列投递", mode="llm", max_steps=2)
    assert out["stop_reason"] == "max_steps" and out["steps"] == 2
    assert "max_steps_reached" in out["errors"] and out["answer"] == "进度说明"
    assert captured["payloads"][-1]["tool_choice"] == "none"


def test_react_empty_answer_is_not_success(react_env):
    from react_agent import run
    react_env([_assistant(content=""), _assistant(content="补充")])
    out = run("hi", mode="llm")
    assert out["stop_reason"] == "empty_answer" and out["answer"] == "补充"


def test_react_unknown_tool_and_consecutive_failures_stop(react_env):
    from react_agent import run
    react_env([
        _assistant(calls=[_call("no_such_tool", "{}"), _call("no_such_tool", "{}", "c2")]),
        _assistant(content="说明"),
    ])
    out = run("x", mode="llm", max_steps=3)
    assert out["stop_reason"] == "tool_failures"
    assert out["errors"].count("unknown_tool:no_such_tool") == 2


# ---------- 轨迹接口 ----------

def test_trace_id_outside_whitelist_is_not_found():
    from observability import read_trace
    for bad in ("../secrets", "a/b", "a\\b", "x%2F..%2Fy", ""):
        with pytest.raises(FileNotFoundError):
            read_trace(bad)


# ---------- 预览 / 提交的匹配口径 ----------

def test_preview_match_payload_reports_matching_mode(monkeypatch):
    import application_jd_store as store
    monkeypatch.delenv("MATCH_SEMANTIC_PREVIEW", raising=False)
    payload = store._match_payload("岗位名称：AI 应用工程师\n技术要求：Python / RAG / LangGraph\n", "AI 应用工程师")
    assert payload["matching_mode"] == "deterministic" and payload["semantic_status"] == "not_requested"
    monkeypatch.setenv("MATCH_SEMANTIC_PREVIEW", "1")
    import semantic_matcher

    class _Fake:
        status = "completed"

        def model_dump(self, mode="json"):
            return {"status": "completed", "alignments": []}

    monkeypatch.setattr(semantic_matcher, "align_requirements", lambda *a, **k: _Fake())
    payload = store._match_payload("岗位名称：AI 应用工程师\n技术要求：Python / RAG / LangGraph\n", "AI 应用工程师")
    assert payload["matching_mode"] == "semantic"


# ---------- 微信只读记忆视图 ----------

def test_wechat_memory_view_reads_but_never_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("OFFERCLAW_MEMORY_DIR", str(tmp_path))
    from wechat_data_bridge import _ReadOnlySemanticMemory
    ml.SemanticMemory(str(tmp_path)).set("last_advice", {"signature": "s", "repeat_count": 2})
    view = _ReadOnlySemanticMemory()
    assert view.get("last_advice", {}) == {"signature": "s", "repeat_count": 2}
    view.set("last_advice", {"signature": "changed"})
    assert ml.SemanticMemory(str(tmp_path)).get("last_advice")["signature"] == "s"


# ---------- 上下文预算估算 ----------

def test_token_estimate_distinguishes_cjk_from_latin():
    from context_budget import estimate_tokens
    assert estimate_tokens("中文十个字符中文十个") == 10
    assert estimate_tokens("a" * 30) == 10
