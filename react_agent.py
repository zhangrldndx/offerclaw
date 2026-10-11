# -*- coding: utf-8 -*-
"""react_agent.py — OfferClaw 极简 ReAct Agent（V4 §3）

让上层调用方用一句自然语言驱动 `tools_registry.REGISTRY` 里的 tool。

两种模式：
1. ``mode='deterministic'``（默认）：纯关键词路由——把用户消息按规则匹配到
   单个 tool，**不调 LLM**。这让 CI、doctor、单测无 KEY 也能跑通整条调用链，
   也用作 LLM 模式的 fallback。
2. ``mode='llm'``：把 ``REGISTRY.to_openai_schemas()`` 喂给 ``day1_api_starter.get_llm_config()``
   指向的 OpenAI 兼容模型（默认本机代理 + gpt-5.6-terra，可在 .env 切换），
   走 function calling，最多 ``max_steps`` 轮工具循环，整条循环有总墙钟预算。

返回结构（统一）：
    {
        "answer": str,           # 最终给用户的话
        "tool_calls": [          # 调用过的工具列表
            {"name": "match_jd", "args": {...}, "result": {...}},
            ...
        ],
        "mode": "deterministic" | "llm",
        "steps": int,            # 模型调用轮数（工具次数看 tool_calls 长度）
        "errors": [str, ...],
        "stop_reason": str,      # final / empty_answer / max_steps / deadline / ctx_budget /
                                 # repeated_action / tool_failures / llm_error / no_api_key
    }
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from tools_registry import REGISTRY, ToolRegistry


# =====================================================
# Deterministic router（无 LLM）
# =====================================================

# 关键词 → tool 名称（顺序敏感：先匹配 specific 再 fallback）
_ROUTING_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(投递记录|投了哪些|applications|investments)", re.I), "list_applications"),
    (re.compile(r"(今天.*做|today|今日建议)", re.I), "today_advice"),
    (re.compile(r"(完整跑|career[\s_]?flow|端到端|8\s*节点)", re.I), "career_flow"),
    (re.compile(r"(抽取|提取|结构化).*jd", re.I), "extract_jd"),
    (re.compile(r"(简历|resume|骨架)", re.I), "resume_skeleton"),
    (re.compile(r"(匹配|match|结论|缺口|gap)", re.I), "match_jd"),
]


def _heuristic_pick_tool(msg: str) -> str | None:
    for pat, name in _ROUTING_RULES:
        if pat.search(msg):
            return name
    return None


def _extract_jd_from_message(msg: str) -> str:
    """如果消息里夹带了 JD，把它挑出来。
    粗略规则：长度 ≥ 30 的连续段，或带"岗位/职位/技术要求"标识。"""
    if any(k in msg for k in ("岗位名称", "职位名称", "技术要求", "工作地点")):
        return msg
    return msg if len(msg) >= 30 else ""


def _deterministic_step(msg: str, registry: ToolRegistry) -> dict:
    """单步路由：挑一个 tool 调一次。返回与 LLM mode 同构的输出。"""
    tool_name = _heuristic_pick_tool(msg)
    tool_calls: list[dict] = []
    errors: list[str] = []

    if not tool_name:
        return {
            "answer": "（deterministic mode）未识别出意图。"
                      "可问：匹配 / 简历 / 今日建议 / 投递记录 / 抽取 JD / 完整流程。",
            "tool_calls": [],
            "mode": "deterministic",
            "steps": 0,
            "errors": ["no_route_matched"],
        }

    # 组装参数
    args: dict[str, Any] = {}
    if tool_name in ("match_jd", "resume_skeleton", "career_flow"):
        jd = _extract_jd_from_message(msg)
        if not jd:
            return {
                "answer": f"识别到工具 {tool_name}，但消息里未发现可识别的 JD 文本。",
                "tool_calls": [],
                "mode": "deterministic",
                "steps": 0,
                "errors": ["no_jd_in_message"],
            }
        args["jd_text"] = jd
    elif tool_name == "extract_jd":
        args["raw"] = msg

    tool = registry.get(tool_name)
    result = tool.call(**args)
    tool_calls.append({"name": tool_name, "args": args, "result": result})

    answer = _summarize_result(tool_name, result)
    if "error" in result:
        errors.append(f"{tool_name}: {result['error']}")

    return {
        "answer": answer,
        "tool_calls": tool_calls,
        "mode": "deterministic",
        "steps": 1,
        "errors": errors,
    }


def _summarize_result(tool_name: str, result: dict) -> str:
    """把工具结果压成给用户的一句话。"""
    if "error" in result:
        return f"工具 {tool_name} 执行失败：{result['error']}"

    if tool_name == "match_jd":
        return (f"匹配结论：**{result.get('status')}**（方向={result.get('direction')}）"
                f"，共 {result.get('gap_count', 0)} 项缺口。")
    if tool_name == "today_advice":
        return f"今日建议：{result.get('headline', '')}"
    if tool_name == "list_applications":
        return f"applications.md 共 {result.get('total', 0)} 条真实投递记录。"
    if tool_name == "extract_jd":
        return (f"抽取出：公司={result.get('company') or '未识别'}，"
                f"岗位={result.get('title') or '未识别'}，"
                f"地点={result.get('location') or '未识别'}，"
                f"技能命中 {len(result.get('skills_detected', []))} 项。")
    if tool_name == "resume_skeleton":
        return (f"简历骨架已生成，命中 {len(result.get('keywords_hit', []))} 个关键词，"
                f"其中需要强调：{result.get('must_emphasize', [])[:3]}。")
    if tool_name == "career_flow":
        return (f"CareerFlow 跑完：结论={result.get('status')} · "
                f"路径={result.get('route_taken')} · "
                f"决策={result.get('application_decision')}。")
    return json.dumps(result, ensure_ascii=False)[:200]


# =====================================================
# LLM mode（OpenAI 兼容 function calling）
# =====================================================

_SYSTEM_PROMPT = """你是 OfferClaw 的求职作战助手。
你被允许调用下面的 tools 来回答用户问题。
原则：
1. 工具就是你能"做事"的全部方式，不要凭空编造结果。
2. 选 tool 后必须真的调一次，不要只描述意图。
3. 任何一个 tool 调完就给用户一句结论；不需要堆叠多步。"""


# ── [L5] 内循环 token 预算 + 工具结果智能截断 ──────────────────
# 动机：单轮 ReAct 在 messages 上无界累积、工具结果硬截 2000——名义 max_steps 越高越易在第 N 轮
# LLM 调用时才爆窗（已浪费），且硬尾截会把结构化关键字段（如 error）切掉。这里加预算预检 + 智能截断。
import os as _os
import time as _time

REACT_MAX_CTX_CHARS = int(_os.environ.get("REACT_MAX_CTX_CHARS", "24000"))
REACT_TOOL_RESULT_LIMIT = int(_os.environ.get("REACT_TOOL_RESULT_LIMIT", "2000"))
# 2026-10-11：整条 ReAct 循环的总墙钟预算（模型调用 + 工具 + 收尾总结共用）。
REACT_TOTAL_SECONDS = float(_os.environ.get("REACT_TOTAL_SECONDS", "90") or 90)
# 连续多少次工具失败就停止（参数错误、未知工具、工具报错都算）。
REACT_MAX_CONSECUTIVE_FAILURES = int(_os.environ.get("REACT_MAX_CONSECUTIVE_FAILURES", "2") or 2)
# 同一工具同一参数：第 2 次只提示、不执行；第 3 次停止。
REACT_REPEAT_LIMIT = 3

# 停止原因枚举（每次退出只设一个，不再从 errors 字符串反推）
STOP_FINAL = "final"
STOP_EMPTY_ANSWER = "empty_answer"
STOP_MAX_STEPS = "max_steps"
STOP_DEADLINE = "deadline"
STOP_CTX_BUDGET = "ctx_budget"
STOP_REPEATED_ACTION = "repeated_action"
STOP_TOOL_FAILURES = "tool_failures"
STOP_LLM_ERROR = "llm_error"
STOP_NO_KEY = "no_api_key"


def _messages_chars(messages: list) -> int:
    """粗估当前 messages 上下文体积（字符≈token 量级，作内循环预算闸）。

    2026-10-11：按整条消息序列化后计数，把 assistant 消息里的 ``tool_calls[].function.arguments``
    也算进去（模型常把整段 JD 塞进参数，之前只数 content 会漏掉）。
    """
    return len(json.dumps(messages, ensure_ascii=False))


def _truncate_tool_result(result, limit: int = REACT_TOOL_RESULT_LIMIT) -> str:
    """工具结果序列化 + 智能截断：超 limit 时 dict 优先保留关键字段（error/status/summary…），
    避免硬尾截把结构化关键信息切掉；关键字段也超或非 dict → 退回尾截。"""
    full = json.dumps(result, ensure_ascii=False)
    if len(full) <= limit:
        return full
    if isinstance(result, dict):
        KEY = ("error", "status", "ok", "code", "msg", "message", "summary",
               "title", "name", "count", "total", "reason")
        head = {k: result[k] for k in KEY if k in result}
        out = json.dumps({"_truncated": True, "_orig_chars": len(full), **head},
                         ensure_ascii=False)
        if len(out) <= limit:
            return out
    marker = "…[截断]"                                       # 预留 marker 长度，保证返回 ≤ limit
    return full[:max(0, limit - len(marker))] + marker


def _safe_error(exc: BaseException) -> str:
    """只暴露异常类名和 HTTP 状态码，不把内部地址 / 响应体原文回给客户端。"""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return f"{type(exc).__name__}" + (f":{status}" if status else "")


def _parse_tool_arguments(raw) -> tuple[dict | None, str | None]:
    """``function.arguments`` 必须是 JSON 对象字符串；错误说明回给模型而不是静默改成 {}。"""
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        return None, f"arguments 不是合法 JSON（{getattr(exc, 'msg', exc)}），原文片段：{str(raw)[:200]}"
    if not isinstance(parsed, dict):
        return None, f"arguments 必须是 JSON 对象，收到的是 {type(parsed).__name__}"
    return parsed, None


def _tool_timeout_default() -> float:
    from tools_registry import _tool_timeout
    return _tool_timeout(None)


def _llm_step(msg: str, registry: ToolRegistry, max_steps: int = 3) -> dict:
    """LLM 模式：OpenAI 兼容 function calling 工具循环。

    - 没配 API key 时退回 deterministic（这是唯一的降级路径；模型请求失败不降级，直接以
      ``stop_reason="llm_error"`` 结束，避免把两套语义混在一起）。
    - 模型请求走 ``day1_api_starter.chat_completion`` 网关：可重试错误退避、可选兜底模型、
      用量台账、总 deadline 都由网关统一处理。
    - 整条循环有总墙钟预算 ``REACT_TOTAL_SECONDS``；每轮先检查剩余时间和上下文预算。
    - 参数不是 JSON 对象、未知工具、工具报错都作为观察回给模型，并记入 ``errors``；
      连续失败 ``REACT_MAX_CONSECUTIVE_FAILURES`` 次停止。
    - 同一工具同一参数第 2 次只提示不执行，第 3 次停止（重复动作检测）。
    - 被预算 / 轮数掐断时，用一次 ``tool_choice="none"`` 的调用基于已有结果交代进度。

    返回 ``stop_reason``：final / empty_answer / max_steps / deadline / ctx_budget /
    repeated_action / tool_failures / llm_error / no_api_key。``steps`` 是模型调用轮数。
    """
    # Local import to avoid a circular at module load if day1 itself
    # ever imports react_agent helpers.
    from day1_api_starter import API_KEY_ENV, build_zhipu_jwt, chat_completion, get_llm_config
    from model_call_context import model_call_scope, remaining_seconds

    cfg = get_llm_config()
    api_key = cfg["api_key"]
    if not api_key:
        out = _deterministic_step(msg, registry)
        out["errors"].append(f"no_{API_KEY_ENV.lower()}:fallback_to_deterministic")
        out["stop_reason"] = STOP_NO_KEY
        return out

    max_steps = max(1, int(max_steps or 1))
    bearer = build_zhipu_jwt(api_key) if cfg["is_zhipu"] else api_key
    url = f"{cfg['api_base']}/chat/completions"
    headers = {"Authorization": f"Bearer {bearer}", "Content-Type": "application/json"}

    tool_calls_log: list[dict] = []
    errors: list[str] = []
    messages: list[dict] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": msg},
    ]
    tools_schema = registry.to_openai_schemas()
    seen_actions: dict[str, int] = {}
    consecutive_failures = 0
    rounds = 0
    final_answer = ""
    stop_reason = STOP_MAX_STEPS

    def _request(tool_choice: str) -> dict:
        payload: dict = {
            "model": cfg["model"],
            "messages": messages,
            "tools": tools_schema,
            "tool_choice": tool_choice,
            "temperature": 0.2,
        }
        if cfg["reasoning_effort"]:
            payload["reasoning_effort"] = cfg["reasoning_effort"]
        data = chat_completion(url, headers, payload, timeout=cfg["timeout"], max_retries=2)
        return data["choices"][0]["message"]

    # 外层如果已经有请求级 deadline（例如 /api/query 的 180s），取两者较小值。
    budget_seconds = remaining_seconds(REACT_TOTAL_SECONDS)
    with model_call_scope(timeout_seconds=budget_seconds):
        deadline = _time.monotonic() + budget_seconds
        for _step in range(max_steps):
            if _time.monotonic() >= deadline:
                stop_reason = STOP_DEADLINE
                errors.append("deadline_exhausted")
                break
            if _messages_chars(messages) > REACT_MAX_CTX_CHARS:   # L5: 内循环 token 预算，超则提前止损
                stop_reason = STOP_CTX_BUDGET
                errors.append("ctx_budget_exhausted")
                break
            rounds += 1
            try:
                choice = _request("auto")
            except TimeoutError:
                stop_reason = STOP_DEADLINE
                errors.append("deadline_exhausted")
                break
            except Exception as e:
                stop_reason = STOP_LLM_ERROR
                errors.append(f"llm_call_failed:{_safe_error(e)}")
                break

            calls = choice.get("tool_calls") or []
            if not calls:
                # 没有 tool_calls → 模型给最终答复；空答复不算成功
                final_answer = (choice.get("content") or "").strip()
                stop_reason = STOP_FINAL if final_answer else STOP_EMPTY_ANSWER
                if not final_answer:
                    errors.append("empty_answer")
                break

            messages.append(choice)
            stop_now: str | None = None
            for call in calls:
                fn = call.get("function") or {}
                fn_name = fn.get("name")
                call_id = call.get("id", "")

                def observe(payload, _call_id=call_id) -> None:
                    # 每个 tool_call 都必须回一条 role=tool 消息，否则下一轮请求 400
                    messages.append({"role": "tool", "tool_call_id": _call_id,
                                     "content": _truncate_tool_result(payload)})

                if stop_now is not None:            # 已决定停止，剩余调用只补占位保持配对
                    observe({"error": "skipped", "reason": stop_now})
                    continue
                if not fn_name:  # A4: 畸形 tool_call（缺 function.name）→ 占位回复保配对 + 标记
                    messages.append({"role": "tool", "tool_call_id": call_id,
                                     "content": "[malformed tool_call skipped]"})
                    errors.append("malformed_tool_call")
                    consecutive_failures += 1
                elif fn_name not in registry.tools:
                    errors.append(f"unknown_tool:{fn_name}")
                    consecutive_failures += 1
                    observe({"error": f"未知 tool：{fn_name}", "available": registry.list_names()})
                else:
                    args, problem = _parse_tool_arguments(fn.get("arguments"))
                    if problem is not None:
                        errors.append(f"invalid_arguments:{fn_name}")
                        consecutive_failures += 1
                        observe({"error": "invalid_arguments", "tool": fn_name, "detail": problem})
                    else:
                        signature = fn_name + json.dumps(args, sort_keys=True, ensure_ascii=False)
                        seen_actions[signature] = seen_actions.get(signature, 0) + 1
                        if seen_actions[signature] >= REACT_REPEAT_LIMIT:
                            errors.append(f"repeated_action:{fn_name}")
                            observe({"error": "repeated_action", "tool": fn_name})
                            stop_now = STOP_REPEATED_ACTION
                            continue
                        if seen_actions[signature] == 2:
                            errors.append(f"repeated_action:{fn_name}")
                            observe({"error": "repeated_action", "tool": fn_name,
                                     "hint": "相同工具和参数已经调用过，请基于已有结果作答"})
                            continue
                        tool = registry.tools[fn_name]
                        tool_budget = max(0.05, min(_tool_timeout_default(), deadline - _time.monotonic()))
                        result = tool.call_with_timeout(tool_budget, **args)
                        failed = isinstance(result, dict) and "error" in result
                        tool_calls_log.append({"name": fn_name, "args": args, "result": result})
                        if failed:
                            errors.append(f"tool_error:{fn_name}")
                            consecutive_failures += 1
                        else:
                            consecutive_failures = 0
                        observe(result)   # L5: 智能截断（dict 保关键字段）；错误也是观察，让模型自行纠正
                if stop_now is None and consecutive_failures >= REACT_MAX_CONSECUTIVE_FAILURES:
                    errors.append("consecutive_tool_failures")
                    stop_now = STOP_TOOL_FAILURES
            if stop_now is not None:
                stop_reason = stop_now
                break
            # 让模型基于 tool 结果再说一句话（下一轮）

        if stop_reason == STOP_MAX_STEPS:
            # A4: 跑满 max_steps 仍未主动收敛 → 显式标记被掐断，区分于「模型主动结束」
            errors.append("max_steps_reached")

        summary_call = False
        if stop_reason not in {STOP_FINAL, STOP_LLM_ERROR} and deadline - _time.monotonic() >= 5:
            # 被掐断也要给用户交代：禁止再调工具，只总结已完成 / 还缺什么
            messages.append({"role": "user", "content": (
                f"系统提示：工具循环因 {stop_reason} 停止。请只根据上面的工具结果，"
                "说明已经完成了什么、还缺什么，不要编造。")})
            try:
                summary_call = True
                final_answer = (_request("none").get("content") or "").strip() or final_answer
            except Exception as e:
                errors.append(f"summary_call_failed:{_safe_error(e)}")

    return {
        "answer": final_answer or "（LLM 未给出答复）",
        "tool_calls": tool_calls_log,
        "mode": "llm",
        "steps": rounds,
        "errors": errors,
        "stop_reason": stop_reason,
        "summary_call": summary_call,
    }


# =====================================================
# 顶层入口
# =====================================================

def run(message: str, *, mode: str = "deterministic",
        registry: ToolRegistry | None = None,
        max_steps: int = 3) -> dict:
    """对一条用户消息跑一次 ReAct loop。

    mode='deterministic'：纯关键词路由，无 LLM 依赖。
    mode='llm'：function calling 工具循环；只有没配 API key 时才退回 deterministic，
    模型请求失败以 ``stop_reason="llm_error"`` 结束，不会静默降级。
    """
    reg = registry or REGISTRY
    if mode == "llm":
        return _llm_step(message, reg, max_steps=max_steps)
    out = _deterministic_step(message, reg)
    out.setdefault("stop_reason", STOP_FINAL if out["tool_calls"] else "no_route")
    return out


if __name__ == "__main__":
    samples = [
        "今天该做什么？",
        "帮我匹配一下：岗位名称：AI Agent 应用开发实习生\n工作地点：上海\n技术要求：Python / LangGraph / RAG / FastAPI",
        "把这段 JD 抽成结构化：岗位名称：Java 后端开发实习生 公司：阿里 工作地点：杭州",
        "我投了哪些岗位？",
    ]
    for s in samples:
        out = run(s)
        print(f"\n>>> {s}")
        print(json.dumps(out, ensure_ascii=False, indent=2))
