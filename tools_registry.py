# -*- coding: utf-8 -*-
"""tools_registry.py — OfferClaw Tool Ecology（V4 §3）

把 ``match_job / job_discovery / career_agent / resume_builder`` 等能力以
**OpenAI 兼容的 function calling schema** 暴露成 ``Tool``，再用一个
极简注册表收口。所有上层调度（ReAct agent / 未来的 MCP server / 第三方
脚本）都从同一个 ``REGISTRY`` 拿工具，避免每个调度方各自写一遍 schema。

设计原则：
1. **不引入新依赖**：仅复用项目既有模块。
2. **schema 与执行函数捆绑在一处**：避免漂移。
3. **失败可恢复**：任何 tool 抛异常都包成 ``{"error": str}``，
   ReAct loop 不会被卡住。
4. **零 LLM 依赖**：每个 tool 本体都是确定性逻辑（match_jd 的 LLM 版用
   ``resume_build`` 另一个 tool 表达），方便 CI / 单测全程不读 KEY。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


# =====================================================
# Tool 数据结构
# =====================================================

@dataclass
class Tool:
    """与 OpenAI / 智谱 function calling 兼容的 Tool 描述。"""
    name: str
    description: str
    parameters: dict  # JSON Schema, OpenAI 风格
    fn: Callable[..., Any]

    def to_openai_schema(self) -> dict:
        """生成 ``tools=[...]`` 数组里的单个 schema 元素。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def validate_args(self, kwargs: dict) -> str | None:
        """按 ``parameters``（JSON Schema）校验参数；返回错误说明或 None。

        先校验再执行，这样工具内部抛出的 TypeError 不会再被误报成"参数不匹配"。
        """
        if not isinstance(kwargs, dict):
            return f"arguments 必须是对象，收到 {type(kwargs).__name__}"
        schema = self.parameters or {}
        try:
            import jsonschema
            validator = jsonschema.Draft202012Validator(schema)
            problems = sorted(validator.iter_errors(kwargs), key=lambda e: list(e.path))
            if problems:
                first = problems[0]
                where = "/".join(str(p) for p in first.path) or "(root)"
                return f"{where}: {first.message}"
        except ImportError:  # pragma: no cover - jsonschema 在 requirements 里
            props = schema.get("properties") or {}
            missing = [k for k in schema.get("required", []) if k not in kwargs]
            if missing:
                return f"缺少必填参数：{missing}"
            unknown = [k for k in kwargs if k not in props]
            if unknown:
                return f"未知参数：{unknown}"
        return None

    def call(self, **kwargs) -> dict:
        """统一调用：失败包成 {"error": ...}，永远返回 dict。墙钟预算见 ``call_with_timeout``。"""
        return self.call_with_timeout(None, **kwargs)

    def call_with_timeout(self, timeout: float | None, /, **kwargs) -> dict:
        """带墙钟预算的调用（``TOOL_TIMEOUT`` 默认 30s，调用方可传更短的剩余时间）。

        2026-10-11 改为共享的有界线程池：超时的工具线程仍占一个槽位，总量有界，
        不再每次新建 executor；用 ``copy_context()`` 把请求级 ContextVar
        （总时限、流量来源、request_id）带进工具线程。
        """
        import concurrent.futures
        from contextvars import copy_context

        limit = _tool_timeout(timeout)
        problem = self.validate_args(kwargs)
        if problem:
            return {"error": "invalid_arguments", "tool": self.name, "detail": problem}

        def _run():
            out = self.fn(**kwargs)
            return out if isinstance(out, dict) else {"result": out}

        pool, slots = _tool_pool()
        if not slots.acquire(timeout=min(1.0, limit)):
            return {"error": "tool_busy", "tool": self.name,
                    "detail": "工具线程池已满，请稍后重试"}
        try:
            future = pool.submit(copy_context().run, _run)
        except Exception:
            slots.release()
            raise
        future.add_done_callback(lambda _f: slots.release())
        try:
            return future.result(timeout=limit)
        except concurrent.futures.TimeoutError:
            return {"error": "tool_timeout", "tool": self.name, "timeout_s": limit}
        except TypeError as e:
            # 参数已过 schema 校验，这里的 TypeError 多半来自工具内部实现。
            text = str(e)
            if "argument" in text and ("unexpected" in text or "required" in text or "positional" in text):
                return {"error": f"参数不匹配：{text}", "tool": self.name}
            return {"error": f"tool_internal_error: TypeError: {text}", "tool": self.name}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}", "tool": self.name}


_TOOL_POOL = None
_TOOL_SLOTS = None
_TOOL_POOL_LOCK = None


def _tool_timeout(explicit: float | None) -> float:
    """``TOOL_TIMEOUT`` 非法时回退 30 秒，而不是让整个调用抛 ValueError。"""
    if explicit is not None:
        try:
            return max(0.05, float(explicit))
        except (TypeError, ValueError):
            pass
    try:
        return max(0.05, float(os.environ.get("TOOL_TIMEOUT", "30") or 30))
    except (TypeError, ValueError):
        return 30.0


def _tool_pool():
    """进程级共享工具线程池：worker 数 + 排队数有界，超时线程占槽位直到结束。"""
    global _TOOL_POOL, _TOOL_SLOTS, _TOOL_POOL_LOCK
    import threading
    from concurrent.futures import ThreadPoolExecutor
    if _TOOL_POOL_LOCK is None:
        _TOOL_POOL_LOCK = threading.Lock()
    with _TOOL_POOL_LOCK:
        if _TOOL_POOL is None:
            workers = max(1, int(os.environ.get("TOOL_POOL_WORKERS", "8") or 8))
            queued = max(0, int(os.environ.get("TOOL_POOL_QUEUE", "8") or 8))
            _TOOL_POOL = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="offerclaw-tool")
            _TOOL_SLOTS = threading.BoundedSemaphore(workers + queued)
        return _TOOL_POOL, _TOOL_SLOTS


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"重复注册 tool：{tool.name}")
        self.tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self.tools:
            raise KeyError(f"未注册 tool：{name}")
        return self.tools[name]

    def list_names(self) -> list[str]:
        return sorted(self.tools.keys())

    def to_openai_schemas(self) -> list[dict]:
        return [t.to_openai_schema() for t in self.tools.values()]


# =====================================================
# Tool 实现
# =====================================================

def _tool_match_jd(jd_text: str, jd_title: str = "未命名 JD") -> dict:
    """对一段 JD 跑规则版三档结论 + 缺口（不调 LLM）。"""
    from match_job import run_match
    from jd_parser import analyze_jd
    from profile_loader import load_profile

    profile = load_profile()
    analysis = analyze_jd(jd_text).model_dump(mode="json")
    report = run_match(
        profile, jd_text, jd_title=jd_title, jd_analysis=analysis,
    )
    return {
        "status": report.conclusion,
        "direction": report.direction,
        "gap_count": sum(len(v) for v in report.gap_list.values()
                         if isinstance(v, list)),
        "gap_list": report.gap_list,
        "reason": report.conclusion_reason,
    }


def _tool_extract_jd(raw: str) -> dict:
    """把 JD 原文抽成 ``{company, title, location, skills_detected, ...}``。"""
    from job_discovery import extract_jd
    out = extract_jd(raw)
    # 控制返回体积，确保 ReAct loop 上下文不爆：
    # 2026-10-11 之前这里只删 ``jd_text``（返回里根本没有这个键），而完整的
    # ``jd_analysis`` 原样返回，截断后模型只剩 title。改为显式字段投影。
    analysis = out.pop("jd_analysis", None) or {}
    if "duties" in out:
        out["duties"] = str(out["duties"])[:300]
    if "requirements" in out:
        out["requirements"] = str(out["requirements"])[:300]
    out.pop("jd_text", None)
    if isinstance(analysis, dict):
        requirements = analysis.get("requirements") or []
        keywords = analysis.get("keywords") or []
        out["analysis_summary"] = {
            "title": analysis.get("title") or "",
            "job_type": analysis.get("job_type") or "",
            "requirements": [str((item or {}).get("text") if isinstance(item, dict) else item)[:120]
                             for item in requirements[:8]],
            "keywords": [str((item or {}).get("canonical_name") if isinstance(item, dict) else item)
                         for item in keywords[:20]],
            "n_requirements": len(requirements),
        }
    return out


def _tool_resume_skeleton(jd_text: str) -> dict:
    """JD-aware 简历骨架（不调 LLM）。复用 career_flow.resume_node 的逻辑。"""
    from jd_parser import analyze_jd
    from profile_loader import load_profile

    profile = load_profile()
    keywords = analyze_jd(jd_text, mode="deterministic").keyword_names()
    must = [
        k for k in keywords
        if any(k.lower() in s.lower() for s in
               profile.get("熟练技能", []) + profile.get("会用技能", []))
    ]
    return {
        "headline": (
            f"{profile.get('学历', '')} · {profile.get('专业', '')} · "
            f"目标方向 {(profile.get('方向优先级') or ['未指定'])[0]}"
        ),
        "keywords_hit": keywords,
        "must_emphasize": must,
        "mode": "skeleton",
    }


def _tool_today_advice() -> dict:
    """聚合投递池 + 日志 + 状态机的"今天最该做什么"。"""
    from career_agent import get_today_advice
    return dict(get_today_advice())


def _tool_list_applications(limit: int = 10) -> dict:
    """读 applications.md 拿真实投递记录（过滤 ``[DEMO]``）。"""
    from career_agent import parse_applications, _read, APPLICATIONS_PATH
    rows = parse_applications(_read(APPLICATIONS_PATH))
    return {"total": len(rows), "items": rows[:limit]}


def _tool_career_flow(jd_text: str, jd_title: str = "未命名 JD") -> dict:
    """跑完整 CareerFlow（条件路由版，10 个业务节点）。

    此前写"8 节点"，那是 UI 折叠后的可见阶段数；图里另有 jd_analyze 与 critic。
    """
    from career_flow import run_career_flow_routed
    # learn=False：模型 / MCP 发起的调用是查询，不写 career_flow_run 事件、
    # 不沉淀 SOP 候选；只有用户在产品界面触发的 /api/flow/run 才学习。
    out = run_career_flow_routed(jd_text, jd_title=jd_title, skip_llm=True, learn=False)
    # 精简返回体，去掉冗长 trace
    return {
        "status": out.get("match_report", {}).get("status"),
        "direction": out.get("match_report", {}).get("direction"),
        "gap_total": out.get("gaps", {}).get("total"),
        "route_taken": out.get("route_taken"),
        "today_headline": out.get("today_advice", {}).get("headline"),
        "resume_keywords": out.get("resume_skeleton", {}).get("keywords_hit", []),
        "application_decision": out.get("application_suggestion", {}).get("decision"),
        "confirm_pending": len(out.get("requires_confirmation", [])),
        "errors": out.get("errors", []),
    }


# =====================================================
# 默认注册表
# =====================================================

def _build_default_registry() -> ToolRegistry:
    """六个工具的 schema。描述写清"什么时候用 / 什么时候不用 / 有没有副作用"，
    因为模型只看描述和 schema 选工具（2026-10-11 补全）。"""
    r = ToolRegistry()
    r.register(Tool(
        name="match_jd",
        description="对一段 JD 做规则版岗位匹配：返回三档结论 status（当前适合投递 / 中长期可转向 / "
                    "当前暂不建议投递）、direction、gap_count、gap_list。只读、幂等、不写任何文件。"
                    "只想要结论和缺口时用它；需要计划、简历骨架、投递建议时改用 career_flow。"
                    "注意：部署启用 JD_ANALYZER_MODE=shadow 时会顺带调一次 JD 解析模型，结果不影响返回。",
        parameters={
            "type": "object",
            "properties": {
                "jd_text": {"type": "string", "minLength": 1, "description": "JD 全文"},
                "jd_title": {"type": "string", "description": "JD 标题（可选）"},
            },
            "required": ["jd_text"],
            "additionalProperties": False,
        },
        fn=_tool_match_jd,
    ))
    r.register(Tool(
        name="extract_jd",
        description="把 JD 原文抽成结构化字段：company / title / location / skills_detected / "
                    "duties / requirements，以及精简的 analysis_summary。只读、幂等。"
                    "只负责抽取，不给匹配结论；要结论用 match_jd。",
        parameters={
            "type": "object",
            "properties": {
                "raw": {"type": "string", "minLength": 1, "description": "JD 原始文本"},
            },
            "required": ["raw"],
            "additionalProperties": False,
        },
        fn=_tool_extract_jd,
    ))
    r.register(Tool(
        name="resume_skeleton",
        description="基于用户画像 + JD 关键词生成简历段落骨架：keywords_hit / must_emphasize / "
                    "sections（不调 LLM、不写文件）。返回的是骨架不是成稿；成稿走审批流。",
        parameters={
            "type": "object",
            "properties": {
                "jd_text": {"type": "string", "minLength": 1, "description": "JD 全文"},
            },
            "required": ["jd_text"],
            "additionalProperties": False,
        },
        fn=_tool_resume_skeleton,
    ))
    r.register(Tool(
        name="today_advice",
        description="聚合投递池、日志和本周计划，给出「今天最该做什么」：headline / next_actions。"
                    "无参数。读取用户私人数据；会更新执行追踪记录（同一天内幂等）。",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        fn=_tool_today_advice,
    ))
    r.register(Tool(
        name="list_applications",
        description="列出用户的真实投递记录（自动过滤 DEMO）：total / items。只读。"
                    "返回的是用户私人数据，只在用户询问自己的投递时使用。",
        parameters={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 100,
                          "description": "最多返回多少条，默认 10"},
            },
            "additionalProperties": False,
        },
        fn=_tool_list_applications,
    ))
    r.register(Tool(
        name="career_flow",
        description="对一份 JD 跑完整 CareerFlow（条件路由版，10 个业务节点）：返回 status / direction / "
                    "gap_total / route_taken / today_headline / resume_keywords / application_decision / "
                    "confirm_pending / errors。比 match_jd 慢且重；只有需要计划、简历骨架和投递建议"
                    "一起出的时候才用。经本工具调用不写记忆、不沉淀 SOP；投递建议只是待确认提案。",
        parameters={
            "type": "object",
            "properties": {
                "jd_text": {"type": "string", "minLength": 1, "description": "JD 全文"},
                "jd_title": {"type": "string", "description": "JD 标题（可选），用于结果标注"},
            },
            "required": ["jd_text"],
            "additionalProperties": False,
        },
        fn=_tool_career_flow,
    ))
    return r


REGISTRY: ToolRegistry = _build_default_registry()


if __name__ == "__main__":
    import json
    print(json.dumps(REGISTRY.to_openai_schemas(), ensure_ascii=False, indent=2))
