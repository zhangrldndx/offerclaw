# -*- coding: utf-8 -*-
"""Versioned, evidence-grounded JD analysis shared by all consumers.

The model may extract requirements, modalities and terminology. Code verifies
that every accepted item points to an exact span in the original JD. This
module never makes the final hard-gate/application decision.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from structured_llm import StructuredCallMeta, TextCaller, call_structured


JD_ANALYSIS_SCHEMA_VERSION = "jd-analysis-v4"
JD_ANALYZER_VERSION = "evidence-extractor-v5"
JD_DETERMINISTIC_MODEL = "deterministic-segmenter-v3"

StatementRole = Literal["requirement", "responsibility", "background", "unknown"]
SourceSection = Literal["requirements", "preferred", "responsibilities", "background", "unknown"]
ContentTag = Literal[
    "skill", "experience", "education", "major", "graduation", "age",
    "language", "certificate", "location", "other",
]

_CACHE_LOCKS_GUARD = threading.Lock()
_CACHE_LOCKS: dict[str, threading.Lock] = {}


class EvidenceSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    start: int = -1
    end: int = -1


class JDRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1)
    kind: Literal["hard", "skill", "experience", "responsibility", "nice_to_have"]
    # kind is a compatibility projection. Consumers use the orthogonal fields.
    role: StatementRole = "unknown"
    source_section: SourceSection = "unknown"
    content_tags: list[ContentTag] = Field(default_factory=list, max_length=10)
    modality: Literal["required", "preferred", "alternative", "context", "unknown"]
    priority: float = Field(ge=0.0, le=1.0)
    alternatives: list[str] = Field(default_factory=list, max_length=20)
    evidence_spans: list[EvidenceSpan] = Field(min_length=1, max_length=8)

    @model_validator(mode="before")
    @classmethod
    def adapt_legacy_labels(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        if "role" not in data:
            data["role"] = requirement_role(data)
        if "content_tags" not in data:
            data["content_tags"] = requirement_content_tags(data)
        return data


class JDKeyword(BaseModel):
    model_config = ConfigDict(extra="forbid")
    canonical_name: str = Field(min_length=1, max_length=120)
    surface_forms: list[str] = Field(min_length=1, max_length=12)
    category: str = Field(default="other", max_length=80)
    importance: float = Field(ge=0.0, le=1.0)
    requirement_ids: list[str] = Field(default_factory=list, max_length=20)
    source_roles: list[StatementRole] = Field(default_factory=list, max_length=4)
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list, max_length=8)


class JDAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = JD_ANALYSIS_SCHEMA_VERSION
    input_hash: str
    source: Literal["llm", "deterministic", "cache", "legacy"]
    model: str = ""
    title: str = ""
    company: str = ""
    location: str = ""
    job_type: str = ""
    responsibilities: list[str] = Field(default_factory=list)
    requirements: list[JDRequirement] = Field(default_factory=list)
    keywords: list[JDKeyword] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def keyword_names(self) -> list[str]:
        return [item.canonical_name for item in self.keywords]


class _DraftRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=1200)
    kind: Literal["hard", "skill", "experience", "responsibility", "nice_to_have"]
    role: StatementRole = "unknown"
    content_tags: list[ContentTag] = Field(default_factory=list, max_length=10)
    modality: Literal["required", "preferred", "alternative", "context", "unknown"]
    priority: float = Field(ge=0.0, le=1.0)
    alternatives: list[str] = Field(default_factory=list, max_length=20)
    evidence_spans: list[str] = Field(min_length=1, max_length=8)


class _DraftKeyword(BaseModel):
    model_config = ConfigDict(extra="forbid")
    canonical_name: str = Field(min_length=1, max_length=120)
    surface_forms: list[str] = Field(min_length=1, max_length=12)
    category: str = Field(default="other", max_length=80)
    importance: float = Field(ge=0.0, le=1.0)
    requirement_indexes: list[int] = Field(default_factory=list, max_length=20)
    evidence_spans: list[str] = Field(default_factory=list, max_length=8)


class _JDAnalysisDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = ""
    company: str = ""
    location: str = ""
    job_type: str = ""
    responsibilities: list[str] = Field(default_factory=list, max_length=80)
    requirements: list[_DraftRequirement] = Field(default_factory=list, max_length=120)
    keywords: list[_DraftKeyword] = Field(default_factory=list, max_length=100)
    warnings: list[str] = Field(default_factory=list, max_length=30)


def _input_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _stable_id(prefix: str, *parts: object) -> str:
    raw = "|".join(str(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _find_span(jd_text: str, evidence: str) -> EvidenceSpan | None:
    value = str(evidence or "").strip()
    if not value:
        return None
    start = jd_text.find(value)
    if start < 0:
        parts = [re.escape(part) for part in re.split(r"\s+", value) if part]
        if not parts:
            return None
        match = re.search(r"\s*".join(parts), jd_text)
        if match is None:
            return None
        start, end = match.span()
        return EvidenceSpan(text=jd_text[start:end], start=start, end=end)
    return EvidenceSpan(text=jd_text[start:start + len(value)],
                        start=start, end=start + len(value))


def _find_term_span(jd_text: str, term: str) -> EvidenceSpan | None:
    """Locate one lexical term without matching ``rag`` inside ``storage``."""
    value = str(term or "").strip()
    if not value:
        return None
    if any("\u4e00" <= char <= "\u9fff" for char in value):
        pattern = re.escape(value)
    else:
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(value)}(?![A-Za-z0-9_])"
    match = re.search(pattern, jd_text, re.I)
    if match is None:
        return None
    return EvidenceSpan(text=jd_text[match.start():match.end()],
                        start=match.start(), end=match.end())


def term_in_text(text: str, term: str) -> bool:
    """Shared lexical matcher with English token boundaries."""
    return _find_term_span(text or "", term or "") is not None


def _normalized_evidence_text(value: str) -> str:
    value = _clean_line(str(value or "")) if "_clean_line" in globals() else str(value or "").strip()
    return re.sub(r"[\s，,。；;：:（）()【】\[\]‘’'\"`]+", "", value).lower()


def _requirement_supported(text: str, spans: list[EvidenceSpan]) -> bool:
    normalized = _normalized_evidence_text(text)
    if not normalized:
        return False
    for span in spans:
        evidence = _normalized_evidence_text(span.text)
        if normalized == evidence:
            return True
        shorter, longer = sorted((normalized, evidence), key=len)
        if shorter and shorter in longer and len(shorter) / max(1, len(longer)) >= 0.82:
            return True
    return False


def _first(patterns: tuple[str, ...], text: str) -> str:
    for pattern in patterns:
        match = re.search(pattern, text, re.I | re.M)
        if match:
            return match.group(1).strip().splitlines()[0][:120]
    return ""


_FALLBACK_CITIES = ("北京", "上海", "深圳", "广州", "杭州", "成都", "南京", "武汉", "西安", "苏州",
                    "重庆", "天津", "长沙", "合肥", "厦门", "青岛", "郑州", "济南", "大连", "宁波")


def _field_fallback(jd_text: str) -> tuple[str, str, str, str]:
    title = _first((
        r"^(?:岗位名称|职位名称|招聘岗位|岗位|职位)\s*[：:]\s*(.+)$",
        r"(?:职位详情|岗位详情)\s*\n+\s*([^\n]{4,100})",
    ), jd_text)
    company = _first((
        r"^(?:公司名称|招聘公司|Company|公司)\s*[：:]\s*(.+)$",
        r"公司信息\s*\n+\s*([^\n]{2,80})",
    ), jd_text)
    location = _first((
        r"^(?:工作地点|工作城市|办公地点|办公地址|职位地点|Location|城市|地点)\s*[：:]\s*([^\n，,；;|｜]+)",
    ), jd_text)
    job_type = _first((
        r"^(?:岗位性质|工作性质|招聘类型|用工类型|类型)\s*[：:]\s*([^\n，,；;|｜]+)",
    ), jd_text)
    if not title:
        for line in jd_text.splitlines():
            value = line.strip(" #\t")
            if (value and 3 < len(value) <= 100
                    and not _SECTION_HEADING.match(value)
                    and not _METADATA_LINE.match(value)
                    and not _BACKGROUND_START.match(value)
                    and not _CLAUSE_START.match(value)
                    and not _DUTY_START.match(value)
                    and re.search(r"工程师|开发|实习|架构师|经理|engineer|developer|intern|architect|manager", value, re.I)):
                title = value
                break
    if not location:
        # ATS 页面常见排版：标签独占一行、值在下一行（"工作地点\n北京"）
        match = re.search(
            r"^(?:工作地点|工作城市|办公地点|办公地址|职位地点|Location|城市|地点)\s*[：:]?\s*\n\s*([^\n，,；;|｜]{1,30})\s*$",
            jd_text, re.I | re.M)
        if match and not _SECTION_HEADING.match(match.group(1).strip()):
            location = match.group(1).strip()
    if not location:
        # 飞书 / 招聘页的元数据行："上海｜实习｜数字技术 - 软件研发"：按分隔符切开找城市
        for line in jd_text.splitlines()[:6]:
            if not re.search(r"[|｜]", line):
                continue
            for segment in re.split(r"\s*[|｜]\s*", line):
                segment = segment.strip()
                if 0 < len(segment) <= 6 and any(segment.startswith(city) for city in _FALLBACK_CITIES):
                    location = segment
                    break
            if location:
                break
    if not location:
        for city in _FALLBACK_CITIES:
            if re.search(rf"(?:办公|工作|驻地|base)\s*(?:在|于|[:：])?\s*{city}|{city}\s*(?:办公|工作)", jd_text, re.I):
                location = city
                break
    if not job_type:
        for value in ("实习", "全职", "校招", "社招", "兼职"):
            if value in title:
                job_type = value
                break
    return title, company, location, job_type


_HEADING_NAMES = (
    "岗位职责|工作职责|职位描述|职责描述|职责|Responsibilities|"
    "任职要求|岗位要求|职位要求|基本要求|要求|Requirements|"
    "加分项|优先条件|Nice to have|"
    "公司介绍|公司简介|团队介绍|团队简介|业务介绍|业务背景|关于我们|"
    "About us|About the team|"
    "学历要求|专业要求|经验要求|技术要求|技能要求|语言要求"
)
_SECTION_HEADING = re.compile(rf"^(?:#+\s*)?({_HEADING_NAMES})\s*[：:]?\s*$", re.I)
_INLINE_HEADING = re.compile(rf"({_HEADING_NAMES})\s*[：:]", re.I)
_FIELD_HEADINGS = {"学历要求", "专业要求", "经验要求", "技术要求", "技能要求", "语言要求"}
_METADATA_LINE = re.compile(
    r"^(?:#+\s*)?(?:岗位名称|职位名称|招聘岗位|岗位|职位|公司名称|招聘公司|公司|"
    r"工作地点|工作城市|办公地点|办公地址|职位地点|Location|"
    r"岗位性质|工作性质|招聘类型|用工类型)\s*[：:]", re.I,
)
_BULLET = re.compile(r"(?:\d+[.)、](?!\d)|[（(]\d+[）)]|[-*]\s+|[•·])\s*")
_CLAUSE_START = re.compile(
    r"^(?:(?:且|并且|并|同时|以及)\s*)?(?:"
    r"候选人|应聘者|求职者|你需要|您需要|应具备|需具备|必须|"
    r"熟悉|熟练|掌握|精通|了解|理解|能够|具备|具有|有.+(?:经验|经历|能力)|"
    r"本科|硕士|博士|大专|专科|学历|毕业|负责|参与|承担|优先考虑|"
    r"proficient\b|familiar\b|experience\b|must\b|required\b)", re.I,
)
_BACKGROUND_START = re.compile(
    r"^(?:团队(?:目前|使用|负责|专注|致力|成立|拥有|规模|共有|有|成员|正在|为|主要|业务)|"
    r"本团队|公司|本公司|我们|业务(?:主要|覆盖|包括|涉及|是|面向)|"
    r"产品(?:主要|服务|面向|覆盖|包括|涉及|是)|部门|本部门|"
    r"our\s+(?:team|company|business)|we\s+(?:use|build|provide|are))", re.I,
)
_DUTY_START = re.compile(r"^(?:负责|参与|承担|维护|开发|优化|建设|设计|协助|持续优化|responsible\b)", re.I)
_PREFERRED_MARKERS = ("优先", "加分", "更佳", "为佳", "nice to have", "preferred")
_ALTERNATIVE_PATTERN = re.compile(
    r"或者|或|任一|任意一种|任选其一|其中一种|满足其一|至少一种|至少一门|one of|either|\bor\b",
    re.I,
)
_REQUIRED_MARKERS = ("必须", "要求", "应具备", "需具备", "熟练", "精通", "至少", "required")
_CONTEXT_MARKERS = ("团队使用", "目前使用", "技术栈包括", "项目使用", "了解即可", "不要求")
_HARD_MARKERS = (
    "学历", "学位", "专业", "毕业", "年经验", "年以上", "年龄",
    "英语", "语言", "证书", "工作地点",
)
_EXPERIENCE_MARKERS = ("经验", "经历", "项目背景", "从业")


def _section_for_heading(heading: str) -> str:
    key = heading.lower()
    if any(value in key for value in ("介绍", "简介", "背景", "关于", "about")):
        return "background"
    if any(value in key for value in ("职责", "描述", "responsib")):
        return "responsibilities"
    if any(value in key for value in ("加分", "优先", "nice")):
        return "preferred"
    return "requirements"


def _content_tags(text: str) -> list[str]:
    """Label all content subjects; neither role nor strength is a content tag."""
    patterns = {
        "experience": r"经验|经历|项目背景|从业|实习|\bexperience\b",
        "education": r"学历|学位|本科|硕士|博士|专科|学士|bachelor|master|doctorate|degree",
        "major": r"专业(?:要求|背景|不限|相关)?|\bmajor\b",
        "graduation": r"毕业|应届|届毕业|\bgraduate\b",
        "age": r"年龄|周岁|\bage\b",
        "language": r"英语|日语|德语|法语|普通话|CET|IELTS|TOEFL|English|language",
        "certificate": r"证书|认证|资格证|certificate|certification",
        "location": r"工作地点|办公地点|工作城市|驻场|到岗|远程|remote|location",
    }
    tags = [name for name, pattern in patterns.items() if re.search(pattern, text, re.I)]
    capability = re.search(
        r"熟悉|掌握|熟练|精通|理解|了解|能力|开发|检索|设计|架构|算法|"
        r"技术栈|编程|维护|优化|构建|评估|定位|工程实践|沟通|协作|合作|分析|"
        r"\b(?:proficient|familiar|build|develop|design|implement|knowledge|skills?)\b", text, re.I,
    )
    # Source identifiers are open-ended, rather than a local technology list.
    identifiers = re.findall(r"(?<![A-Za-z0-9])(?:[A-Za-z][A-Za-z0-9+#.-]*|\.NET)", text)
    prose = {
        "a", "an", "and", "or", "of", "in", "with", "the", "to", "we", "our", "team",
        "company", "experience", "project", "projects", "years", "year", "required",
        "preferred", "bachelor", "master", "degree", "graduate", "english", "language",
    }
    named_technology = any(value.lower().rstrip(".") not in prose for value in identifiers)
    if capability or (named_technology and not set(tags) & {"language", "certificate"}):
        tags.insert(0, "skill")
    return tags or ["other"]


def requirement_role(item: dict[str, Any]) -> str:
    """Read a v4 role, or conservatively adapt a pre-v4 requirement."""
    if item.get("role") in {"requirement", "responsibility", "background", "unknown"}:
        return str(item["role"])
    if item.get("kind") == "responsibility":
        return "responsibility"
    if item.get("modality") == "context" and not re.search(
        r"不要求|不限|无需|不强制|no\s+requirement", str(item.get("text") or ""), re.I,
    ):
        return "background"
    return "requirement"


def requirement_content_tags(item: dict[str, Any]) -> list[str]:
    if "content_tags" in item:
        return list(dict.fromkeys(item.get("content_tags") or []))
    tags = _content_tags(str(item.get("text") or ""))
    if tags == ["other"] and item.get("kind") in {"skill", "experience"}:
        return [str(item["kind"])]
    return tags


def is_candidate_statement(item: dict[str, Any]) -> bool:
    return (requirement_role(item) in {"requirement", "responsibility"}
            and item.get("modality") != "context")


def requirement_matches_kinds(item: dict[str, Any], kinds: set[str]) -> bool:
    """Translate legacy consumer selectors to the independent content/role axes."""
    if not is_candidate_statement(item):
        return False
    tags = set(requirement_content_tags(item))
    return bool(
        (tags & kinds)
        or ("responsibility" in kinds and requirement_role(item) == "responsibility")
        or ("nice_to_have" in kinds and item.get("modality") == "preferred"
            and tags & {"skill", "experience"})
        or ("hard" in kinds and tags - {"skill", "experience", "other"})
    )


def _statement_role(text: str, section: str) -> str:
    if section == "responsibilities":
        return "responsibility"
    if section in {"requirements", "preferred"}:
        return "requirement"
    if section == "background":
        return "background"
    if re.match(r"^(?:候选人|应聘者|求职者|你需要|您需要|"
                r"(?:我们|公司|团队)(?:希望|要求|期待)(?:你|您|候选人|应聘者))", text):
        return "requirement"
    if _BACKGROUND_START.match(text):
        return "background"
    if re.match(r"^(?:必须|应|需)(?:要)?(?:具备|掌握|熟悉|拥有|有)", text):
        return "requirement"
    if _CLAUSE_START.match(text) and not _DUTY_START.match(text):
        return "requirement"
    if _DUTY_START.match(text):
        return "responsibility"
    return "unknown"


_DELIMITERS = {"(": ")", "（": "）", "[": "]", "【": "】", "{": "}", "“": "”", "‘": "’", '"': '"'}


def _top_level_positions(text: str) -> list[bool]:
    stack: list[str] = []
    positions: list[bool] = []
    for char in text:
        positions.append(not stack)
        if stack and char == stack[-1]:
            stack.pop()
        elif char in _DELIMITERS:
            stack.append(_DELIMITERS[char])
    return positions


def _split_fragments(text: str, offset: int) -> list[EvidenceSpan]:
    """Split only top-level boundaries; retain original offsets and punctuation."""
    spans: list[EvidenceSpan] = []
    start = 0
    stack: list[str] = []

    def emit(end: int) -> None:
        nonlocal start
        left, right = start, end
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            spans.append(EvidenceSpan(text=text[left:right], start=offset + left, end=offset + right))
        start = end

    i = 0
    while i < len(text):
        char = text[i]
        if not stack and (i == 0 or text[i - 1].isspace()):
            bullet = _BULLET.match(text, i)
            if bullet:
                emit(i)
                start = i = bullet.end()
                continue
        if stack and char == stack[-1]:
            stack.pop()
        elif char in _DELIMITERS:
            stack.append(_DELIMITERS[char])
        elif not stack:
            terminal = char in "。！？；;!?"
            if char == ".":
                # A decimal, version, URL, .NET or abbreviation is not a stop.
                terminal = (i > start and (i + 1 == len(text) or text[i + 1].isspace())
                            and text[i - 1] != "."
                            and not re.search(r"(?:e\.g|i\.e|Mr|Ms|Dr)\.$", text[start:i + 1], re.I))
            if terminal:
                emit(i + 1)
            elif char in "，," and _CLAUSE_START.match(text[i + 1:].lstrip()):
                emit(i)
                start = i + 1
        i += 1
    emit(len(text))
    return spans


def _statements(jd_text: str) -> list[tuple[EvidenceSpan, str]]:
    statements: list[tuple[EvidenceSpan, str]] = []
    section = "unknown"
    offset = 0
    for raw in jd_text.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        stripped = line.strip()
        heading = _SECTION_HEADING.fullmatch(stripped)
        if heading:
            section = _section_for_heading(heading.group(1))
        elif stripped:
            last = 0
            top_level = _top_level_positions(line)
            for inline in _INLINE_HEADING.finditer(line):
                if (not top_level[inline.start()]
                        or inline.start() and line[inline.start() - 1] not in " \t#。；;！？!?"):
                    continue
                prefix = line[last:inline.start()]
                if not _METADATA_LINE.match(prefix.strip()) and prefix.strip(" #\t"):
                    statements.extend((span, section) for span in _split_fragments(prefix, offset + last))
                section = _section_for_heading(inline.group(1))
                last = inline.start() if inline.group(1) in _FIELD_HEADINGS else inline.end()
            remaining = line[last:]
            if not _METADATA_LINE.match(remaining.strip()) and not re.match(r"^#+\s", remaining.strip()):
                statements.extend((span, section) for span in _split_fragments(remaining, offset + last))
        offset += len(raw)
    return statements


def _clean_line(line: str) -> str:
    return re.sub(r"^\s*(?:[-*•·]|\d+[.)、]|[（(]?\d+[）)])\s*", "", line).strip()


def _line_modality(line: str, section: str) -> str:
    lower = line.lower()
    if any(marker in lower for marker in _CONTEXT_MARKERS):
        return "context"
    if section == "preferred" or any(marker in lower for marker in _PREFERRED_MARKERS):
        return "preferred"
    if _ALTERNATIVE_PATTERN.search(lower):
        return "alternative"
    if any(marker in lower for marker in _REQUIRED_MARKERS) or section == "requirements":
        return "required"
    return "unknown"


def _line_kind(line: str, section: str, modality: str) -> str:
    lower = line.lower()
    if section == "responsibilities":
        return "responsibility"
    if modality == "preferred":
        return "nice_to_have"
    if any(marker in lower for marker in _HARD_MARKERS):
        return "hard"
    if any(marker in lower for marker in _EXPERIENCE_MARKERS):
        return "experience"
    return "skill"


def _alternatives(line: str, modality: str) -> list[str]:
    if not _ALTERNATIVE_PATTERN.search(line):
        return []
    values = [part.strip(" 、，,；;。") for part in re.split(r"(?:或者|或|/|、|\bor\b)", line, flags=re.I)]
    return [value for value in values if value and value != line][:12]


def _deterministic_analysis(jd_text: str) -> JDAnalysis:
    title, company, location, job_type = _field_fallback(jd_text)
    requirements: list[JDRequirement] = []
    responsibilities: list[str] = []
    for span, section in _statements(jd_text):
        line = span.text
        role = _statement_role(line, section)
        modality = _line_modality(line, section)
        if role == "background":
            modality = "context"
        elif role == "unknown":
            modality = "unknown"
        elif role == "requirement" and section in {"unknown", "background"}:
            modality = _line_modality(line, "requirements")
        kind = _line_kind(
            line, "responsibilities" if role == "responsibility" else "requirements", modality,
        )
        priority = 0.9 if modality == "required" else 0.55 if modality == "alternative" else (
            0.4 if modality == "preferred" else 0.25
        )
        requirement_id = _stable_id("req", line, span.start)
        requirements.append(JDRequirement(
            requirement_id=requirement_id, text=line, kind=kind,
            role=role, source_section=section, content_tags=_content_tags(line),
            modality=modality, priority=priority,
            alternatives=_alternatives(line, modality), evidence_spans=[span],
        ))
        if role == "responsibility":
            responsibilities.append(line)

    from context_budget import keywords_from
    requirement_text = "\n".join(item.text for item in requirements) or jd_text
    tokens = keywords_from(requirement_text, top=80)
    # Preserve meaningful surface phrases without a project-local skill
    # whitelist.  Candidates are sourced from the JD itself or the shared,
    # editable career-domain registry and still require exact source evidence.
    phrase_candidates = re.findall(r"[\u4e00-\u9fff]{4,12}", requirement_text)
    phrase_candidates += [
        match.group(0).strip() for match in re.finditer(
            r"(?<![A-Za-z0-9])(?:[A-Za-z][A-Za-z0-9+.#-]*\s+){1,2}"
            r"[A-Za-z][A-Za-z0-9+.#-]*(?![A-Za-z0-9])",
            requirement_text,
        )
    ]
    try:
        from career_domains import detect_domain, load_domain_templates
        domain_id = detect_domain(jd_text)
        domain = next((item for item in load_domain_templates()
                       if item.get("id") == domain_id), None)
        if domain:
            phrase_candidates += [
                str(value) for value in domain.get("competency_keywords") or []
                if _find_term_span(jd_text, str(value)) is not None
            ]
    except Exception:
        pass
    for candidate in phrase_candidates:
        value = candidate.strip(" ，,；;。()（）【】")
        if value and value.lower() not in {str(token).lower() for token in tokens}:
            tokens.append(value)
    stop = {
        "要求", "负责", "相关", "工作", "岗位", "职位", "能力", "经验", "以上",
        "进行", "具备", "熟悉", "掌握", "优先", "能够", "以及", "我们", "具有",
        "熟练", "熟练掌握", "开发", "应用", "内容", "团队", "参与", "完成",
        "requirements", "responsibilities", "the", "and", "with", "for", "you",
    }
    keywords: list[JDKeyword] = []
    seen: set[str] = set()
    for token in tokens:
        normalized = token.strip()
        key = normalized.lower()
        if len(normalized) < 2 or key in stop or key in seen:
            continue
        related = [item.requirement_id for item in requirements
                   if _find_term_span(item.text, normalized) is not None]
        match_start = -1
        match_end = -1
        for requirement in requirements:
            if requirement.requirement_id not in related:
                continue
            local = _find_term_span(requirement.evidence_spans[0].text, normalized)
            if local is not None:
                match_start = requirement.evidence_spans[0].start + local.start
                match_end = requirement.evidence_spans[0].start + local.end
                break
        if match_start < 0:
            match = _find_term_span(jd_text, normalized)
            if match is None:
                continue
            match_start, match_end = match.start, match.end
        seen.add(key)
        importance = max(
            (item.priority for item in requirements if item.requirement_id in related),
            default=0.35,
        )
        category = "technology" if re.search(r"[A-Za-z+#.]", normalized) else "competency"
        keywords.append(JDKeyword(
            canonical_name=normalized, surface_forms=[jd_text[match_start:match_end]],
            category=category, importance=importance, requirement_ids=related,
            source_roles=list(dict.fromkeys(
                item.role for item in requirements if item.requirement_id in related
            )),
            evidence_spans=[EvidenceSpan(
                text=jd_text[match_start:match_end], start=match_start, end=match_end)],
        ))
    return JDAnalysis(
        input_hash=_input_hash(jd_text), source="deterministic", model=JD_DETERMINISTIC_MODEL,
        title=title, company=company, location=location, job_type=job_type,
        responsibilities=list(dict.fromkeys(responsibilities)),
        requirements=requirements, keywords=keywords,
        warnings=[] if requirements else ["deterministic_no_requirement_section"],
    )


def _analysis_messages(jd_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": (
            "你是 JD 证据化抽取器，不做候选人匹配、不决定是否投递。"
            "抽取公司、岗位、地点、性质、职责、要求和关键词。每条 requirement 的"
            "evidence_spans、每个 keyword 的 evidence_spans 必须逐字复制自 JD 原文；"
            "不得把常识、推断或规范化名称当原文证据。正确区分必须、优先/加分、任选其一、"
            "上下文描述和‘不要求经验’等否定。requirement_indexes 使用从 0 开始的要求序号。"
            "kind 的口径固定：hard=可由代码核验的资格/硬门槛，包括学历专业、毕业届次、"
            "明确经验年限、工作地点/到岗方式、语言等级或工作语言、证书和其他明确必须条件；"
            "skill=工具技术或可学习能力；experience=没有形成硬年限/必须措辞的项目或经历要求；"
            "responsibility=入职后职责；nice_to_have=加分项。kind=hard 只是候选标签，"
            "出现‘A或B/任选/其中一门/至少一种/满足其一’时 modality 必须是 alternative，"
            "不能因为同时出现‘至少/要求’改成 required；可替代的编程或自然语言池属于 skill，"
            "只有单一强制工作语言、明确语言等级或证书才属于 hard。"
            "最终淘汰仍由代码根据原文措辞核验。"
            "每条记录还须分别标注 role（requirement 任职条件、responsibility 岗位职责、"
            "background 公司团队业务背景、unknown 用途不明）和 content_tags（内容多选，"
            "包括 skill、experience、education、major、graduation、age、language、"
            "certificate、location、other）。优先或职责不能覆盖技能、经验等内容标签。"
            "明确栏目决定 role；同一栏目内的句子不因‘候选人’或‘必须’等字样跨栏目改类。"
            "保留背景，但不得从团队使用的技术推导候选人必须掌握。"
            "每条记录应是独立陈述，完整保留其必须/优先/否定词和选择关系。"
            "只输出满足 JSON schema 的 JSON。"
        )},
        {"role": "user", "content": json.dumps({"jd_text": jd_text[:30000]}, ensure_ascii=False)},
    ]


def _ground_draft(jd_text: str, draft: _JDAnalysisDraft, *, model: str) -> JDAnalysis:
    warnings = list(draft.warnings)
    index_to_ids: dict[int, list[str]] = {}
    source_statements = _deterministic_analysis(jd_text).requirements
    # A model's omission must not erase a rule-grounded condition or background.
    requirement_by_id = {item.requirement_id: item for item in source_statements}

    def containing_statements(spans: list[EvidenceSpan]) -> list[JDRequirement]:
        # Expand a cited substring to complete source statements. Otherwise a
        # model can cite “项目经验” while silently dropping “者优先”.
        return [statement for statement in source_statements
                if any(source.start < span.end and source.end > span.start
                       for source in statement.evidence_spans for span in spans)]

    for index, item in enumerate(draft.requirements):
        spans = [span for value in item.evidence_spans
                 if (span := _find_span(jd_text, value)) is not None]
        if not spans:
            warnings.append(f"dropped_ungrounded_requirement:{index}")
            continue
        supported = _requirement_supported(item.text, spans)
        if not supported:
            # Never preserve a model paraphrase that the cited source cannot
            # support. The exact cited span is still a valid requirement
            # candidate, so normalize the text to that span instead of losing
            # recall. Downstream hard gates independently verify its wording.
            warnings.append(f"normalized_requirement_to_evidence:{index}")
        if any(not any(term_in_text(span.text, value) for span in spans)
               for value in item.alternatives):
            warnings.append(f"dropped_unsupported_alternative:{index}")
        grounded = containing_statements(spans)
        index_to_ids[index] = [statement.requirement_id for statement in grounded]
        for statement in grounded:
            # Models may add semantic content when lexical rules cannot name
            # it. Clear source roles and modifiers retain deterministic authority.
            if supported and len(grounded) == 1 and statement.role in {"requirement", "responsibility"}:
                inferred = item.content_tags or (
                    [item.kind] if item.kind in {"skill", "experience"} else []
                )
                tags = [tag for tag in [*statement.content_tags, *inferred] if tag != "other"]
                requirement_by_id[statement.requirement_id] = statement.model_copy(update={
                    "content_tags": list(dict.fromkeys(tags)) or ["other"],
                })
    requirements = list(requirement_by_id.values())
    valid_ids = {item.requirement_id for item in requirements}
    keywords: list[JDKeyword] = []
    seen: set[str] = set()
    for index, item in enumerate(draft.keywords):
        spans = [span for value in item.evidence_spans
                 if (span := _find_span(jd_text, value)) is not None]
        forms = [value for value in item.surface_forms
                 if _find_term_span(jd_text, value) is not None]
        requirement_ids = [value for i in item.requirement_indexes
                           for value in index_to_ids.get(i, [])]
        requirement_ids.extend(
            statement.requirement_id for statement in requirements
            if any(term_in_text(statement.text, form) for form in forms)
        )
        requirement_ids = list(dict.fromkeys(
            value for value in requirement_ids if any(
                statement.requirement_id == value
                and any(term_in_text(statement.text, form) for form in forms)
                for statement in requirements
            )
        ))
        if not spans:
            spans = [span for value in forms
                     if (span := _find_term_span(jd_text, value)) is not None]
        if not spans or not forms:
            warnings.append(f"dropped_ungrounded_keyword:{index}:{item.canonical_name}")
            continue
        canonical = item.canonical_name.strip()
        if not any(term_in_text(span.text, canonical) for span in spans):
            # A free-form canonical name cannot be proven equivalent to a
            # grounded surface form without another semantic model. Preserve
            # the exact surface instead of accepting a hallucinated concept.
            canonical = forms[0]
            warnings.append(f"canonicalized_keyword_to_surface:{index}")
        key = canonical.lower()
        if key in seen:
            continue
        seen.add(key)
        keywords.append(JDKeyword(
            canonical_name=canonical,
            surface_forms=list(dict.fromkeys(forms or [span.text for span in spans])),
            category=item.category, importance=item.importance,
            requirement_ids=[value for value in requirement_ids if value in valid_ids],
            source_roles=list(dict.fromkeys(
                value.role for value in requirements if value.requirement_id in requirement_ids
            )),
            evidence_spans=spans,
        ))
    title0, company0, location0, job_type0 = _field_fallback(jd_text)

    def grounded_field(name: str, candidate: str, fallback: str) -> str:
        value = str(candidate or "").strip()
        if not value:
            return fallback
        if _find_span(jd_text, value) is not None:
            return value
        warnings.append(f"dropped_ungrounded_field:{name}")
        return fallback

    grounded_responsibilities = [item.text for item in requirements if item.role == "responsibility"]
    return JDAnalysis(
        input_hash=_input_hash(jd_text), source="llm", model=model,
        title=grounded_field("title", draft.title, title0),
        company=grounded_field("company", draft.company, company0),
        location=grounded_field("location", draft.location, location0),
        job_type=grounded_field("job_type", draft.job_type, job_type0),
        responsibilities=list(dict.fromkeys(grounded_responsibilities)),
        requirements=requirements, keywords=keywords,
        warnings=list(dict.fromkeys(warnings)),
    )


def _resolved_model() -> str:
    try:
        from day1_api_starter import load_local_env
        load_local_env()
    except Exception:
        pass
    explicit = os.environ.get("JD_ANALYSIS_MODEL", "").strip()
    if explicit:
        return explicit
    try:
        from day1_api_starter import get_llm_config
        return str((get_llm_config() or {}).get("model") or "")
    except Exception:
        return ""


def _cache_path(jd_text: str, model: str, cache_dir: str | Path | None) -> Path:
    base = Path(cache_dir) if cache_dir is not None else (
        Path(__file__).resolve().parent / ".offerclaw" / "cache" / "jd_analysis"
    )
    key = hashlib.sha256(
        f"{_input_hash(jd_text)}|{JD_ANALYSIS_SCHEMA_VERSION}|"
        f"{JD_ANALYZER_VERSION}|{model}".encode("utf-8")
    ).hexdigest()
    return base / f"{key}.json"


def _cache_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _CACHE_LOCKS_GUARD:
        return _CACHE_LOCKS.setdefault(key, threading.Lock())


def _load_cache(path: Path) -> JDAnalysis | None:
    try:
        value = JDAnalysis.model_validate_json(path.read_text(encoding="utf-8"))
        return value.model_copy(update={
            "source": "cache",
            "warnings": list(value.warnings) + [f"cached_from:{value.source}"],
        })
    except Exception:
        return None


def _save_cache(path: Path, analysis: JDAnalysis) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(
            f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        temporary.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
        os.replace(temporary, path)
    except Exception:
        pass


def _shadow_log(jd_text: str, deterministic: JDAnalysis,
                intelligent: JDAnalysis | None, meta: StructuredCallMeta) -> None:
    try:
        path = Path(__file__).resolve().parent / ".offerclaw" / "jd_analysis_shadow.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "input_hash": _input_hash(jd_text),
            "deterministic_requirements": len(deterministic.requirements),
            "deterministic_keywords": len(deterministic.keywords),
            "intelligent_requirements": len(intelligent.requirements) if intelligent else 0,
            "intelligent_keywords": len(intelligent.keywords) if intelligent else 0,
            "schema_valid": intelligent is not None,
            "repair_used": meta.repair_used,
            "errors": meta.errors,
            "model": meta.model,
            "gateway": meta.gateway,
            "reasoning_effort": meta.reasoning_effort,
            "structured_output_mode": meta.structured_output_mode,
            "json_capability": meta.json_capability,
            "queue_ms": round(meta.planner_queue_ms, 1),
            "provider_ms": round(meta.planner_provider_ms, 1),
            "wall_ms": round(meta.planner_wall_ms, 1),
            "deadline_ms": round(meta.planner_deadline_ms, 1),
            "timeout_stage": meta.planner_timeout_stage,
            "late_response": meta.planner_late_response,
            "circuit_state": meta.planner_circuit_state,
            "prompt_tokens": meta.prompt_tokens,
            "completion_tokens": meta.completion_tokens,
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


def analyze_jd(jd_text: str, *, mode: str | None = None,
               model: str | None = None, cache_dir: str | Path | None = None,
               caller: TextCaller | None = None) -> JDAnalysis:
    """Analyze one JD once and return a source-grounded, versioned contract."""
    # Offsets always refer to the caller's original input, including whitespace.
    text = jd_text or ""
    deterministic = _deterministic_analysis(text)
    # Deployments enable shadow explicitly; library consumers stay deterministic.
    selected_mode = (mode or os.environ.get("JD_ANALYZER_MODE", "deterministic")).strip().lower()
    if selected_mode not in {"deterministic", "shadow", "intelligent"}:
        selected_mode = "deterministic"
    if selected_mode == "deterministic" or not text:
        return deterministic
    route_model = model if model is not None else _resolved_model()
    if not route_model and caller is None:
        return deterministic.model_copy(update={
            "warnings": deterministic.warnings + ["llm_unavailable:no_model"],
        })
    cache_path = _cache_path(text, route_model or "injected", cache_dir)
    # Keyed single-flight: callers analyzing the same JD in one process share
    # the first result. The cache is rechecked after acquiring the lock.
    with _cache_lock(cache_path):
        cached = _load_cache(cache_path)
        if cached is not None:
            if selected_mode == "shadow":
                _shadow_log(text, deterministic, cached, StructuredCallMeta(model=route_model))
                return deterministic.model_copy(update={
                    "warnings": deterministic.warnings + ["shadow_candidate_from_cache"],
                })
            return cached
        draft, meta = call_structured(
            _JDAnalysisDraft, _analysis_messages(text), model=route_model or None,
            timeout_seconds=float(os.environ.get("JD_ANALYSIS_TIMEOUT_SECONDS", "30") or 30),
            max_tokens=3500, repair=True, caller=caller,
            reasoning_effort=os.environ.get(
                "JD_ANALYSIS_REASONING_EFFORT", "low"
            ).strip() or None,
            lane="shadow" if selected_mode == "shadow" else "online",
        )
        intelligent = _ground_draft(text, draft, model=route_model) if draft is not None else None
        if intelligent is not None:
            _save_cache(cache_path, intelligent)
    if selected_mode == "shadow":
        _shadow_log(text, deterministic, intelligent, meta)
        return deterministic.model_copy(update={
            "warnings": deterministic.warnings + [
                "shadow_candidate_valid" if intelligent else "shadow_candidate_invalid"
            ],
        })
    if intelligent is None:
        return deterministic.model_copy(update={
            "warnings": deterministic.warnings + [
                "llm_fallback:" + (",".join(meta.errors) or "unknown")
            ],
        })
    return intelligent


def legacy_to_analysis(jd_text: str, legacy: dict[str, Any] | None) -> JDAnalysis:
    """One-cycle checkpoint adapter. New checkpoints must store jd_analysis only."""
    if not legacy:
        return _deterministic_analysis(jd_text)
    deterministic = _deterministic_analysis(jd_text)
    names = [str(item) for item in legacy.get("keywords", []) if str(item).strip()]
    existing = {item.canonical_name.lower() for item in deterministic.keywords}
    keywords = list(deterministic.keywords)
    warnings = list(deterministic.warnings) + ["adapted_from_legacy_jd_struct"]
    for name in names:
        if name.lower() in existing:
            continue
        span = _find_span(jd_text, name)
        if span is None:
            warnings.append(f"legacy_keyword_dropped_ungrounded:{name}")
            continue
        keywords.append(JDKeyword(
            canonical_name=name, surface_forms=[span.text], category="legacy",
            importance=0.35, evidence_spans=[span],
        ))
    return deterministic.model_copy(update={
        "source": "legacy", "keywords": keywords, "warnings": warnings,
    })


def parse_jd(jd_text: str, *, use_llm: bool = False) -> dict[str, Any]:
    """Deprecated six-key adapter kept for one compatibility cycle."""
    analysis = analyze_jd(jd_text, mode="intelligent" if use_llm else "deterministic")
    return {
        "hard_requirements": [item.text for item in analysis.requirements
                              if item.kind == "hard" and item.modality == "required"],
        "nice_to_have": [item.text for item in analysis.requirements
                         if item.modality == "preferred"],
        "keywords": analysis.keyword_names(),
        "responsibilities": list(analysis.responsibilities),
        "title": analysis.title,
        "_source": analysis.source,
    }
