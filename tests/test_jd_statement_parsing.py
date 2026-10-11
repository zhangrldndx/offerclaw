"""Regression cases for statement boundaries and orthogonal JD labels."""
import json

import pytest

from jd_parser import JDAnalysis, analyze_jd
from match_job import run_match, soft_programming_language, soft_project_fit, soft_skill_overlap
from semantic_matcher import align_requirements


def _profile(**overrides):
    profile = {
        "学历": "专科", "专业": "软件工程", "项目数量": 1, "实习数量": 0,
        "英语自评": 1, "可接受地域": ["上海"], "明确不做": ["Go"],
        "方向优先级": ["Python 后端"], "会用技能": ["Python"],
        "熟练技能": [], "项目技能": [],
    }
    profile.update(overrides)
    return profile


def test_same_line_sentences_keep_required_and_preferred_conditions_separate():
    jd = (
        "工作职责：\n负责知识库开发。持续优化检索质量。\n"
        "任职要求：\n本科及以上学历。熟悉 Python。具有 RAG 项目经验者优先。"
    )
    analysis = analyze_jd(jd, mode="deterministic")
    assert [item.text for item in analysis.requirements] == [
        "负责知识库开发。", "持续优化检索质量。", "本科及以上学历。",
        "熟悉 Python。", "具有 RAG 项目经验者优先。",
    ]
    assert [item.modality for item in analysis.requirements[-3:]] == [
        "required", "required", "preferred",
    ]
    report = run_match(_profile(), jd, jd_analysis=analysis.model_dump(mode="json"))
    assert next(item for item in report.hard_gate if item.name == "学历").status == "✗"


@pytest.mark.parametrize("separator", ["；", ";", "，", ", "])
def test_independent_clauses_do_not_share_a_preferred_modifier(separator):
    jd = f"任职要求：熟悉 Python{separator}有 RAG 项目经验者优先。"
    items = analyze_jd(jd, mode="deterministic").requirements
    assert len(items) == 2
    assert [item.modality for item in items] == ["required", "preferred"]


def test_inline_numbered_items_and_headings_are_separate_statements():
    jd = "工作职责：1. 开发接口 2. 维护服务 任职要求：1. 本科及以上学历 2. 熟悉 Python"
    items = analyze_jd(jd, mode="deterministic").requirements
    assert [item.text for item in items] == [
        "开发接口", "维护服务", "本科及以上学历", "熟悉 Python",
    ]
    assert [item.role for item in items] == [
        "responsibility", "responsibility", "requirement", "requirement",
    ]


def test_versions_parentheses_and_alternatives_are_not_split():
    jd = (
        "任职要求：熟悉 Python 3.12 或 Java（至少一种）；"
        "掌握 .NET、C++ 或 C#；了解 HTTP（包括请求、响应；缓存）。"
    )
    items = analyze_jd(jd, mode="deterministic").requirements
    assert len(items) == 3
    assert "Python 3.12 或 Java（至少一种）" in items[0].text
    assert items[0].modality == "alternative"
    assert items[0].alternatives
    assert ".NET、C++ 或 C#" in items[1].text
    assert "（包括请求、响应；缓存）" in items[2].text


def test_background_unknown_and_unheaded_candidate_requirements_are_preserved():
    jd = (
        "岗位名称：Python 后端工程师\n"
        "团队使用 Go 构建金融平台。我们为金融机构提供服务。\n"
        "每周三举行读书活动。\n候选人必须熟悉 Python。"
    )
    items = analyze_jd(jd, mode="deterministic").requirements
    assert [item.role for item in items] == [
        "background", "background", "unknown", "requirement",
    ]
    assert [item.modality for item in items[:2]] == ["context", "context"]
    assert items[-1].modality == "required"


def test_role_content_and_modality_preserve_all_aspects():
    jd = (
        "岗位职责：负责使用 Python 开发接口。\n"
        "任职要求：有 Python 项目经验者优先。"
    )
    duty, preferred = analyze_jd(jd, mode="deterministic").requirements
    assert duty.role == "responsibility"
    assert "skill" in duty.content_tags
    assert preferred.role == "requirement"
    assert {"skill", "experience"} <= set(preferred.content_tags)
    assert preferred.modality == "preferred"


def test_offsets_point_into_unmodified_input_even_for_repeated_sentences():
    jd = "  \r\n任职要求：\r\n- 熟悉 Python。熟悉 Python。\r\n"
    items = analyze_jd(jd, mode="deterministic").requirements
    assert len(items) == 2
    starts = [item.evidence_spans[0].start for item in items]
    assert starts[0] != starts[1]
    assert items[0].requirement_id != items[1].requirement_id
    for item in items:
        for span in item.evidence_spans:
            assert jd[span.start:span.end] == span.text == item.text


def test_background_technology_does_not_drive_hard_or_soft_matching():
    jd = (
        "岗位名称：Python 后端工程师\n"
        "团队介绍：团队目前有 3 年以上经验的工程师，技术栈包括 Go 和 Java。\n"
        "任职要求：熟悉 Python。"
    )
    analysis = analyze_jd(jd, mode="deterministic").model_dump(mode="json")
    report = run_match(_profile(项目数量=0), jd, jd_analysis=analysis)
    assert all(item.status != "✗" for item in report.hard_gate
               if item.name in {"经验", "技术主线"})
    assert soft_skill_overlap(_profile(会用技能=["Go", "Java"]), jd, analysis).status == "未命中"
    assert soft_project_fit(_profile(项目技能=["Go", "Java"]), jd, analysis).status != "命中"
    keyword = next(item for item in analysis["keywords"] if item["canonical_name"] == "Go")
    related = [item for item in analysis["requirements"]
               if item["requirement_id"] in keyword["requirement_ids"]]
    assert related and all(item["role"] == "background" for item in related)


def test_legacy_preferred_experience_still_requires_experience_evidence(tmp_path):
    jd = "任职要求：有 Python 项目经验者优先。"
    data = analyze_jd(jd, mode="deterministic").model_dump(mode="json")
    # An old checkpoint has only the mixed, single kind field.
    for item in data["requirements"]:
        item.pop("role", None)
        item.pop("source_section", None)
        item.pop("content_tags", None)
    restored = JDAnalysis.model_validate(data)
    requirement = restored.requirements[0]
    assert requirement.role == "requirement"
    assert requirement.source_section == "unknown"
    assert {"skill", "experience"} <= set(requirement.content_tags)
    profile = _profile(_evidence_catalog=[{
        "evidence_id": "skill_python", "evidence_type": "declared_skill",
        "source_ref": "profile:skills", "text": "Python",
    }])
    payload = json.dumps({"alignments": [{
        "requirement_id": requirement.requirement_id,
        "relation": "direct", "evidence_ids": ["skill_python"], "rationale": "相关技能",
    }]}, ensure_ascii=False)
    assessment = align_requirements(
        profile, data, model="fake", cache_dir=tmp_path,
        caller=lambda *_args: payload,
    )
    assert assessment.alignments[0].relation == "partial"


def test_intelligent_parse_uses_full_statement_when_model_omits_preferred_suffix(tmp_path):
    jd = "团队介绍：团队使用 Go。\n任职要求：有 Python 项目经验者优先。"
    payload = json.dumps({
        "requirements": [{
            "text": "Python 项目经验", "kind": "experience", "modality": "required",
            "priority": 0.9, "evidence_spans": ["Python 项目经验"],
        }], "keywords": [],
    }, ensure_ascii=False)
    analysis = analyze_jd(
        jd, mode="intelligent", model="fake", cache_dir=tmp_path,
        caller=lambda *_args: payload,
    )
    item = next(item for item in analysis.requirements if "Python" in item.text)
    assert item.text == "有 Python 项目经验者优先。"
    assert item.modality == "preferred"
    assert {"skill", "experience"} <= set(item.content_tags)
    assert any(item.role == "background" for item in analysis.requirements)


def test_teamwork_is_a_candidate_skill_and_not_team_background():
    analysis = analyze_jd("任职要求：具备沟通能力；团队协作能力强。", mode="deterministic")
    assert all(item.role == "requirement" for item in analysis.requirements)


def test_named_technology_in_experience_does_not_require_a_skill_whitelist():
    analysis = analyze_jd("任职要求：有 Nebula 项目经验者优先。", mode="deterministic")
    assert {"skill", "experience"} <= set(analysis.requirements[0].content_tags)


def test_background_keyword_without_model_links_cannot_become_a_skill(tmp_path):
    jd = "团队介绍：团队使用 Go。\n任职要求：熟悉 Python。"
    payload = json.dumps({
        "requirements": [], "keywords": [{
            "canonical_name": "Go", "surface_forms": ["Go"], "category": "technology",
            "importance": 1, "requirement_indexes": [], "evidence_spans": ["Go"],
        }],
    }, ensure_ascii=False)
    analysis = analyze_jd(
        jd, mode="intelligent", model="unlinked", cache_dir=tmp_path,
        caller=lambda *_args: payload,
    ).model_dump(mode="json")
    assert soft_skill_overlap(_profile(会用技能=["Go"]), jd, analysis).status == "未命中"


def test_background_keywords_are_excluded_from_resume_coverage():
    from resume_critic import keyword_coverage

    analysis = analyze_jd("团队介绍：团队使用 Go。\n任职要求：熟悉 Python。", mode="deterministic")
    coverage = keyword_coverage("Python", analysis.model_dump(mode="json")["keywords"])
    assert "Go" not in coverage["miss"]


@pytest.mark.parametrize("jd", [
    "## 任职要求：熟悉 Python。",
    "岗位名称：工程师 工作职责：负责开发接口。任职要求：熟悉 Python。",
])
def test_inline_headings_after_markdown_or_metadata_do_not_hide_requirements(jd):
    items = analyze_jd(jd, mode="deterministic").requirements
    assert any(item.text == "熟悉 Python。" and item.role == "requirement" for item in items)


def test_product_design_ability_is_a_requirement_not_company_background():
    items = analyze_jd("任职要求：产品设计能力强；团队合作精神良好。", mode="deterministic").requirements
    assert all(item.role == "requirement" and "skill" in item.content_tags for item in items)


def test_long_background_is_retained_without_arbitrary_truncation():
    background = "我们为客户提供软件服务" * 130
    jd = "团队介绍：" + background
    items = analyze_jd(jd, mode="deterministic").requirements
    assert len(items) == 1
    assert items[0].text == background
    assert items[0].role == "background"


def test_model_content_labels_can_enrich_a_grounded_but_unrecognized_capability(tmp_path):
    jd = "任职要求：服务端性能调优。"
    payload = json.dumps({"requirements": [{
        "text": "服务端性能调优。", "kind": "skill", "role": "requirement",
        "content_tags": ["skill"], "modality": "required", "priority": 0.8,
        "evidence_spans": ["服务端性能调优。"],
    }]}, ensure_ascii=False)
    item = analyze_jd(
        jd, mode="intelligent", model="content", cache_dir=tmp_path,
        caller=lambda *_args: payload,
    ).requirements[0]
    assert item.content_tags == ["skill"]


def test_model_skill_tag_does_not_disappear_when_rules_already_find_experience(tmp_path):
    jd = "任职要求：具备服务端性能调优经验。"
    payload = json.dumps({"requirements": [{
        "text": "具备服务端性能调优经验。", "kind": "experience", "role": "requirement",
        "content_tags": ["skill", "experience"], "modality": "required", "priority": 0.8,
        "evidence_spans": ["具备服务端性能调优经验。"],
    }]}, ensure_ascii=False)
    item = analyze_jd(
        jd, mode="intelligent", model="multi-content", cache_dir=tmp_path,
        caller=lambda *_args: payload,
    ).requirements[0]
    assert {"skill", "experience"} <= set(item.content_tags)


def test_column_names_inside_parentheses_do_not_change_sentence_role():
    jd = "工作职责：负责维护文档（含 工作职责：示例；要求：示例）。"
    items = analyze_jd(jd, mode="deterministic").requirements
    assert len(items) == 1
    assert items[0].role == "responsibility"
    assert items[0].text == "负责维护文档（含 工作职责：示例；要求：示例）。"


def test_preamble_is_not_guessed_as_job_title_or_work_location():
    jd = "团队使用 Go 为北京客户构建系统。\n任职要求：熟悉 Python。"
    analysis = analyze_jd(jd, mode="deterministic")
    report = run_match(_profile(), jd, jd_analysis=analysis.model_dump(mode="json"))
    assert analysis.title != "团队使用 Go 为北京客户构建系统。"
    assert analysis.location != "北京"
    assert all(item.status != "✗" for item in report.hard_gate
               if item.name in {"技术主线", "地域"})


def test_duties_heading_keeps_candidate_wording_as_a_duty():
    jd = "工作职责：负责接口开发。必须有相关项目经验。候选人需掌握 Java。"
    analysis = analyze_jd(jd, mode="deterministic")
    assert [item.role for item in analysis.requirements] == ["responsibility"] * 3
    assert all(item.source_section == "responsibilities" for item in analysis.requirements)
    assert analysis.requirements[1].kind == "responsibility"
    report = run_match(_profile(项目数量=0), jd, jd_analysis=analysis.model_dump(mode="json"))
    assert next(item for item in report.hard_gate if item.name == "经验").status != "✗"


def test_explicit_sections_control_roles_and_keep_source_offsets():
    jd = (
        "团队介绍：候选人必须熟悉 Go。团队使用 Java。\n"
        "工作职责：必须掌握 Java。\n"
        "任职要求：团队使用 Python。\n"
        "加分项：负责接口开发。"
    )
    items = analyze_jd(jd, mode="deterministic").requirements
    assert [item.role for item in items] == [
        "background", "background", "responsibility", "requirement", "requirement",
    ]
    assert [item.source_section for item in items] == [
        "background", "background", "responsibilities", "requirements", "preferred",
    ]
    for item in items:
        span = item.evidence_spans[0]
        assert jd[span.start:span.end] == span.text == item.text


def test_intelligent_grounding_keeps_heading_role_over_model_claim(tmp_path):
    jd = "工作职责：候选人必须掌握 Java。\n任职要求：团队使用 Python。"
    payload = json.dumps({"requirements": [{
        "text": "候选人必须掌握 Java。", "kind": "skill", "role": "requirement",
        "content_tags": ["skill"], "modality": "required", "priority": 0.9,
        "evidence_spans": ["必须掌握 Java"],
    }, {
        "text": "团队使用 Python。", "kind": "skill", "role": "background",
        "content_tags": ["skill"], "modality": "context", "priority": 0.2,
        "evidence_spans": ["团队使用 Python"],
    }]}, ensure_ascii=False)
    items = analyze_jd(
        jd, mode="intelligent", model="section-role", cache_dir=tmp_path,
        caller=lambda *_args: payload,
    ).requirements
    assert [(item.role, item.source_section) for item in items] == [
        ("responsibility", "responsibilities"), ("requirement", "requirements"),
    ]
    assert all(jd[item.evidence_spans[0].start:item.evidence_spans[0].end] == item.text for item in items)


def test_alternative_skill_group_is_covered_by_one_option():
    jd = "岗位职责：负责 Java 服务开发。\n任职要求：掌握 Python 或 Java 任意一种。"
    analysis = analyze_jd(jd, mode="deterministic").model_dump(mode="json")
    assert analysis["requirements"][0]["role"] == "responsibility"
    assert analysis["requirements"][1]["modality"] == "alternative"
    result = soft_skill_overlap(_profile(), jd, analysis)
    assert result.status == "命中"
    assert "Python" in result.reason
    assert soft_programming_language(_profile(), jd).status == "命中"


def test_alternative_skill_group_does_not_require_every_keyword():
    jd = "任职要求：掌握 Python 或 Java 任意一种。"
    analysis = analyze_jd(jd, mode="deterministic").model_dump(mode="json")
    result = soft_skill_overlap(_profile(), jd, analysis)
    assert result.status == "命中"
    assert "100%" in result.reason


def test_alternative_groups_are_assessed_separately():
    jd = "任职要求：掌握 Python 或 Java 任意一种。熟悉 Docker 或 Kubernetes 任意一种。"
    analysis = analyze_jd(jd, mode="deterministic").model_dump(mode="json")
    result = soft_skill_overlap(_profile(), jd, analysis)
    assert result.status == "部分命中"
    assert "100%" not in result.reason


def test_alternative_group_uses_source_condition_when_keywords_are_incomplete():
    jd = "任职要求：掌握 Python 或 Java 任意一种。"
    analysis = analyze_jd(jd, mode="deterministic").model_dump(mode="json")
    analysis["keywords"] = [item for item in analysis["keywords"]
                            if item["canonical_name"] == "Java"]
    result = soft_skill_overlap(_profile(), jd, analysis)
    assert result.status == "命中"
    assert "Python" in result.reason


@pytest.mark.parametrize("condition", [
    "掌握 Python/Java 任意一种。",
    "掌握 Python、Java 至少一种。",
])
def test_explicit_choice_without_or_is_one_requirement(condition):
    jd = f"任职要求：{condition}"
    analysis = analyze_jd(jd, mode="deterministic").model_dump(mode="json")
    item = analysis["requirements"][0]
    assert item["modality"] == "alternative"
    assert len(item["alternatives"]) == 2
    assert soft_skill_overlap(_profile(), jd, analysis).status == "命中"


def test_preferred_choice_is_still_one_group():
    jd = "加分项：熟悉 Python 或 Java 任意一种优先。"
    analysis = analyze_jd(jd, mode="deterministic").model_dump(mode="json")
    item = analysis["requirements"][0]
    assert item["modality"] == "preferred"
    assert len(item["alternatives"]) == 2
    result = soft_skill_overlap(_profile(), jd, analysis)
    assert result.status == "部分命中"
    assert "100%" in result.reason


def test_experience_of_team_members_is_background_in_a_team_section():
    jd = "团队介绍：有三年以上经验的工程师负责服务。\n任职要求：熟悉 Python。"
    items = analyze_jd(jd, mode="deterministic").requirements
    assert items[0].role == "background"
    assert items[0].modality == "context"
