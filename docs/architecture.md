# OfferClaw · 系统架构图

> 本文档描述 OfferClaw 的整体架构、数据流、模块职责。
> 配合 README + docs/RESUME_PROJECT.md 使用。
>
> **2026-10-11 订正说明**：下面的 C4 图和选型表是 v1 阶段画的，几处已与代码不符，以 README 为准：
> - 生成模型：默认是 `day1_api_starter.py` 里的 OpenAI 兼容代理（`127.0.0.1:8080/v1` + `gpt-5.6-terra`），
>   `.env` 可切 DeepSeek / GLM / GPT；GLM-4-Flash 是早期选型。
> - `rag_graph.py` 只登记在 `langgraph.json` 供 LangGraph Studio 演示，不是 API 的编排层；线上问答是
>   `query_service → rag_gate → semantic_query_planner → rag_multi_source`，LangGraph 图在 `career_flow.py`
>   （CareerFlow）和 `career_multi_agent.py`（审批图）。
> - 测试数以 `metrics.json` 的 `pytest` 字段为准（当前 1600+），不是图里的 413。
> - 向量模型以本地 `.env.local` 为准：代码默认本地 bge-base-zh-v1.5（768 维），`.env.example` 示例是百炼 1024 维。

## 1. 顶层架构（C4 Context）

```mermaid
graph TB
    User[👤 求职者<br/>示例用户]
    JVS[JVS Claw 平台<br/>对话入口]
    OC[OfferClaw Agent<br/>本仓库]
    Zhipu[OpenAI 兼容模型网关<br/>默认本机代理 gpt-5.6-terra，可切 DeepSeek/GLM/GPT<br/>嵌入以 .env.local 为准]
    Files[(本地知识库<br/>已批准资料与个人记忆)]
    Chroma[(ChromaDB<br/>派生向量索引)]

    User --对话--> JVS
    JVS --HTTP--> OC
    User --CLI--> OC
    OC <--JWT 鉴权--> Zhipu
    OC --ingest--> Chroma
    OC --query--> Chroma
    Files --rag_ingest.py--> Chroma
```

## 2. 内部模块依赖

```mermaid
graph LR
    subgraph 入口层
        CLI[rag_agent.py<br/>CLI 单次/交互]
        API[rag_api.py<br/>FastAPI + SSE]
        PIPE[pipeline.py<br/>端到端闭环]
        SUM[summary_tool.py<br/>晚间复盘]
    end

    subgraph 编排层
        GRAPH[career_flow.py / career_multi_agent.py<br/>LangGraph：CareerFlow 条件路由图 + 审批图<br/>（rag_graph.py 仅 Studio 演示）]
    end

    subgraph 业务层
        JDP[jd_parser.py<br/>JD 原文证据化要求]
        ALIGN[semantic_matcher.py<br/>要求→画像证据对齐]
        MATCH[match_job.py<br/>三档匹配规则]
        PLAN[plan_gen.py<br/>4 周计划生成]
    end

    subgraph 工具层
        TOOLS[rag_tools.py<br/>JWT/Embedding/Chunk/LLM]
        LOG[logging_utils.py<br/>JSON 日志+request_id]
        DEMO[agent_demo.py<br/>智谱 SDK 雏形]
    end

    subgraph 评估层
        EVAL[eval_rag.py<br/>Recall@K + MRR]
        TESTS[tests/<br/>pytest 用例数见 metrics.json]
    end

    CLI --> TOOLS
    API --> GRAPH
    API --> MATCH
    API --> JDP
    JDP --> ALIGN
    ALIGN --> MATCH
    API --> TOOLS
    API --> LOG
    PIPE --> MATCH
    PIPE --> PLAN
    SUM --> DEMO
    GRAPH --> TOOLS
    PLAN --> DEMO
    EVAL --> TOOLS
    TESTS --> MATCH
    TESTS --> TOOLS
    TESTS --> PIPE
    TESTS --> SUM
```

## 3. RAG 数据流（核心闭环）

```mermaid
sequenceDiagram
    participant U as 用户
    participant API as FastAPI
    participant LG as LangGraph
    participant CDB as ChromaDB
    participant Z as 智谱 API

    U->>API: POST /api/stream {query}
    API->>API: middleware 分配 request_id
    API->>LG: invoke(state)
    LG->>LG: embedding(query) [768-d 本地 bge]
    LG-->>LG: vector
    LG->>CDB: query(vec, top_k=5)
    CDB-->>LG: 5 chunks + metadata
    LG->>LG: build_prompt 注入片段
    LG->>Z: chat/completions stream=True
    Z-->>API: SSE token 流
    API-->>U: SSE: data: {delta: "..."}
    Note over API: 全程结构化 JSON 日志<br/>带 request_id
```

## 4. LangGraph 状态机

```mermaid
stateDiagram-v2
    [*] --> retrieve
    retrieve --> build_prompt: docs ∈ State
    build_prompt --> call_llm: messages ∈ State
    call_llm --> execute_tools: tool_calls?
    call_llm --> [*]: 直接答复
    execute_tools --> call_llm: tool result 注入
```

## 5. 关键技术决策

| 选择 | 理由 |
|------|------|
| 早期：智谱 GLM-4-Flash + 本地 bge-base-zh-v1.5 嵌入；现在：OpenAI 兼容网关（默认 gpt-5.6-terra）+ 可切换的 embedding | 早期看重国产合规、JWT 鉴权清晰；后来统一到 OpenAI 兼容协议，便于一键换模型和做故障转移 |
| ChromaDB（PersistentClient） | 零运维、SQLite 落盘、本地可重放 |
| LangGraph 状态机 | 显式声明 retrieve→prompt→llm→tools；覆盖常见 JD 的调用链路编排要求 |
| FastAPI + SSE | 流式输出对齐 ChatGPT 体验；middleware 统一日志 |
| 规则 + LLM 混合 | semantic_matcher 只对齐 JD 要求与既有证据；match_job 保留硬门槛和三档裁决权 |
| .env.local + .gitignore | 密钥不入 git，跨设备拉取后只需复制 .env.local |

## 6. 评估指标（当前口径）

| 指标 | 数值 | 数据集 |
|------|------|--------|
| Recall@5 | **0.98** (98/100) | 自建 100 题 3 桶集（fact/explain/cross_doc） |
| MRR | **0.922** | 同上 |
| 分桶命中 | R@1 **89%** · R@3 **96%** · R@5 **98%** | 同上 |
| pytest 通过率 | **437 passed / 3 skipped** | tests/ |
| 端到端流水线时延 | ~30s | pipeline.py（含 1 次 LLM 调用） |
| SSE 首 token 时延 | ~1-2s | /api/stream |

> 现场命令输出见 [`docs/verification_report.md`](verification_report.md)。

下一步优化：见 `eval_rag.py` Q6/Q7 miss 案例 → V2 引入 LLM rerank。
