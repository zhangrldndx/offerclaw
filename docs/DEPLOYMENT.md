# OfferClaw 部署说明

**主路径（不用容器，2026-12-08 起）**：CI 测试通过后对刚检出的代码做启动冒烟；目标机器上的部署目录是一个单独的 git clone，用 `scripts/deploy_release.py deploy --rev <commit>` 切到这个提交、重启 uvicorn，`/health` 不正常就切回上一个提交再起。见 §9。

**可选：容器部署**（§1–§8）。镜像只装代码和依赖；向量库、模型、日志、凭证全在卷里；单进程 uvicorn，启动时预热模型，`/health` 探活。文件：`Dockerfile`、`.dockerignore`、`docker-compose.yml`、`scripts/deploy_image.py`。这些文件保留可用，但 CI 不再构建镜像、不再推 GHCR。

## 1. 本地用 docker compose 启动

1. 复制 `.env.example` 为 `.env.local`，填 LLM 网关地址与密钥。
2. 准备向量库：已有 `chroma_db/` 直接挂载；没有则 `python rag_ingest.py --rebuild`（宿主机或 `docker compose exec offerclaw` 里跑，需挂 `knowledge_base/`）。
3. `docker compose up -d --build`。首次冷启动从 ModelScope 下载 bge-base-zh-v1.5（约 400 MB）与 bge-reranker-base（约 1.1 GB）到 `offerclaw-models` 卷。轻量验证：`RAG_RERANK=0 docker compose up -d --build`，只加载嵌入。
4. `docker compose ps` 的 health 列变 healthy 后：`curl -s http://127.0.0.1:8000/health`，浏览器打开 `http://127.0.0.1:8000/ui`。
5. `docker compose logs -f offerclaw` 看 JSON 日志，每行带 `request_id`。
6. 宿主机端口用 `OFFERCLAW_HOST_PORT` 改（默认 8000，本机同时直跑 `rag_api` 时可设 18000）；上线哪个镜像由 `OFFERCLAW_IMAGE` 决定（默认 `offerclaw:local`），按版本部署与回滚见 §9。

优先级：compose 的 `environment` 高于挂载的 `.env.local`（`rag_api.py` 用 `setdefault` 读它）。本机 `.env.local` 里 `EMBEDDING_MODEL`、`RAG_RERANK_MODEL` 指向 Windows 绝对路径，compose 已用模型 ID 覆盖，否则容器内预热会失败。

## 2. 镜像里有什么、卷里有什么

| 位置 | 内容 | 为什么这样分 |
|---|---|---|
| 镜像 | 源码、`static/`、`config/`、`profiles/` 公开夹具、`/opt/venv`（CPU 版 torch + requirements） | 只随代码版本变，可复现、可回滚 |
| 卷 `offerclaw-models` → `/models` | ModelScope / HuggingFace 缓存 | 1.5 GB 且与代码无关，改代码不该重下 |
| `./chroma_db` | Chroma（SQLite + HNSW 段文件） | 数据资产，重建要重新嵌入 3k 块 |
| `./logs` | `api.log`、`llm_usage.jsonl`、`logs/memory/memory.sqlite3` | 记忆层与用量台账要跨重启 |
| `./.offerclaw` | `career_threads.sqlite3`、checkpoints、判据/路由缓存 | Agent 人工审批线程要重启可恢复 |
| `./knowledge_base` | 知识库原文 | 私有数据，入库与预览都读它 |
| `./.env.local`（只读） | 密钥 | 凭证不进镜像、不进日志 |

多阶段构建：builder 装 build-essential 并把依赖装进 `/opt/venv`，runtime 只拷这个目录。torch 先从 PyTorch CPU 源单独装，避免 PyPI 默认拉 2 GB CUDA 轮子。运行用户 `offerclaw`（uid 10001）；Linux 上 bind 卷需 `chown 10001`，Docker Desktop 不用。`.dockerignore` 排除了全部运行态目录和个人 md 文件，镜像默认无个人数据，画像回退到 `profiles/p1_demo_ai.json`。增量入库会调用 `.venv/bin/python`，镜像里用符号链接指向 `/opt/venv`。

## 3. 环境变量

| 变量 | 默认 | 作用 | 读取处 |
|---|---|---|---|
| `OPENAI_API_KEY` `OPENAI_BASE_URL` `LLM_MODEL` `RAG_SYNTH_MODEL` `LLM_TIMEOUT` | 见 `.env.example` | LLM 网关与模型 | `day1_api_starter.py` |
| `EMBEDDING_PROVIDER` `EMBEDDING_MODEL` `EMBEDDING_DIMENSIONS` `RAG_COLLECTION_NAME` | local / bge-base-zh-v1.5 / 768 / 由前三者推导 | 本地嵌入与集合名，预热要求 local | `rag_tools.py` |
| `RAG_RERANK` `RAG_RERANK_MODEL` `RAG_RERANK_MAX_SEQ` | 1 / bge-reranker-base / 空 | 精排开关与模型 | `rag_rerank.py` |
| `RAG_MODE` `RAG_ANSWERABILITY_MODE` `STRUCTURED_LLM_RESPONSE_FORMAT` | quality / teacher / prompt_only | 质量档、判据门、结构化输出 | `rag_mode.py` `rag_answerability.py` `structured_llm.py` |
| `OFFERCLAW_QUERY_SERVICE` | 镜像设 1 | lifespan 里预热嵌入与精排 | `rag_api.py` |
| `OFFERCLAW_QUERY_WORKERS` `OFFERCLAW_QUERY_QUEUE` `OFFERCLAW_QUERY_TIMEOUT_SECONDS` | 4 / 8 / 180 | 查询线程池、排队上限、总时限 | `query_service.py` |
| `OFFERCLAW_MEMORY_DIR` `OFFERCLAW_CHECKPOINT_DIR` `OFFERCLAW_AGENT_THREAD_TTL_DAYS` | `logs/memory` / `.offerclaw/checkpoints` / 30 | 记忆层目录、流程检查点、启动清理阈值 | `memory_store.py` `career_flow.py` `rag_api.py` |
| `OFFERCLAW_TORCH_DEVICE` | 镜像设 cpu | 跳过 GPU/MPS 探测 | `rag_tools.py` `rag_rerank.py` |
| `OFFERCLAW_HOST` `OFFERCLAW_PORT` | 127.0.0.1 / 8000 | 仅 `python rag_api.py` 直跑生效；容器走 uvicorn CLI | `rag_api.py` |
| `OFFERCLAW_WECHAT_QUERY_TOKEN_FILE` | `~/.offerclaw-runtime/wechat-query.token` | 内部就绪接口的 token | `rag_api.py` |
| `MODELSCOPE_CACHE` `HF_HOME` `HF_ENDPOINT` | 镜像设 `/models/...` | 库级变量（modelscope、huggingface_hub），决定模型落盘与镜像源 | 第三方库 |

## 4. 健康与就绪

- 存活：`GET /health` 恒返回 200；body 的 `status` 在集合有记录且 LangGraph SQLite 检查点可导入时为 healthy，否则 degraded。它不调 LLM，LLM 网关故障不会把进程判死。HEALTHCHECK 和 compose 只看 HTTP 200。
- 就绪：`GET /ready` 检查知识库有记录、Agent 的 SQLite 检查点依赖可加载，以及启用时的查询运行时已预热。全部满足返回 200，否则返回 503，响应里的 `unready` 给出缺失项。探针仅检查本地状态，无需请求模型网关。
- 预热：`OFFERCLAW_QUERY_SERVICE=1` 时 lifespan 等待 `warm_query_runtime()` 完成后再开始监听。详细运行时状态仍由 `/api/internal/wechat-health` 返回，供回环鉴权请求使用。
- `start_period: 180s` 覆盖预热：宿主机直跑只开嵌入实测 30.6 s；WSL 容器里 `RAG_RERANK=1`、挂载本地模型快照时 43.0 s 到 healthy（§7）。冷启动还要下载 1.5 GB 模型，180 s 是留给它的余量。

## 5. 上 Kubernetes 怎么映射

- Deployment 单副本，`strategy: Recreate`：SQLite 与 Chroma 都是单写者，RWO 卷不能被两个 Pod 同时挂。
- startupProbe 对应预热：`httpGet /health`，`failureThreshold 30 × periodSeconds 10`，给冷启动下载加预热 5 分钟，期间不跑 liveness。
- readinessProbe 使用 `GET /ready`，可每 10 秒探测一次。知识库卷缺失或未初始化时暂停接收流量，容器存活探针仍走 `/health`。
- livenessProbe：`/health`，`periodSeconds 30`、`failureThreshold 3`，放宽避免抖动重启。
- ConfigMap 放非密变量（`RAG_RERANK`、`OFFERCLAW_QUERY_*`、`EMBEDDING_*`），Secret 放 `OPENAI_API_KEY` 等，以 env 注入或挂成 `/app/.env.local`。
- HPA 与 `OFFERCLAW_QUERY_WORKERS`：单 Pod 并发上限是 workers 加 queue（默认 12），超出的请求最多等 0.1 s，拿不到名额就立即返回“当前查询繁忙”（`mode: query_busy`；流式接口发 `query_busy` 错误事件），不在服务端长时间排队。HPA 可按 CPU 或自定义指标扩副本，但副本间不共享 chroma_db 和 SQLite，必须先把状态外置（Chroma server、Postgres），在此之前只能垂直扩：调大 workers 与 CPU limit。
- 模型缓存用 PVC 挂 `/models`，可用 initContainer 预下载；或烤进镜像换启动速度，代价是镜像加 1.5 GB。
- resources 参考：requests cpu 2、memory 3Gi，limits memory 6Gi。预热期 CPU 冲高，limit 太紧会拖垮 startupProbe。
- 日志走 stdout JSON（已带 `request_id`）交给 Fluent Bit / Loki；`logs` 卷只为 memory.sqlite3 与用量台账。

## 6. 已知限制

- SQLite 单写（记忆层、Agent 线程、Chroma 自身）：单副本，无热备；多副本前必须外置状态。
- 无鉴权、无限流：只绑回环，对外靠 Ingress 层加认证。
- 只假设 CPU 推理；精排延迟见 README。
- requirements 用 `>=` 未锁版本，生产应用 `pip freeze` 生成锁文件再构建。
- 单 uvicorn worker：进程内持有模型缓存、预热状态与查询线程池，多 worker 会各加载一份模型。
- 镜像解压后约 2.48 GB，其中依赖环境 2.27 GB（大头是 CPU 版 torch）；模型不进镜像，首次启动要下载约 1.5 GB，或挂载本地快照。
- 部署脚本只管单机单服务：没有灰度、没有多机编排；回滚只换镜像，不回滚数据（见 §9）。

## 7. 验证记录

### 2026-12-08：不用容器的部署与回滚演练（Windows 本机）

环境：Windows 11，Python 3.13.7（开发机的解释器环境），`%TEMP%` 下的临时浅克隆作部署目录（没有 `chroma_db/`、`.env.local`、日志等任何真实数据），端口 18080；`OFFERCLAW_QUERY_SERVICE=0 RAG_RERANK=0 LLM_USAGE_LOG=0`（不预热模型、空知识库，与 CI 冒烟同口径）。`/health` 每 2 秒轮询一次，所以下表秒数的粒度是 2 秒。

| 项 | 结果 |
|---|---|
| 启动冒烟 `deploy_release.py smoke`（干净检出，即 CI 的做法） | 1.6 s 到 `/health` 200、`degraded`；`/ready` 503、`["knowledge_base"]`；结束后服务已停 |
| 首次部署 `deploy --rev a4f5191` | 2.2 s，`deployed`；脚本退出后服务仍在运行（`status` 显示 alive、`/health` 200） |
| 升级部署 `deploy --rev origin/main`（含 `git fetch`） | 2.2 s，`deployed`；旧进程已停，新进程在 `a31d70e` 上 `/health` 200 |
| 坏版本演练（`rag_api.py` 第一行抛异常的提交） | 新进程导入即退出 → 脚本打印服务日志末尾 → 切回 `a31d70e` 重启；整次 6.1 s，结果 `rolled_back`，退出码 1；回滚后 `/health` 200 |

演练结束后服务进程已停，临时克隆已删除。三次部署各在 `logs/deploy/deploy_history.jsonl` 留了一行记录（时间、目标与上一版本、结果、耗时）。

### 2026-12-07：WSL2 上真实构建、冒烟、部署与回滚

环境：WSL2 Ubuntu 24.04，Docker Engine 29.1.3（containerd 镜像存储），buildx 0.30.1，Compose 2.40.3。docker.sock 需要 root，命令均经 `sudo` 执行。

| 项 | 结果 |
|---|---|
| 冷构建（无层缓存） | 1,030 s（约 17 分钟），大部分时间在下载 torch 与依赖 |
| 改代码后重建（依赖层命中缓存） | 108.6 s。torch 与 requirements 层全部 CACHED，真正执行的只有拷源码 0.5 s、建目录改属主 10.7 s、导出 2.0 s；其余约 83 s 花在从 `/mnt/c` 读 Dockerfile、`.dockerignore` 和扫描构建上下文（经 9P 挂载的 Windows 盘，慢） |
| 镜像大小 | 压缩内容 715 MB（≈ push / pull 的传输量）；解压后各层合计约 2.48 GB：依赖环境 `/opt/venv` 2.27 GB、源码 68.6 MB、基础镜像约 140 MB。`docker image ls` 显示的磁盘占用 3.19 GB 是 containerd 同时保留压缩层和解压层之和 |
| 冒烟 `deploy_image.py smoke`（不加载模型、空知识库） | 10 s 变 healthy；`/health` 200、`degraded`；`/ready` 503、`["knowledge_base"]`；进程 uid 10001；容器内 SQLite 3.40.1 |
| 首次部署 `deploy_image.py deploy`（`RAG_RERANK=1`，只读挂载本地模型快照，索引为副本） | 43.0 s 到 healthy；`/ready` 200；`POST /api/search` 返回 3 条 |
| 坏版本演练（入口模块导入即抛异常的镜像） | 容器崩溃重启（restarts=2）→ 脚本打印最近日志 → 回滚到上一版；整次操作 47.2 s，退出码 1；回滚后 `/ready` 200、检索正常 |

说明：

- `docker image inspect` 的 `.Size` 口径随存储而变：containerd 镜像存储下是压缩内容大小（冒烟报告里的 `image_size_mb: 715`），经典 overlay2 存储下是解压后大小。GitHub 托管 runner 上的数字可能和本机不同，比较时先看存储类型。
- 容器内 SQLite 是 3.40.1（Debian bookworm），低于记忆层启用 WAL 的门槛 3.51.3（`memory_store.py` 第 91–95 行），所以 `memory.sqlite3` 用 DELETE 日志模式；LangGraph 的 SqliteSaver 在 `setup()` 里自己设 WAL，`career_threads.sqlite3` 仍是 WAL。
- 演练用临时 compose 项目（`-p offerclaw-test` + 覆盖文件，`volumes: !override`），数据目录与索引副本都在 WSL 的 `/tmp` 下；启动前用 `docker compose config` 渲染并检查，确认没有挂载仓库里的真实数据目录。结束后临时容器、镜像、目录均已删除。
- 当时 CI 的 image 任务（构建镜像、容器冒烟、推 GHCR）在 GitHub 上跑通过；2026-12-08 起 CI 改为启动冒烟（§9），不再构建镜像。

### 2026-10-19：宿主机直跑（非容器）

当时本机还没有 Docker，镜像未构建。宿主机直跑同一组启动参数验证预热与探活：Python 3.13.7，`OFFERCLAW_QUERY_SERVICE=1 RAG_RERANK=0 OFFERCLAW_TORCH_DEVICE=cpu`，`uvicorn rag_api:app --port 8765`：

- 启动后 32.5 s `/health` 首次返回 200，`status: healthy`，`collection_records: 3327`，`agent_workflows.status: ready`。
- `/api/internal/wechat-health` 返回 `runtime: {status: ready, embedding: ready, reranker: disabled, elapsed_ms: 30624.4}`。

## 8. openEuler 容器就绪验证（2026-11-20）

从 [openEuler 官方镜像仓库](https://repo.openeuler.org/openEuler-24.03-LTS-SP4/docker_img/x86_64/) 获取镜像并核对 SHA-256。实测环境为 WSL2 上的 Docker、openEuler 24.03 LTS-SP4 用户态、x86_64、Python 3.11.6。容器使用 UID 10001，外网断开，只带 Python 源码和预先下载的依赖。测试使用临时目录和合成数据。

| 场景 | GET /health | GET /ready |
|---|---|---|
| 服务启动，知识库为空 | 200，degraded | 503，knowledge_base |
| 插入一条合成向量记录并重启服务 | 200，healthy | 200，ready |

在已安装 FastAPI、Uvicorn、Requests、ChromaDB、LangGraph 和 langgraph-checkpoint-sqlite 的 Linux 环境，从仓库根目录执行 `python scripts/smoke_deployment_readiness.py` 可复验。脚本会复制应用 Python 文件到临时目录，启动真实 Uvicorn 服务，使用 HTTP 请求断言上述两个状态。实测依赖包括 FastAPI 0.165.0、Uvicorn 0.54.0、ChromaDB 1.5.9、LangGraph 1.2.24 和 langgraph-checkpoint-sqlite 3.1.1。

本次实测覆盖 API 启动、Chroma 持久化、重启和就绪判定，关闭了模型预热。aarch64／鲲鹏真机、完整 Compose 镜像和模型推理属于待验证范围。本机 Windows Anaconda 环境在写入合成向量时出现 Chroma 原生进程异常，复验使用 Linux 容器。

## 9. CI/CD：从提交到部署（不用容器）

| 阶段 | 在哪跑 | 做什么 | 文件 |
|---|---|---|---|
| 提交前 | 本机 pre-push（`git config core.hooksPath .githooks` 激活） | 隐私扫描 + gitleaks 假密钥自检 → ruff → 清空 API key 的 pytest 冒烟 → 改了检索代码且本机有索引时跑 R@1 ≥ 0.83 回归 | `.githooks/pre-push` |
| CI | GitHub Actions，每次 push / PR | gitleaks 历史扫描 → ruff → `tests/` 全量 → `verify_docs.py` → 启动冒烟（对刚检出的代码起一次服务，查 `/health`、`/ready`，再停掉） | `.github/workflows/ci.yml`；`scripts/deploy_release.py smoke` |
| 部署 | 目标机器，人工触发 | 前置检查（部署目录无未提交改动、拉取成功、提交存在）→ 记下上一个版本 → 停旧服务 → 切到目标提交 → requirements.txt 有变化就装依赖 → 起新服务 → 等 `/health` 正常 → 不正常就切回上一个提交再起 | `scripts/deploy_release.py deploy` |

```bash
# 一次性准备：部署目录是单独的 clone，不要用开发目录；.env.local、chroma_db/ 等数据放进去（都被 gitignore，切提交不会动它们）
git clone <repo> /srv/offerclaw
# 每次上线：CI 通过的提交
python scripts/deploy_release.py deploy --app-dir /srv/offerclaw --rev <commit> --port 8000
python scripts/deploy_release.py status --app-dir /srv/offerclaw
```

退出码：0 成功；1 部署失败已回滚（同一提交重部署失败、没有可回滚的版本也是 1）；2 回滚也失败；3 前置检查失败、线上未动；4 冒烟失败。

- 这是**持续交付**：每个提交都经过测试和启动冒烟，上线是一条命令、由人触发。没有做持续部署（测试通过即自动上线），因为没有常驻服务器、灰度和监控。
- 版本就是提交号：提交号对应的代码不会变，回滚就是切回上一个提交再起服务。上一个版本取自 `logs/deploy/state.json` 里最后一次部署的提交（没有记录时取部署目录当前的 HEAD）。
- 服务进程由脚本自己起停：进程号记在 `state.json`，服务输出追加到 `logs/deploy/service.log`，每次部署结果追加一行到 `logs/deploy/deploy_history.jsonl`。`logs/` 被 gitignore，切提交不会碰它。
- 健康判定：`/health` 返回 200 且 `status` 是 `healthy` / `degraded` 才算成功；进程退出立即判失败（不等超时），超时也判失败。
- 回滚只换代码，数据原样保留。新版本若推进了 SQLite 表结构（`memory_store.SCHEMA_VERSION`），回滚前要确认旧代码能读新表，或先备份数据目录。依赖变化时回滚会按旧的 requirements.txt 重装，但 pip 不会主动降级没钉版本的包。
- 单进程、原地重启，切换期间有几秒不可用；要零停机得起两份服务再切流量，当前没做。
