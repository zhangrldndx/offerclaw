# syntax=docker/dockerfile:1.7
# OfferClaw · FastAPI 服务镜像（入口 rag_api:app，uvicorn 单进程）
#
# 分层思路：
#   builder  —— 装编译工具，把依赖装进 /opt/venv（含 CPU 版 torch，避免拉 CUDA 轮子）
#   runtime  —— 只拷 /opt/venv + 源码，非 root 运行；模型缓存 / chroma_db / logs /
#               .offerclaw / knowledge_base 全部是卷，不烤进镜像
#
# 构建：docker build -t offerclaw:local .
# 运行：见 docker-compose.yml 与 docs/DEPLOYMENT.md

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------- builder
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 先单独装 CPU 版 torch：sentence-transformers 依赖 torch，而 PyPI 默认的 Linux 轮子
# 会带整套 CUDA 库（> 2 GB）。镜像里推理走 CPU（与 OFFERCLAW_TORCH_DEVICE=cpu 一致）。
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --index-url ${TORCH_INDEX_URL} torch

# 依赖层单独缓存：requirements.txt 不变就不重装
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ARG APP_UID=10001
ARG APP_GID=10001

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    HOME=/home/offerclaw \
    # 模型缓存统一落在 /models（卷）：ModelScope 优先、HuggingFace 兜底，
    # 与 rag_tools._load_local_model_uncached / rag_rerank._load_reranker 的查找顺序一致
    MODELSCOPE_CACHE=/models/modelscope \
    HF_HOME=/models/huggingface \
    TOKENIZERS_PARALLELISM=false \
    # 容器内没有 GPU/MPS，直接固定 CPU，跳过设备探测
    OFFERCLAW_TORCH_DEVICE=cpu \
    # 监听容器内所有地址；对外暴露由 compose / Service 决定
    OFFERCLAW_HOST=0.0.0.0 \
    OFFERCLAW_PORT=8000 \
    # 启动即预热本地嵌入（和精排，若 RAG_RERANK=1），预热失败则进程不起
    OFFERCLAW_QUERY_SERVICE=1 \
    # 精排默认开；CI / 轻量环境用 RAG_RERANK=0 跳过 1 GB 的 bge-reranker-base
    RAG_RERANK=1

RUN groupadd --gid ${APP_GID} offerclaw \
 && useradd --uid ${APP_UID} --gid ${APP_GID} --create-home --shell /usr/sbin/nologin offerclaw

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=offerclaw:offerclaw . /app

# rag_api.py 的增量入库（/api/kb 上传、经历入库）会 subprocess 调 /app/.venv/bin/python，
# 这里用符号链接指到镜像里的解释器，避免容器内 404 式失败
RUN mkdir -p /app/.venv/bin \
 && ln -s /opt/venv/bin/python /app/.venv/bin/python \
 # 卷挂载点先建好并交给非 root 用户；真正的数据来自 docker-compose.yml 的 volumes
 && mkdir -p /models /app/chroma_db /app/logs /app/.offerclaw /app/knowledge_base \
             /app/plans /app/summaries /app/resume_drafts /app/daily_attachments \
 && chown -R offerclaw:offerclaw /models /app

USER offerclaw

EXPOSE 8000

# 健康探测：/health 恒为 200（body.status 为 healthy / degraded）。
# start-period 给模型预热留时间；预热失败时 uvicorn 根本不会开始监听，探测自然失败。
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD ["python", "-c", "import sys,urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4); sys.exit(0 if r.status == 200 else 1)"]

# 单进程、单 worker：进程内持有模型缓存、预热状态与有界查询线程池（query_service），
# 多 worker 会各自加载一份模型且 SQLite 单写者假设失效。横向扩容靠副本，见 DEPLOYMENT.md。
CMD ["uvicorn", "rag_api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
