#!/usr/bin/env python3
"""OfferClaw 容器冒烟与单机部署（健康检查不过自动回滚）。

两个子命令，CI 和本机用的是同一份代码：

  smoke   起一个一次性容器（不加载模型、知识库为空），等 Docker 健康检查变成
          healthy，再断言：/health 返回 200 且 status 是 healthy/degraded；
          /ready 给出结构化结果（空知识库时应为 503 + unready 列表）；进程不是
          root。最后删掉容器。CI 的镜像任务和本机验证都跑它。

  deploy  单机部署：记下当前在跑的镜像 → 拉新镜像 → docker compose 用新镜像
          重建服务 → 轮询健康状态 → 不健康就用上一个镜像重建（回滚），并以
          非 0 退出。可选 --record 把每次部署结果追加成一行 JSON，便于追溯。

只用标准库。docker.sock 需要 root 的机器（如本机 WSL）整条命令用 sudo 跑：
  sudo python3 scripts/deploy_image.py deploy --image ...

退出码：
  0 成功；1 部署失败但已回滚（或首次部署失败、没有可回滚的版本）；
  2 回滚也失败；3 前置步骤失败（如拉镜像失败，线上没动）；4 冒烟失败。

示例：
  python3 scripts/deploy_image.py smoke --image offerclaw:ci
  python3 scripts/deploy_image.py deploy --image ghcr.io/<owner>/offerclaw:sha-<commit>
  python3 scripts/deploy_image.py deploy --image offerclaw:v2 --no-pull \\
      --compose-file docker-compose.yml --compose-file /tmp/override.yml \\
      --record /tmp/deploy_history.jsonl
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

EXIT_OK = 0
EXIT_ROLLED_BACK = 1
EXIT_ROLLBACK_FAILED = 2
EXIT_PRECONDITION = 3
EXIT_SMOKE_FAILED = 4

IMAGE_ENV = "OFFERCLAW_IMAGE"  # docker-compose.yml: image: ${OFFERCLAW_IMAGE:-offerclaw:local}


@dataclass
class Result:
    returncode: int
    stdout: str = ""
    stderr: str = ""


Runner = Callable[..., Result]  # runner(cmd, env=None) -> Result
HttpGet = Callable[[str], "tuple[int, object]"]


def subprocess_runner(cmd: Sequence[str], env: Optional[dict] = None) -> Result:
    full_env = {**os.environ, **env} if env else None
    proc = subprocess.run(list(cmd), capture_output=True, text=True, env=full_env)
    return Result(proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip())


def urllib_get(url: str, timeout: float = 5.0) -> "tuple[int, object]":
    """GET 一个 URL，返回 (状态码, JSON 或原始文本)。4xx/5xx 也照常返回。"""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    text = raw.decode("utf-8", "replace")
    try:
        return status, json.loads(text)
    except ValueError:
        return status, text


# --------------------------------------------------------------------- 健康状态
@dataclass
class State:
    status: str        # Docker 容器状态：running / exited / restarting / missing ...
    health: str        # 健康检查：healthy / unhealthy / starting / none
    restarts: int = 0

    @property
    def ok(self) -> bool:
        return self.health == "healthy"

    def describe(self) -> str:
        return f"status={self.status} health={self.health} restarts={self.restarts}"


_STATE_FORMAT = ("{{.State.Status}}|"
                 "{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}|"
                 "{{.RestartCount}}")


def container_state(cid: str, runner: Runner) -> State:
    res = runner(["docker", "inspect", "--format", _STATE_FORMAT, cid])
    if res.returncode != 0 or res.stdout.count("|") != 2:
        return State("missing", "none")
    status, health, restarts = res.stdout.strip().split("|")
    try:
        count = int(restarts)
    except ValueError:
        count = 0
    return State(status, health, count)


def wait_healthy(cid: str, *, runner: Runner, sleep: Callable[[float], None],
                 clock: Callable[[], float], timeout: float, interval: float = 5.0) -> State:
    """轮询到 healthy 为止；明确失败（unhealthy/退出/崩溃重启）就提前返回，超时也返回。"""
    deadline = clock() + timeout
    state = container_state(cid, runner)
    while True:
        if state.ok:
            return state
        if state.health == "unhealthy" or state.status in {"exited", "dead", "missing"}:
            return state
        if state.restarts > 0:  # restart: unless-stopped 会把崩溃的容器拉起来，看重启次数即可早判
            return state
        if clock() >= deadline:
            return State(state.status, f"timeout({state.health})", state.restarts)
        sleep(interval)
        state = container_state(cid, runner)


def logs_tail(cid: str, runner: Runner, lines: int = 30) -> str:
    res = runner(["docker", "logs", "--tail", str(lines), cid])
    return "\n".join(x for x in (res.stdout, res.stderr) if x)


# ------------------------------------------------------------------------ smoke
class SmokeError(RuntimeError):
    pass


def smoke(image: str, *, runner: Runner, http_get: HttpGet, sleep, clock,
          port: int = 18000, timeout: float = 240.0, keep: bool = False,
          log: Callable[[str], None] = print) -> dict:
    name = f"offerclaw-smoke-{uuid.uuid4().hex[:8]}"
    run = runner(["docker", "run", "-d", "--name", name,
                  "-p", f"127.0.0.1:{port}:8000",
                  # 不预热模型、不加载 1 GB 精排：CI 里没有模型，也不该为冒烟去下载
                  "-e", "OFFERCLAW_QUERY_SERVICE=0", "-e", "RAG_RERANK=0",
                  image])
    if run.returncode != 0:
        raise SmokeError(f"docker run 失败：{run.stderr or run.stdout}")
    cid = run.stdout.strip().splitlines()[-1]
    report: dict = {"image": image, "container": name}
    try:
        started = clock()
        state = wait_healthy(cid, runner=runner, sleep=sleep, clock=clock, timeout=timeout)
        report["seconds_to_healthy"] = round(clock() - started, 1)
        report["container_state"] = state.describe()
        if not state.ok:
            raise SmokeError(f"容器没有变 healthy（{state.describe()}）\n{logs_tail(cid, runner)}")

        code, body = http_get(f"http://127.0.0.1:{port}/health")
        if code != 200 or not isinstance(body, dict) or body.get("status") not in {"healthy", "degraded"}:
            raise SmokeError(f"/health 异常：{code} {str(body)[:300]}")
        report["health"] = {"code": code, "status": body.get("status")}

        code, body = http_get(f"http://127.0.0.1:{port}/ready")
        if code not in (200, 503) or not isinstance(body, dict) or "unready" not in body:
            raise SmokeError(f"/ready 异常：{code} {str(body)[:300]}")
        report["ready"] = {"code": code, "unready": body.get("unready")}

        uid = runner(["docker", "exec", cid, "id", "-u"]).stdout.strip()
        if not uid or uid == "0":
            raise SmokeError(f"容器进程以 root 运行（uid={uid!r}）")
        report["uid"] = uid

        version = runner(["docker", "exec", cid, "python", "-c",
                          "import sqlite3; print(sqlite3.sqlite_version)"]).stdout.strip()
        report["sqlite_version"] = version
        # .Size 的口径随镜像存储而变：containerd 镜像存储（本机 WSL 的 Docker 29.1.3 即是）
        # 下是压缩后的内容大小，约等于 push/pull 的传输量；经典 overlay2 存储下是解压后的
        # 大小。2026-12-07 实测同一镜像：这里 715 MB；解压后各层合计约 2.48 GB（docker history）；
        # containerd 两份都留，所以 `docker image ls` 的磁盘占用显示 3.19 GB。
        size = runner(["docker", "image", "inspect", "--format", "{{.Size}}", image]).stdout.strip()
        if size.isdigit():
            report["image_size_mb"] = round(int(size) / 1e6)
        log(json.dumps(report, ensure_ascii=False))
        return report
    finally:
        if not keep:
            runner(["docker", "rm", "-f", cid])


# ----------------------------------------------------------------------- deploy
def _compose_base(project: str, compose_files: Sequence[str]) -> list:
    cmd = ["docker", "compose", "-p", project]
    for path in compose_files:
        cmd += ["-f", path]
    return cmd


def _service_container(base: list, service: str, runner: Runner) -> Optional[str]:
    res = runner(base + ["ps", "-q", service])
    ids = [x for x in res.stdout.split() if x] if res.returncode == 0 else []
    return ids[0] if ids else None


def _running_image(cid: Optional[str], runner: Runner) -> Optional[str]:
    if not cid:
        return None
    res = runner(["docker", "inspect", "--format", "{{.Config.Image}}", cid])
    if res.returncode != 0:
        return None
    return res.stdout.strip() or None


def _append_record(path: Optional[str], entry: dict) -> None:
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def deploy(image: str, *, runner: Runner, sleep, clock,
           compose_files: Sequence[str] = ("docker-compose.yml",),
           project: str = "offerclaw", service: str = "offerclaw",
           pull: bool = True, timeout: float = 300.0, interval: float = 5.0,
           record: Optional[str] = None, log: Callable[[str], None] = print) -> int:
    base = _compose_base(project, compose_files)
    started = clock()
    previous = _running_image(_service_container(base, service, runner), runner)
    log(f"[deploy] 当前版本：{previous or '（无，首次部署）'} → 目标版本：{image}")

    def finish(result: str, code: int, **extra) -> int:
        entry = {"time": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                 "image": image, "previous": previous, "result": result,
                 "seconds": round(clock() - started, 1), **extra}
        _append_record(record, entry)
        log(f"[deploy] 结果：{result}（退出码 {code}）")
        return code

    if pull:
        res = runner(["docker", "pull", image])
        if res.returncode != 0:
            log(f"[deploy] 拉镜像失败，线上未改动：{res.stderr or res.stdout}")
            return finish("pull_failed", EXIT_PRECONDITION)

    def bring_up(target: str) -> State:
        res = runner(base + ["up", "-d", "--no-build", service], env={IMAGE_ENV: target})
        if res.returncode != 0:
            log(f"[deploy] compose up 失败：{res.stderr or res.stdout}")
            return State("up_failed", "none")
        cid = _service_container(base, service, runner)
        if not cid:
            return State("missing", "none")
        state = wait_healthy(cid, runner=runner, sleep=sleep, clock=clock,
                             timeout=timeout, interval=interval)
        if not state.ok:
            log(f"[deploy] {target} 不健康（{state.describe()}），最近日志：\n{logs_tail(cid, runner)}")
        return state

    state = bring_up(image)
    if state.ok:
        return finish("deployed", EXIT_OK)
    if not previous or previous == image:
        return finish("failed_no_previous", EXIT_ROLLED_BACK, state=state.describe())

    log(f"[deploy] 回滚到 {previous} ...")
    back = bring_up(previous)
    if back.ok:
        return finish("rolled_back", EXIT_ROLLED_BACK, state=state.describe())
    return finish("rollback_failed", EXIT_ROLLBACK_FAILED,
                  state=state.describe(), rollback_state=back.describe())


# -------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="OfferClaw 容器冒烟（smoke）与单机部署（deploy，健康检查不过自动回滚）")
    sub = ap.add_subparsers(dest="command", required=True)

    sm = sub.add_parser("smoke", help="起一次性容器做冒烟检查，结束后删除")
    sm.add_argument("--image", required=True, help="要检查的镜像，如 offerclaw:ci")
    sm.add_argument("--port", type=int, default=18000, help="宿主机回环端口（默认 18000）")
    sm.add_argument("--timeout", type=float, default=240.0, help="等待 healthy 的秒数")
    sm.add_argument("--keep", action="store_true", help="检查完不删容器（排查用）")

    dp = sub.add_parser("deploy", help="用 docker compose 部署指定镜像，不健康就回滚")
    dp.add_argument("--image", required=True, help="要上线的镜像，如 ghcr.io/<owner>/offerclaw:sha-<commit>")
    dp.add_argument("--compose-file", action="append", dest="compose_files",
                    help="compose 文件，可重复（默认 docker-compose.yml）")
    dp.add_argument("--project-name", default="offerclaw", help="compose 项目名")
    dp.add_argument("--service", default="offerclaw", help="compose 服务名")
    dp.add_argument("--no-pull", action="store_true", help="不拉镜像（本地构建的镜像用）")
    dp.add_argument("--timeout", type=float, default=300.0, help="等待 healthy 的秒数")
    dp.add_argument("--interval", type=float, default=5.0, help="轮询间隔秒数")
    dp.add_argument("--record", help="把部署结果追加到这个 JSONL 文件")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "smoke":
        try:
            smoke(args.image, runner=subprocess_runner, http_get=urllib_get,
                  sleep=time.sleep, clock=time.monotonic, port=args.port,
                  timeout=args.timeout, keep=args.keep)
        except SmokeError as exc:
            print(f"[smoke] 失败：{exc}", file=sys.stderr)
            return EXIT_SMOKE_FAILED
        print("[smoke] 通过")
        return EXIT_OK
    return deploy(args.image, runner=subprocess_runner, sleep=time.sleep, clock=time.monotonic,
                  compose_files=args.compose_files or ["docker-compose.yml"],
                  project=args.project_name, service=args.service, pull=not args.no_pull,
                  timeout=args.timeout, interval=args.interval, record=args.record)


if __name__ == "__main__":
    sys.exit(main())
