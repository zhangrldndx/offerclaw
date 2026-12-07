#!/usr/bin/env python3
"""OfferClaw 单机部署（不用容器）：按提交号切换代码、重启服务，健康检查不过自动回滚。

三个子命令，CI 和本机用的是同一份代码：

  smoke   在指定目录起一次服务（不预热模型、不加载精排），等 /health 返回 200 且
          status 是 healthy/degraded，再查 /ready 给出结构化结果（空知识库时应为
          503 + unready 列表），最后停掉服务。CI 在测试通过后对刚检出的代码跑它。

  deploy  在部署目录（一个单独的 git clone，不是开发目录）里：
          记下上一个版本 → 拉取 → 停掉旧服务 → 切到目标提交 → requirements.txt 有变化
          就装依赖 → 起新服务 → 等 /health 正常 → 不正常就切回上一个提交再起（回滚），
          并以非 0 退出。每次结果追加一行 JSON 到 <state-dir>/deploy_history.jsonl。

  status  打印当前部署的提交、进程号和 /health 结果。

只用标准库；服务进程由脚本自己启动和停止（进程号记在 <state-dir>/state.json），
服务输出追加到 <state-dir>/service.log。<state-dir> 默认是部署目录下的 logs/deploy/
（logs/ 已被 .gitignore 忽略，切换提交不会碰它）。

退出码：
  0 成功；1 部署失败但已回滚（或没有可回滚的版本）；2 回滚也失败；
  3 前置检查失败、线上未动（不是 git 目录、有未提交改动、拉取失败、提交号不存在）；
  4 冒烟失败。

示例：
  python scripts/deploy_release.py smoke --app-dir .
  python scripts/deploy_release.py deploy --app-dir /srv/offerclaw --rev <commit>
  python scripts/deploy_release.py deploy --app-dir /srv/offerclaw --rev origin/main --port 8000
  python scripts/deploy_release.py status --app-dir /srv/offerclaw
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

EXIT_OK = 0
EXIT_ROLLED_BACK = 1
EXIT_ROLLBACK_FAILED = 2
EXIT_PRECONDITION = 3
EXIT_SMOKE_FAILED = 4

# 冒烟不预热模型、不加载 1 GB 精排：CI 里没有模型，也不该为冒烟去下载
SMOKE_ENV = {"OFFERCLAW_QUERY_SERVICE": "0", "RAG_RERANK": "0", "LLM_USAGE_LOG": "0"}


@dataclass
class Result:
    returncode: int
    stdout: str = ""
    stderr: str = ""


Runner = Callable[..., Result]          # runner(cmd, cwd=None) -> Result
HttpGet = Callable[[str], "tuple[int, object]"]


def subprocess_runner(cmd: Sequence[str], cwd: Optional[str] = None) -> Result:
    proc = subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    return Result(proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip())


def urllib_get(url: str, timeout: float = 5.0) -> "tuple[int, object]":
    """GET 一个 URL，返回 (状态码, JSON 或原始文本)。4xx/5xx 也照常返回；连不上抛 OSError。"""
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


def service_cmd(host: str, port: int) -> list:
    return [sys.executable, "-m", "uvicorn", "rag_api:app", "--host", host,
            "--port", str(port), "--workers", "1", "--no-access-log"]


# ---------------------------------------------------------------- 进程管理
class ProcessLauncher:
    """起停服务进程。服务要比部署脚本活得久，所以放进独立的会话/进程组。"""

    def __init__(self) -> None:
        self._owned: dict = {}

    def start(self, cmd: Sequence[str], *, cwd: str, env: dict, log_path: str) -> int:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        log = open(log_path, "ab")
        kwargs: dict = {}
        if os.name == "nt":
            kwargs["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP
                                       | subprocess.DETACHED_PROCESS)
        else:
            kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(list(cmd), cwd=cwd, env={**os.environ, **env},
                                    stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, **kwargs)
        finally:
            log.close()
        self._owned[proc.pid] = proc
        return proc.pid

    def alive(self, pid: int) -> bool:
        proc = self._owned.get(pid)
        if proc is not None:           # 自己起的进程用 poll()：退出了的子进程不会被误判为活着
            return proc.poll() is None
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                 capture_output=True, text=True, errors="replace").stdout
            return str(pid) in out.split()
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):
            return False
        except OSError:
            return False
        return True

    def stop(self, pid: int, timeout: float = 15.0) -> None:
        if not self.alive(pid):
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            try:
                os.killpg(pid, signal.SIGTERM)   # 先让 uvicorn 正常退出
            except OSError:
                pass
        deadline = time.monotonic() + timeout
        while self.alive(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        if self.alive(pid) and os.name != "nt":
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
        proc = self._owned.pop(pid, None)
        if proc is not None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass


def wait_healthy(base_url: str, pid: int, *, launcher, http_get: HttpGet, sleep, clock,
                 timeout: float, interval: float = 2.0) -> "tuple[bool, str]":
    """轮询 /health 直到正常；进程退出就提前判失败，超时也判失败。"""
    deadline = clock() + timeout
    last = "no response"
    while True:
        if not launcher.alive(pid):
            return False, f"process exited ({last})"
        try:
            code, body = http_get(f"{base_url}/health")
            status = body.get("status") if isinstance(body, dict) else None
            if code == 200 and status in {"healthy", "degraded"}:
                return True, f"/health {code} {status}"
            last = f"/health {code} {str(body)[:120]}"
        except OSError as exc:         # 还没开始监听：连接被拒
            last = f"connect: {exc.__class__.__name__}"
        if clock() >= deadline:
            return False, f"timeout ({last})"
        sleep(interval)


def log_tail(path: str, lines: int = 30) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-lines:])
    except OSError:
        return ""


# ------------------------------------------------------------------- smoke
class SmokeError(RuntimeError):
    pass


def smoke(app_dir: str, *, launcher, http_get: HttpGet, sleep, clock,
          host: str = "127.0.0.1", port: int = 18000, timeout: float = 240.0,
          log_path: Optional[str] = None, log: Callable[[str], None] = print) -> dict:
    app_dir = os.path.abspath(app_dir)
    log_path = log_path or os.path.join(app_dir, "logs", "deploy", "smoke.log")
    base = f"http://{host}:{port}"
    started = clock()
    pid = launcher.start(service_cmd(host, port), cwd=app_dir, env=SMOKE_ENV, log_path=log_path)
    report: dict = {"app_dir": app_dir, "pid": pid}
    try:
        ok, detail = wait_healthy(base, pid, launcher=launcher, http_get=http_get,
                                  sleep=sleep, clock=clock, timeout=timeout)
        report["seconds_to_healthy"] = round(clock() - started, 1)
        if not ok:
            raise SmokeError(f"服务没有起来（{detail}）\n{log_tail(log_path)}")
        code, body = http_get(f"{base}/health")
        report["health"] = {"code": code, "status": body.get("status") if isinstance(body, dict) else None}

        code, body = http_get(f"{base}/ready")
        if code not in (200, 503) or not isinstance(body, dict) or "unready" not in body:
            raise SmokeError(f"/ready 异常：{code} {str(body)[:300]}")
        report["ready"] = {"code": code, "unready": body.get("unready")}
        log(json.dumps(report, ensure_ascii=False))
        return report
    finally:
        launcher.stop(pid)


# ------------------------------------------------------------------ deploy
def _read_state(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_state(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _append_record(path: str, entry: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def deploy(app_dir: str, rev: str, *, runner: Runner, launcher, http_get: HttpGet, sleep, clock,
           host: str = "127.0.0.1", port: int = 8000, fetch: bool = True, remote: str = "origin",
           timeout: float = 300.0, interval: float = 2.0, state_dir: Optional[str] = None,
           env: Optional[dict] = None, log: Callable[[str], None] = print) -> int:
    app_dir = os.path.abspath(app_dir)
    state_dir = state_dir or os.path.join(app_dir, "logs", "deploy")
    state_path = os.path.join(state_dir, "state.json")
    service_log = os.path.join(state_dir, "service.log")
    record_path = os.path.join(state_dir, "deploy_history.jsonl")
    base = f"http://{host}:{port}"
    started = clock()

    def git(*args: str) -> Result:
        return runner(["git", "-C", app_dir, *args])

    info: dict = {"rev": rev, "target": None, "previous": None}

    def finish(result: str, code: int, **extra) -> int:
        entry = {"time": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                 **info, "result": result, "seconds": round(clock() - started, 1), **extra}
        _append_record(record_path, entry)
        log(f"[deploy] 结果：{result}（退出码 {code}）")
        return code

    # ---- 前置检查：任何一步不过都不碰线上
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty.returncode != 0:
        return finish("not_a_git_repo", EXIT_PRECONDITION, error=dirty.stderr[:300])
    if dirty.stdout:
        log(f"[deploy] 部署目录有未提交改动，拒绝切换：\n{dirty.stdout}")
        return finish("dirty_worktree", EXIT_PRECONDITION)
    if fetch:
        res = git("fetch", "--quiet", remote)
        if res.returncode != 0:
            log(f"[deploy] 拉取失败，线上未改动：{res.stderr or res.stdout}")
            return finish("fetch_failed", EXIT_PRECONDITION)
    res = git("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
    if res.returncode != 0 or not res.stdout:
        log(f"[deploy] 找不到提交 {rev}，线上未改动")
        return finish("unknown_revision", EXIT_PRECONDITION)
    target = res.stdout.strip()
    state = _read_state(state_path)
    previous = state.get("commit") or git("rev-parse", "HEAD").stdout.strip() or None
    info.update(target=target, previous=previous)
    deps_changed = bool(previous and previous != target and
                        git("diff", "--quiet", previous, target, "--", "requirements.txt").returncode == 1)
    log(f"[deploy] 当前版本：{(previous or '（无）')[:12]} → 目标版本：{target[:12]}"
        + ("（requirements.txt 有变化）" if deps_changed else ""))

    # ---- 停旧服务
    old_pid = state.get("pid")
    if isinstance(old_pid, int) and launcher.alive(old_pid):
        log(f"[deploy] 停掉旧服务 pid={old_pid}")
        launcher.stop(old_pid)

    def bring_up(commit: str) -> "tuple[bool, str]":
        res = git("checkout", "--quiet", "--detach", commit)
        if res.returncode != 0:
            return False, f"checkout failed: {res.stderr[:200]}"
        if deps_changed:
            log("[deploy] 安装依赖 requirements.txt ...")
            res = runner([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                         cwd=app_dir)
            if res.returncode != 0:
                return False, f"pip install failed: {res.stderr[-300:]}"
        pid = launcher.start(service_cmd(host, port), cwd=app_dir, env=env or {}, log_path=service_log)
        _write_state(state_path, {"commit": commit, "pid": pid, "host": host, "port": port})
        ok, detail = wait_healthy(base, pid, launcher=launcher, http_get=http_get, sleep=sleep,
                                  clock=clock, timeout=timeout, interval=interval)
        if not ok:
            log(f"[deploy] {commit[:12]} 不健康（{detail}），服务日志最后几行：\n{log_tail(service_log)}")
            launcher.stop(pid)
        return ok, detail

    ok, detail = bring_up(target)
    if ok:
        return finish("deployed", EXIT_OK, detail=detail)
    if not previous or previous == target:
        _write_state(state_path, {"commit": None, "pid": None, "host": host, "port": port})
        return finish("failed_no_previous", EXIT_ROLLED_BACK, detail=detail)

    log(f"[deploy] 回滚到 {previous[:12]} ...")
    back_ok, back_detail = bring_up(previous)
    if back_ok:
        return finish("rolled_back", EXIT_ROLLED_BACK, detail=detail)
    return finish("rollback_failed", EXIT_ROLLBACK_FAILED, detail=detail, rollback_detail=back_detail)


def status(app_dir: str, *, launcher, http_get: HttpGet, state_dir: Optional[str] = None,
           log: Callable[[str], None] = print) -> int:
    app_dir = os.path.abspath(app_dir)
    state = _read_state(os.path.join(state_dir or os.path.join(app_dir, "logs", "deploy"), "state.json"))
    pid = state.get("pid")
    report = {"commit": state.get("commit"), "pid": pid,
              "alive": bool(isinstance(pid, int) and launcher.alive(pid))}
    if report["alive"]:
        try:
            code, body = http_get(f"http://{state.get('host', '127.0.0.1')}:{state.get('port', 8000)}/health")
            report["health"] = {"code": code, "status": body.get("status") if isinstance(body, dict) else None}
        except OSError as exc:
            report["health"] = {"error": exc.__class__.__name__}
    log(json.dumps(report, ensure_ascii=False))
    return EXIT_OK if report["alive"] else EXIT_ROLLED_BACK


# --------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="OfferClaw 单机部署（不用容器）：smoke 启动冒烟 / deploy 按提交部署，不健康自动回滚 / status")
    sub = ap.add_subparsers(dest="command", required=True)

    sm = sub.add_parser("smoke", help="在指定目录起一次服务做冒烟检查，结束后停掉")
    sm.add_argument("--app-dir", default=".", help="代码目录（默认当前目录）")
    sm.add_argument("--port", type=int, default=18000, help="回环端口（默认 18000）")
    sm.add_argument("--timeout", type=float, default=240.0, help="等待 /health 正常的秒数")
    sm.add_argument("--log", help="服务输出写到这个文件（默认 <app-dir>/logs/deploy/smoke.log）")

    dp = sub.add_parser("deploy", help="在部署目录切到指定提交并重启服务，不健康就回滚")
    dp.add_argument("--app-dir", required=True, help="部署目录（单独的 git clone，不要用开发目录）")
    dp.add_argument("--rev", required=True, help="要上线的提交号、分支或标签，如 origin/main")
    dp.add_argument("--remote", default="origin", help="拉取的远端名（默认 origin）")
    dp.add_argument("--no-fetch", action="store_true", help="不拉取，只用部署目录里已有的提交")
    dp.add_argument("--host", default="127.0.0.1", help="服务监听地址（默认只绑本机）")
    dp.add_argument("--port", type=int, default=8000, help="服务端口（默认 8000）")
    dp.add_argument("--timeout", type=float, default=300.0, help="等待 /health 正常的秒数")
    dp.add_argument("--interval", type=float, default=2.0, help="轮询间隔秒数")
    dp.add_argument("--state-dir", help="状态、服务日志与部署记录目录（默认 <app-dir>/logs/deploy）")

    st = sub.add_parser("status", help="查看当前部署的提交、进程和 /health")
    st.add_argument("--app-dir", required=True)
    st.add_argument("--state-dir")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    launcher = ProcessLauncher()
    if args.command == "smoke":
        try:
            smoke(args.app_dir, launcher=launcher, http_get=urllib_get, sleep=time.sleep,
                  clock=time.monotonic, port=args.port, timeout=args.timeout, log_path=args.log)
        except SmokeError as exc:
            print(f"[smoke] 失败：{exc}", file=sys.stderr)
            return EXIT_SMOKE_FAILED
        print("[smoke] 通过")
        return EXIT_OK
    if args.command == "status":
        return status(args.app_dir, launcher=launcher, http_get=urllib_get, state_dir=args.state_dir)
    return deploy(args.app_dir, args.rev, runner=subprocess_runner, launcher=launcher,
                  http_get=urllib_get, sleep=time.sleep, clock=time.monotonic,
                  host=args.host, port=args.port, fetch=not args.no_fetch, remote=args.remote,
                  timeout=args.timeout, interval=args.interval, state_dir=args.state_dir)


if __name__ == "__main__":
    sys.exit(main())
