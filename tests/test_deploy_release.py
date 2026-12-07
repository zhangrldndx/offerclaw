"""scripts/deploy_release.py：不用容器的单机部署（切提交 → 重启 → 健康检查 → 不健康回滚）。

git / 进程 / HTTP 全部用假实现驱动，不起真服务、不碰真仓库；最后一个用例起一个真实的
休眠子进程，只验证进程启停本身。
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("deploy_release", ROOT / "scripts" / "deploy_release.py")
dr = importlib.util.module_from_spec(_spec)
sys.modules["deploy_release"] = dr
_spec.loader.exec_module(dr)

OLD, NEW = "a" * 40, "b" * 40


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeGit:
    """记住当前检出的提交；按命令返回脚本化结果。"""

    def __init__(self, head=OLD, commits=(OLD, NEW), dirty="", fetch_rc=0, deps_changed=False,
                 pip_rc=0):
        self.head, self.commits, self.dirty = head, set(commits), dirty
        self.fetch_rc, self.deps_changed, self.pip_rc = fetch_rc, deps_changed, pip_rc
        self.calls = []

    def __call__(self, cmd, cwd=None):
        self.calls.append(list(cmd))
        if cmd[0] != "git":                                   # pip install
            return dr.Result(self.pip_rc, "", "pip boom" if self.pip_rc else "")
        args = cmd[3:]
        if args[0] == "status":
            return dr.Result(0, self.dirty)
        if args[0] == "fetch":
            return dr.Result(self.fetch_rc, "", "network down" if self.fetch_rc else "")
        if args[:2] == ["rev-parse", "--verify"]:
            name = args[3].replace("^{commit}", "")
            name = {"origin/main": NEW}.get(name, name)
            return dr.Result(0, name) if name in self.commits else dr.Result(1, "")
        if args[:2] == ["rev-parse", "HEAD"]:
            return dr.Result(0, self.head)
        if args[0] == "diff":
            return dr.Result(1 if self.deps_changed else 0)
        if args[0] == "checkout":
            self.head = args[-1]
            return dr.Result(0)
        raise AssertionError(f"unexpected git call {args}")

    def checkouts(self):
        return [c[-1] for c in self.calls if c[0] == "git" and c[3] == "checkout"]

    def pip_calls(self):
        return [c for c in self.calls if c[0] != "git"]


class FakeLauncher:
    """每次 start 记下当时检出的提交；健康与否由提交决定。"""

    def __init__(self, git, healthy=(OLD, NEW), crash=(), preexisting=()):
        self.git, self.healthy, self.crash = git, set(healthy), set(crash)
        self.next_pid, self.running, self.started, self.stopped = 100, {}, [], []
        for pid, commit in preexisting:
            self.running[pid] = commit

    def start(self, cmd, *, cwd, env, log_path):
        self.next_pid += 1
        self.running[self.next_pid] = self.git.head
        self.started.append((self.next_pid, self.git.head, dict(env)))
        return self.next_pid

    def alive(self, pid):
        return pid in self.running and self.running[pid] not in self.crash

    def stop(self, pid, timeout=15.0):
        if self.running.pop(pid, None) is not None:
            self.stopped.append(pid)

    def http_get(self, url):
        live = [c for c in self.running.values() if c not in self.crash]
        if not live:
            raise ConnectionRefusedError("refused")
        commit = live[-1]
        if url.endswith("/health"):
            if commit in self.healthy:
                return 200, {"status": "degraded"}
            return 500, {"detail": "boom"}
        if url.endswith("/ready"):
            return 503, {"status": "not_ready", "unready": ["knowledge_base"]}
        raise AssertionError(url)


def run_deploy(tmp_path, git, launcher, rev=NEW, **kw):
    clock = Clock()
    logs = []
    code = dr.deploy(str(tmp_path), rev, runner=git, launcher=launcher, http_get=launcher.http_get,
                     sleep=clock.sleep, clock=clock, timeout=kw.pop("timeout", 30.0),
                     state_dir=str(tmp_path / "state"), log=logs.append, **kw)
    records = [json.loads(x) for x in (tmp_path / "state" / "deploy_history.jsonl").read_text("utf-8").splitlines()]
    state = json.loads((tmp_path / "state" / "state.json").read_text("utf-8")) \
        if (tmp_path / "state" / "state.json").exists() else {}
    return code, records, state, clock, logs


def test_deploy_success_switches_commit_and_stops_old_service(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "state.json").write_text(json.dumps({"commit": OLD, "pid": 7}), "utf-8")
    git = FakeGit()
    launcher = FakeLauncher(git, preexisting=[(7, OLD)])
    code, records, state, _, _ = run_deploy(tmp_path, git, launcher)
    assert code == dr.EXIT_OK
    assert git.checkouts() == [NEW]
    assert launcher.stopped == [7]                       # 旧服务先停
    assert state["commit"] == NEW and state["pid"] == launcher.started[-1][0]
    assert records[-1]["result"] == "deployed"
    assert records[-1]["previous"] == OLD and records[-1]["target"] == NEW


def test_unhealthy_target_rolls_back_to_previous_commit(tmp_path):
    git = FakeGit()
    launcher = FakeLauncher(git, healthy=(OLD,))
    code, records, state, _, logs = run_deploy(tmp_path, git, launcher)
    assert code == dr.EXIT_ROLLED_BACK
    assert git.checkouts() == [NEW, OLD]
    assert [c for _, c, _ in launcher.started] == [NEW, OLD]
    assert len(launcher.running) == 1 and list(launcher.running.values()) == [OLD]
    assert state["commit"] == OLD
    assert records[-1]["result"] == "rolled_back"
    assert any("回滚" in line for line in logs)


def test_crashed_process_fails_fast_instead_of_waiting_for_timeout(tmp_path):
    git = FakeGit()
    launcher = FakeLauncher(git, crash=(NEW,))
    code, records, _, clock, _ = run_deploy(tmp_path, git, launcher, timeout=300.0)
    assert code == dr.EXIT_ROLLED_BACK
    assert clock.t < 10                                  # 进程一退出就判失败
    assert "process exited" in records[-1]["detail"]


def test_rollback_failure_exits_2(tmp_path):
    git = FakeGit()
    launcher = FakeLauncher(git, healthy=())
    code, records, _, _, _ = run_deploy(tmp_path, git, launcher)
    assert code == dr.EXIT_ROLLBACK_FAILED
    assert records[-1]["result"] == "rollback_failed"
    assert launcher.running == {}


def test_dirty_worktree_refuses_without_touching_service(tmp_path):
    git = FakeGit(dirty=" M rag_api.py")
    launcher = FakeLauncher(git, preexisting=[(7, OLD)])
    code, records, _, _, _ = run_deploy(tmp_path, git, launcher)
    assert code == dr.EXIT_PRECONDITION
    assert records[-1]["result"] == "dirty_worktree"
    assert git.checkouts() == [] and launcher.stopped == [] and launcher.started == []


@pytest.mark.parametrize("git_kw,rev,result", [
    ({"fetch_rc": 1}, NEW, "fetch_failed"),
    ({}, "c" * 40, "unknown_revision"),
])
def test_precondition_failures_leave_service_untouched(tmp_path, git_kw, rev, result):
    git = FakeGit(**git_kw)
    launcher = FakeLauncher(git, preexisting=[(7, OLD)])
    code, records, _, _, _ = run_deploy(tmp_path, git, launcher, rev=rev)
    assert code == dr.EXIT_PRECONDITION
    assert records[-1]["result"] == result
    assert launcher.stopped == [] and git.checkouts() == []


def test_symbolic_revision_is_resolved_to_commit(tmp_path):
    git = FakeGit()
    launcher = FakeLauncher(git)
    code, records, _, _, _ = run_deploy(tmp_path, git, launcher, rev="origin/main")
    assert code == dr.EXIT_OK
    assert records[-1]["target"] == NEW and records[-1]["rev"] == "origin/main"


@pytest.mark.parametrize("changed", [True, False])
def test_dependencies_installed_only_when_requirements_change(tmp_path, changed):
    git = FakeGit(deps_changed=changed)
    launcher = FakeLauncher(git)
    code, _, _, _, _ = run_deploy(tmp_path, git, launcher)
    assert code == dr.EXIT_OK
    pips = git.pip_calls()
    assert bool(pips) is changed
    if changed:
        assert pips[0][-2:] == ["-r", "requirements.txt"]


def test_failed_dependency_install_rolls_back(tmp_path):
    git = FakeGit(deps_changed=True, pip_rc=1)
    launcher = FakeLauncher(git)
    code, records, _, _, _ = run_deploy(tmp_path, git, launcher)
    assert code == dr.EXIT_ROLLBACK_FAILED               # 回滚时同样要装旧依赖，这里也失败
    assert "pip install failed" in records[-1]["detail"]
    assert launcher.started == []


def test_previous_comes_from_last_recorded_deploy(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "state.json").write_text(json.dumps({"commit": OLD, "pid": None}), "utf-8")
    git = FakeGit(head=NEW)                              # 有人手动切过 HEAD
    launcher = FakeLauncher(git, healthy=(OLD,))
    code, records, _, _, _ = run_deploy(tmp_path, git, launcher)
    assert code == dr.EXIT_ROLLED_BACK
    assert records[-1]["previous"] == OLD
    assert git.checkouts()[-1] == OLD


def test_same_commit_failure_has_nothing_to_roll_back_to(tmp_path):
    git = FakeGit(head=NEW)
    launcher = FakeLauncher(git, healthy=())
    code, records, state, _, _ = run_deploy(tmp_path, git, launcher)
    assert code == dr.EXIT_ROLLED_BACK
    assert records[-1]["result"] == "failed_no_previous"
    assert state["pid"] is None


def test_smoke_reports_health_and_ready_then_stops(tmp_path):
    git = FakeGit()
    launcher = FakeLauncher(git)
    clock = Clock()
    report = dr.smoke(str(tmp_path), launcher=launcher, http_get=launcher.http_get,
                      sleep=clock.sleep, clock=clock, log=lambda _: None)
    assert report["health"] == {"code": 200, "status": "degraded"}
    assert report["ready"] == {"code": 503, "unready": ["knowledge_base"]}
    assert launcher.running == {}
    env = launcher.started[0][2]
    assert env["OFFERCLAW_QUERY_SERVICE"] == "0" and env["RAG_RERANK"] == "0"


def test_smoke_failure_still_stops_service(tmp_path):
    git = FakeGit()
    launcher = FakeLauncher(git, healthy=())
    clock = Clock()
    with pytest.raises(dr.SmokeError):
        dr.smoke(str(tmp_path), launcher=launcher, http_get=launcher.http_get,
                 sleep=clock.sleep, clock=clock, timeout=10, log=lambda _: None)
    assert launcher.running == {}


def test_cli_help_lists_subcommands(capsys):
    with pytest.raises(SystemExit) as exc:
        dr.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "smoke" in out and "deploy" in out and "status" in out


def test_real_launcher_starts_and_stops_a_process(tmp_path):
    launcher = dr.ProcessLauncher()
    pid = launcher.start([sys.executable, "-c", "import time; time.sleep(60)"],
                         cwd=str(tmp_path), env={}, log_path=str(tmp_path / "svc.log"))
    try:
        assert launcher.alive(pid)
    finally:
        launcher.stop(pid, timeout=10)
    assert not launcher.alive(pid)
