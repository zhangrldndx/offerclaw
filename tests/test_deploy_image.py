"""scripts/deploy_image.py 的离线测试：用假的 docker 命令执行器，不需要 Docker。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "deploy_image.py"
SPEC = importlib.util.spec_from_file_location("deploy_image", SCRIPT_PATH)
deploy_image = importlib.util.module_from_spec(SPEC)
sys.modules["deploy_image"] = deploy_image
SPEC.loader.exec_module(deploy_image)

Result = deploy_image.Result


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeDocker:
    """按命令里的关键词返回预设结果；同一类命令可以排队返回不同结果。"""

    def __init__(self, *, states=None, running_image=None, pull_rc=0, up_rc=0):
        self.calls = []
        self.envs = []
        self.states = dict(states or {})        # 目标镜像 -> 依次返回的 inspect 状态
        self.running_image = running_image       # 部署前在跑的镜像
        self.pull_rc = pull_rc
        self.up_rc = up_rc
        self.current = running_image

    def __call__(self, cmd, env=None):
        cmd = list(cmd)
        self.calls.append(cmd)
        self.envs.append(env)
        if cmd[:2] == ["docker", "pull"]:
            return Result(self.pull_rc, "", "pull denied" if self.pull_rc else "")
        if cmd[:2] == ["docker", "compose"] and "up" in cmd:
            self.current = (env or {}).get(deploy_image.IMAGE_ENV)
            return Result(self.up_rc, "", "")
        if cmd[:2] == ["docker", "compose"] and "ps" in cmd:
            return Result(0, "cid-current" if self.current else "", "")
        if cmd[:2] == ["docker", "inspect"] and "{{.Config.Image}}" in cmd:
            return Result(0, self.current or "", "")
        if cmd[:2] == ["docker", "inspect"]:
            queue = self.states.get(self.current, ["running|healthy|0"])
            value = queue.pop(0) if len(queue) > 1 else queue[0]
            return Result(0, value, "")
        if cmd[:2] == ["docker", "logs"]:
            return Result(0, "boom: startup failed", "")
        return Result(0, "", "")

    def up_images(self):
        return [env[deploy_image.IMAGE_ENV] for cmd, env in zip(self.calls, self.envs)
                if cmd[:2] == ["docker", "compose"] and "up" in cmd]


def _deploy(fake, clock, image, **kw):
    logs = []
    code = deploy_image.deploy(image, runner=fake, sleep=clock.sleep, clock=clock,
                               interval=5, timeout=60, log=logs.append, **kw)
    return code, logs


def test_healthy_deploy_does_not_roll_back(tmp_path):
    fake = FakeDocker(running_image="app:v1",
                      states={"app:v2": ["running|starting|0", "running|healthy|0"]})
    clock = FakeClock()
    record = tmp_path / "deploys.jsonl"
    code, _ = _deploy(fake, clock, "app:v2", record=str(record))
    assert code == deploy_image.EXIT_OK
    assert fake.up_images() == ["app:v2"]
    entry = json.loads(record.read_text(encoding="utf-8").strip())
    assert entry["result"] == "deployed" and entry["previous"] == "app:v1"


def test_unhealthy_deploy_rolls_back_to_previous_image(tmp_path):
    fake = FakeDocker(running_image="app:v1",
                      states={"app:v2": ["running|unhealthy|0"], "app:v1": ["running|healthy|0"]})
    clock = FakeClock()
    record = tmp_path / "deploys.jsonl"
    code, logs = _deploy(fake, clock, "app:v2", record=str(record))
    assert code == deploy_image.EXIT_ROLLED_BACK
    assert fake.up_images() == ["app:v2", "app:v1"]
    assert any("boom: startup failed" in line for line in logs)   # 回滚前把日志打出来
    entry = json.loads(record.read_text(encoding="utf-8").strip())
    assert entry["result"] == "rolled_back"


def test_crash_restart_is_detected_before_timeout():
    # restart: unless-stopped 会把崩溃的容器拉起来，健康状态一直是 starting；
    # 靠重启次数早判，而不是干等到超时。
    fake = FakeDocker(running_image="app:v1",
                      states={"app:v2": ["restarting|starting|1"], "app:v1": ["running|healthy|0"]})
    clock = FakeClock()
    code, _ = _deploy(fake, clock, "app:v2")
    assert code == deploy_image.EXIT_ROLLED_BACK
    assert clock.now < 60


def test_timeout_counts_as_failure():
    fake = FakeDocker(running_image="app:v1",
                      states={"app:v2": ["running|starting|0"], "app:v1": ["running|healthy|0"]})
    clock = FakeClock()
    code, _ = _deploy(fake, clock, "app:v2")
    assert code == deploy_image.EXIT_ROLLED_BACK
    assert clock.now >= 60


def test_first_deploy_failure_has_nothing_to_roll_back():
    fake = FakeDocker(running_image=None, states={"app:v1": ["exited|none|0"]})
    code, _ = _deploy(fake, FakeClock(), "app:v1")
    assert code == deploy_image.EXIT_ROLLED_BACK
    assert fake.up_images() == ["app:v1"]


def test_rollback_failure_is_reported_separately():
    fake = FakeDocker(running_image="app:v1",
                      states={"app:v2": ["running|unhealthy|0"], "app:v1": ["running|unhealthy|0"]})
    code, _ = _deploy(fake, FakeClock(), "app:v2")
    assert code == deploy_image.EXIT_ROLLBACK_FAILED


def test_pull_failure_leaves_service_untouched():
    fake = FakeDocker(running_image="app:v1", pull_rc=1)
    code, _ = _deploy(fake, FakeClock(), "app:v2")
    assert code == deploy_image.EXIT_PRECONDITION
    assert fake.up_images() == []


def test_no_pull_and_compose_files_are_passed_through():
    fake = FakeDocker(running_image=None, states={"app:v1": ["running|healthy|0"]})
    code, _ = _deploy(fake, FakeClock(), "app:v1", pull=False, project="oc-test",
                      compose_files=["docker-compose.yml", "/tmp/override.yml"])
    assert code == deploy_image.EXIT_OK
    assert not any(c[:2] == ["docker", "pull"] for c in fake.calls)
    up = next(c for c in fake.calls if "up" in c)
    assert up[:8] == ["docker", "compose", "-p", "oc-test", "-f", "docker-compose.yml",
                      "-f", "/tmp/override.yml"]
    assert up[-3:] == ["-d", "--no-build", "offerclaw"]


class SmokeDocker:
    def __init__(self, uid="10001", state="running|healthy|0"):
        self.calls = []
        self.uid = uid
        self.state = state

    def __call__(self, cmd, env=None):
        cmd = list(cmd)
        self.calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            return Result(0, "cid-smoke", "")
        if cmd[:2] == ["docker", "inspect"]:
            return Result(0, self.state, "")
        if cmd[:2] == ["docker", "exec"] and "id" in cmd:
            return Result(0, self.uid, "")
        if cmd[:2] == ["docker", "exec"]:
            return Result(0, "3.40.1", "")
        if cmd[:3] == ["docker", "image", "inspect"]:
            return Result(0, "2900000000", "")
        return Result(0, "", "")


def _http(responses):
    def get(url):
        return responses[url.rsplit("/", 1)[-1]]
    return get


def test_smoke_passes_and_removes_container():
    fake = SmokeDocker()
    clock = FakeClock()
    report = deploy_image.smoke(
        "offerclaw:ci", runner=fake, sleep=clock.sleep, clock=clock, log=lambda _: None,
        http_get=_http({"health": (200, {"status": "degraded"}),
                        "ready": (503, {"status": "not_ready", "unready": ["knowledge_base"]})}))
    assert report["ready"] == {"code": 503, "unready": ["knowledge_base"]}
    assert report["uid"] == "10001" and report["image_size_mb"] == 2900
    run = fake.calls[0]
    assert "OFFERCLAW_QUERY_SERVICE=0" in run and "RAG_RERANK=0" in run
    assert fake.calls[-1] == ["docker", "rm", "-f", "cid-smoke"]


@pytest.mark.parametrize("uid,state,http,message", [
    ("0", "running|healthy|0",
     {"health": (200, {"status": "healthy"}), "ready": (200, {"unready": []})}, "root"),
    ("10001", "exited|none|0", {}, "healthy"),
    ("10001", "running|healthy|0",
     {"health": (500, "Internal Server Error"), "ready": (200, {"unready": []})}, "/health"),
])
def test_smoke_failures_raise_and_still_clean_up(uid, state, http, message):
    fake = SmokeDocker(uid=uid, state=state)
    clock = FakeClock()
    with pytest.raises(deploy_image.SmokeError, match=message):
        deploy_image.smoke("offerclaw:ci", runner=fake, sleep=clock.sleep, clock=clock,
                           http_get=_http(http), log=lambda _: None, timeout=30)
    assert fake.calls[-1] == ["docker", "rm", "-f", "cid-smoke"]


def test_cli_help_lists_both_subcommands(capsys):
    with pytest.raises(SystemExit) as exc:
        deploy_image.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "smoke" in out and "deploy" in out
