"""Container sandbox tests. They run only where a Docker daemon is reachable and
the sandbox image has been built (docker build -t selfforge-sandbox:latest docker/)."""

import shutil
import subprocess

import pytest
from conftest import StaticBridge, skilled_weights

from selfforge.config import SandboxConfig
from selfforge.demo import demo_goals
from selfforge.sandbox import DockerSandbox
from selfforge.system import build_system


def _image_available() -> bool:
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(["docker", "image", "inspect", SandboxConfig().image], capture_output=True)
    return probe.returncode == 0


pytestmark = pytest.mark.skipif(not _image_available(), reason="docker or sandbox image unavailable")


def test_container_traces_isolates_and_enforces_limits():
    with DockerSandbox(SandboxConfig()) as sb:
        res = sb.exec("echo hi > out.txt; cat nope.txt; id -un")
        assert res.stdout.strip() == "agent" and "No such file" in res.stderr
        assert res.syscall_total > 50 and res.error_counts["ENOENT"] >= 1
        assert {"op": "create", "path": "out.txt"} in res.file_ops
        assert {"op": "read", "path": "nope.txt", "errno": "ENOENT"} in res.file_ops
        assert sb.exec("id -un", user="root", trace=False).stdout.strip() == "root"
        assert sb.exec("touch /etc/owned").exit_code != 0  # the agent is unprivileged
        slow = sb.exec("sleep 5", timeout=1)
        assert slow.timed_out and slow.exit_code == 137
        assert not sb.exec("getent hosts example.com", trace=False).ok  # no network
        container = sb.container
    gone = subprocess.run(["docker", "inspect", container], capture_output=True)
    assert gone.returncode != 0  # the container is removed on exit


def test_full_cycle_in_containers(config, tmp_path):
    config.sandbox.backend = "docker"
    config.envgen.tiers = [1]
    system = build_system(config, bridge=StaticBridge(tmp_path / "published", skilled_weights))
    goals = demo_goals(("missing_permissions",), per_category=1)
    assert [system.agent.run_task(g)[1] for g in goals] == ["failure"] + ["success"] * 4
    result = system.orchestrator.run_cycle()
    assert result.swapped_to and list(result.clusters.values()) == ["solved"]
    assert system.agent.run_task(goals[0])[1] == "success"
