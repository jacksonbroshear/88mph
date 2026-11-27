import json
import shutil
import threading

import numpy as np
import pytest

from selfforge.config import Config
from selfforge.policy import ACTIONS, LocalPolicy
from selfforge.sandbox import LocalSandbox
from selfforge.store import Store
from selfforge.telemetry import Goal, TelemetryManager
from selfforge.training.bridge import JobStatus
from selfforge.weights import build_manifest

needs_strace = pytest.mark.skipif(shutil.which("strace") is None, reason="strace not installed")


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "state.db")
    yield s
    s.close()


@pytest.fixture
def telemetry(store, tmp_path):
    return TelemetryManager(store, tmp_path / "traces")


@pytest.fixture
def factory():
    return lambda: LocalSandbox(trace=False)


@pytest.fixture
def config(tmp_path):
    cfg = Config(data_dir=str(tmp_path / "data"))
    cfg.sandbox.backend = "local"
    cfg.training.bridge = "local"
    cfg.training.poll_interval = 0.01
    cfg.envgen.tiers = [1, 2]
    cfg.envgen.variants_per_tier = 1
    cfg.loop.cooldown_hours = 0.0
    return cfg


def failed_episode(telemetry, stderr, command="cat data.txt", goal=None):
    """Ingest one failed episode whose last command printed `stderr`."""
    goal = goal or Goal("do the thing")
    [(eid, status)] = telemetry.ingest([{
        "goal": goal.to_dict(),
        "steps": [{"command": command, "exit_code": 1, "stderr": stderr}],
    }])
    assert status == "failure"
    return eid


class StaticBridge:
    """A bridge that 'trains' instantly, publishing whatever weights it is given."""

    def __init__(self, work_dir, weights_fn, tamper=False):
        self.work_dir, self.weights_fn, self.tamper = work_dir, weights_fn, tamper
        self.jobs, self.submitted = {}, []
        self._lock = threading.Lock()

    def submit(self, job):
        out = self.work_dir / job.id
        out.mkdir(parents=True)
        LocalPolicy(self.weights_fn()).save(out / "weights.json")
        manifest = build_manifest(out, job.version, job.parent["id"] if job.parent else None, "local")
        if self.tamper:
            raw = json.loads((out / "weights.json").read_text())
            raw["weights"][0][0] += 1.0
            (out / "weights.json").write_text(json.dumps(raw))
        self.submitted.append(job)
        self.jobs[job.id] = JobStatus("succeeded", {}, {
            "manifest": manifest, "signature": None,
            "urls": {rel: (out / rel).as_uri() for rel in manifest["files"]},
        })
        return job.id

    def poll(self, job_id):
        return self.jobs[job_id]

    def cancel(self, job_id):
        pass


def base_weights():
    return LocalPolicy().weights.copy()


def broken_weights():
    """A policy that stops immediately: it fails every task, including old successes."""
    w = np.zeros_like(LocalPolicy().weights)
    w[ACTIONS.index("done"), 0] = 10.0
    return w


def skilled_weights():
    """Hand-set weights that repair permission errors, then carry on as the base policy does."""
    w = base_weights()
    perm_feature = 3  # first entry of policy._ERRORS
    w[ACTIONS.index("chmod"), perm_feature] = 8.0
    return w
