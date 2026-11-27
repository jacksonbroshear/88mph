"""Cloud offload bridge: hands training to compute that is not the host.

`TinkerBridge` trains a LoRA adapter on Thinking Machines' Tinker service: the
forward/backward passes and sampling run on Tinker's cluster, while this
process only steps the sandboxed environments and ships token sequences.
`LocalBridge` trains the offline reference policy in-process; it is for
development and tests.

Both expose the same submit/poll/cancel interface, and a finished job reports
an artifact (manifest + download URLs) for the weight update protocol.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import TrainingConfig
from ..envgen import EnvSpec, RLEnvironment
from ..policy import LocalPolicy, Trajectory, reinforce_update, rollout
from ..sandbox import SandboxFactory
from ..weights import build_manifest, sign, signing_key, verify_dir

log = logging.getLogger(__name__)


@dataclass
class TrainingJob:
    id: str
    version: str  # id the trained weights will be published under
    parent: dict | None  # model_versions row the job starts from (None = base model)
    specs: list[EnvSpec]
    config: TrainingConfig


@dataclass
class JobStatus:
    state: str  # running | succeeded | failed | cancelled
    metrics: dict = field(default_factory=dict)
    artifact: dict | None = None
    error: str | None = None


class CloudBridge(Protocol):
    def submit(self, job: TrainingJob) -> str: ...
    def poll(self, job_id: str) -> JobStatus: ...
    def cancel(self, job_id: str) -> None: ...


class _ThreadedBridge:
    """Runs `_train` off the caller's thread and tracks job state."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobStatus] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def submit(self, job: TrainingJob) -> str:
        with self._lock:
            self._jobs[job.id] = JobStatus("running")
            self._cancel[job.id] = threading.Event()
        threading.Thread(target=self._run, args=(job,), name=f"train-{job.id}", daemon=True).start()
        return job.id

    def _run(self, job: TrainingJob) -> None:
        status = self._jobs[job.id]
        try:
            artifact = self._train(job, status.metrics, self._cancel[job.id])
            final = JobStatus("cancelled" if artifact is None else "succeeded", status.metrics, artifact)
        except Exception as exc:  # the job thread must always report an outcome
            log.error("training job %s failed: %s", job.id, traceback.format_exc())
            final = JobStatus("failed", status.metrics, error=f"{type(exc).__name__}: {exc}")
        with self._lock:
            self._jobs[job.id] = final

    def poll(self, job_id: str) -> JobStatus:
        with self._lock:
            return self._jobs[job_id]

    def cancel(self, job_id: str) -> None:
        self._cancel[job_id].set()

    def _train(self, job: TrainingJob, metrics: dict, cancel: threading.Event) -> dict | None:
        raise NotImplementedError


def _collect(policy, specs: list[EnvSpec], group_size: int, factory: SandboxFactory,
             workers: int = 1) -> list[list[Trajectory]]:
    """`group_size` rollouts for each spec, grouped by spec."""

    def one(spec: EnvSpec) -> Trajectory:
        with RLEnvironment(spec, factory) as env:
            return rollout(policy, env)

    tasks = [spec for spec in specs for _ in range(group_size)]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            flat = list(pool.map(one, tasks))
    else:
        flat = [one(spec) for spec in tasks]
    return [flat[i:i + group_size] for i in range(0, len(flat), group_size)]


class LocalBridge(_ThreadedBridge):
    def __init__(self, sandbox_factory: SandboxFactory, work_dir: str | Path, seed: int = 0):
        super().__init__()
        self.factory = sandbox_factory
        self.work_dir = Path(work_dir)
        self.seed = seed

    def _train(self, job, metrics, cancel):
        cfg = job.config
        if job.parent and job.parent.get("artifact_path"):
            parent_dir = Path(job.parent["artifact_path"])
            verify_dir(parent_dir)
            policy = LocalPolicy.load(parent_dir / "weights.json")
        else:
            policy = LocalPolicy()
        policy.sample, policy.temperature = True, 2.0
        policy.rng = np.random.default_rng(self.seed)
        history, streak = [], 0
        for it in range(cfg.iterations):
            if cancel.is_set():
                return None
            groups = _collect(policy, job.specs, cfg.group_size, self.factory)
            flat = [t for g in groups for t in g]
            reinforce_update(policy, flat, lr=cfg.learning_rate)
            rate = float(np.mean([t.solved for t in flat]))
            history.append(rate)
            metrics.update(iteration=it + 1, solve_rate=rate, solve_rate_history=list(history))
            streak = streak + 1 if rate >= 0.9 else 0
            if streak >= 3:
                break
        out = self.work_dir / job.id
        out.mkdir(parents=True, exist_ok=True)
        policy.save(out / "weights.json")
        manifest = build_manifest(out, job.version, job.parent["id"] if job.parent else None, "local",
                                  {"iterations": len(history), "final_train_solve_rate": history[-1]})
        key = signing_key()
        return {
            "manifest": manifest,
            "signature": sign(manifest, key) if key else None,
            "urls": {rel: (out / rel).resolve().as_uri() for rel in manifest["files"]},
        }


class TinkerBridge(_ThreadedBridge):
    """RL fine-tuning on Tinker. Requires `pip install tinker` and TINKER_API_KEY."""

    def __init__(self, sandbox_factory: SandboxFactory, rollout_workers: int = 8):
        super().__init__()
        self.factory = sandbox_factory
        self.rollout_workers = rollout_workers

    def _train(self, job, metrics, cancel):
        import tinker
        from tinker import types

        from .tinker_backend import TinkerPolicy, manifest_metadata

        cfg = job.config
        service = tinker.ServiceClient()
        parent_meta = manifest_metadata(job.parent)
        if parent_meta.get("tinker_state_path"):
            trainer = service.create_training_client_from_state(parent_meta["tinker_state_path"]).result()
        else:
            trainer = service.create_lora_training_client(
                base_model=cfg.base_model, rank=cfg.lora_rank
            ).result()
        tokenizer = trainer.get_tokenizer()
        history = []
        for it in range(cfg.iterations):
            if cancel.is_set():
                return None
            sampler = trainer.save_weights_and_get_sampling_client(name=f"{job.version}-it{it}").result()
            policy = TinkerPolicy(sampler, tokenizer, max_tokens=cfg.max_tokens, temperature=1.0)
            groups = _collect(policy, job.specs, cfg.group_size, self.factory, self.rollout_workers)
            data = []
            for group in groups:
                baseline = float(np.mean([t.total_reward for t in group]))
                for traj in group:
                    advantage = traj.total_reward - baseline
                    if advantage == 0.0:
                        continue
                    for step in traj.steps:
                        prompt_tokens = step.action.meta["prompt_tokens"]
                        tokens, logprobs = step.action.meta["tokens"], step.action.meta["logprobs"]
                        if not tokens:
                            continue
                        full = prompt_tokens + tokens
                        pad = [0.0] * (len(prompt_tokens) - 1)
                        data.append(types.Datum(
                            model_input=types.ModelInput.from_ints(full[:-1]),
                            loss_fn_inputs={
                                "target_tokens": full[1:],
                                "logprobs": pad + list(logprobs),
                                "advantages": pad + [advantage] * len(tokens),
                            },
                        ))
            flat = [t for g in groups for t in g]
            rate = float(np.mean([t.solved for t in flat]))
            history.append(rate)
            metrics.update(iteration=it + 1, solve_rate=rate, solve_rate_history=list(history),
                           datums=len(data))
            if data:
                backward = trainer.forward_backward(data, "importance_sampling")
                step_future = trainer.optim_step(types.AdamParams(learning_rate=cfg.learning_rate))
                backward.result()
                step_future.result()
        state_path = trainer.save_state(name=job.version).result().path
        sampler_path = trainer.save_weights_for_sampler(name=job.version).result().path
        external_path = trainer.save_weights_external(name=job.version).result().path
        urls = service.create_rest_client().get_external_weights_urls(external_path).result().urls
        manifest = {
            "version": job.version, "parent": job.parent["id"] if job.parent else None,
            "backend": "tinker", "files": {},  # Tinker publishes no digests; pinned at download
            "metadata": {
                "base_model": cfg.base_model, "tinker_state_path": state_path,
                "tinker_sampler_path": sampler_path, "tinker_external_path": external_path,
                "iterations": len(history), "final_train_solve_rate": history[-1] if history else None,
            },
        }
        key = signing_key()
        return {"manifest": manifest, "signature": sign(manifest, key) if key else None,
                "urls": dict(urls)}


def make_bridge(config: TrainingConfig, sandbox_factory: SandboxFactory, work_dir: Path) -> CloudBridge:
    if config.bridge == "tinker":
        return TinkerBridge(sandbox_factory)
    if config.bridge == "local":
        return LocalBridge(sandbox_factory, work_dir)
    raise ValueError(f"unknown training bridge: {config.bridge!r}")


def wait_for(bridge: CloudBridge, job_id: str, poll_interval: float, timeout: float) -> JobStatus:
    deadline = time.time() + timeout
    while True:
        status = bridge.poll(job_id)
        if status.state != "running":
            return status
        if time.time() > deadline:
            bridge.cancel(job_id)
            return JobStatus("failed", status.metrics, error=f"timed out after {timeout:.0f}s")
        time.sleep(poll_interval)
