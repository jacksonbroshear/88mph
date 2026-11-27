"""The self-improvement loop: one cycle from failure logs to a hot-swapped model.

    insights -> select clusters -> synthesize environments -> offload training
    -> download + verify weights -> verification sandbox -> hot-swap | reject

Every attempt on a cluster is recorded. A cluster that has been attempted
`max_attempts_per_cluster` times without being solved is abandoned, retries
back off exponentially, and a solved cluster can be reopened by new failures
only a bounded number of times, so the loop cannot chase one failure forever.
"""

from __future__ import annotations

import fcntl
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .envgen import EnvironmentGenerator, EnvSpec, validate_env
from .inference import InferenceEngine
from .insights import InsightsEngine
from .sandbox import SandboxFactory
from .store import Store, new_id
from .training.bridge import CloudBridge, TrainingJob, wait_for
from .verify import VerificationSandbox
from .weights import WeightsError, download_artifact, manifest_digest

log = logging.getLogger(__name__)
HELD_OUT_OFFSET = 1000  # variant numbers at or above this are never trained on


class CycleBusy(RuntimeError):
    pass


@dataclass
class CycleResult:
    cycle_id: str
    status: str = "completed"
    analyzed: int = 0
    clusters: dict[str, str] = field(default_factory=dict)  # cluster id -> outcome
    swapped_to: str | None = None
    rejected: str | None = None
    note: str = ""
    verification: dict | None = None
    training: dict | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class Orchestrator:
    def __init__(self, config: Config, store: Store, engine: InferenceEngine,
                 insights: InsightsEngine, generator: EnvironmentGenerator, bridge: CloudBridge,
                 verifier: VerificationSandbox, sandbox_factory: SandboxFactory):
        self.config = config
        self.store = store
        self.engine = engine
        self.insights = insights
        self.generator = generator
        self.bridge = bridge
        self.verifier = verifier
        self.factory = sandbox_factory  # untraced; used to validate environments
        self.versions_dir = config.data_path / "versions"

    # ---- cluster bookkeeping ---------------------------------------------------

    def _reopen_solved(self, assignments: dict[str, list[str]]) -> None:
        """A solved cluster that the *current* model fails in again is reopened,
        up to `max_reopens` times; after that it is abandoned."""
        active = self.store.active_model_version()
        active_id = active["id"] if active else None
        for cluster_id, episode_ids in assignments.items():
            cluster = self.store.get_cluster(cluster_id)
            if cluster["status"] != "solved":
                continue
            fresh = [e for e in episode_ids
                     if self.store.get_episode(e)["model_version"] == active_id]
            if not fresh:
                continue
            if cluster["reopens"] < self.config.loop.max_reopens:
                log.info("cluster %s regressed after being solved; reopening", cluster_id)
                self.store.set_cluster_status(cluster_id, "open", reopen=True)
            else:
                log.warning("cluster %s keeps recurring; abandoning", cluster_id)
                self.store.set_cluster_status(cluster_id, "abandoned")

    def eligible_clusters(self, now: float | None = None) -> list[dict]:
        """Open clusters that may be attempted now. Clusters out of attempts are abandoned here."""
        now = now or time.time()
        cfg = self.config.loop
        out = []
        for cluster in self.store.list_clusters(status="open"):
            if cluster["attempts"] >= cfg.max_attempts_per_cluster:
                log.warning("cluster %s (%s) unsolved after %d attempts; abandoning",
                            cluster["id"], cluster["label"], cluster["attempts"])
                self.store.set_cluster_status(cluster["id"], "abandoned")
                continue
            if cluster["size"] < cfg.min_cluster_size:
                continue
            if cluster["attempts"] and cluster["last_attempt_at"]:
                cooldown = cfg.cooldown_hours * 3600 * 2 ** (cluster["attempts"] - 1)
                if now - cluster["last_attempt_at"] < cooldown:
                    continue
            out.append(cluster)
        return out[: cfg.max_clusters_per_cycle]

    def has_backlog(self) -> bool:
        return bool(self.eligible_clusters())

    def _environments(self, cluster: dict) -> tuple[list[EnvSpec], list[EnvSpec]]:
        """(training specs, held-out evaluation specs), all validated."""
        exemplars = self.store.cluster_episodes(cluster["id"])
        train = [s for s in self.generator.generate(cluster, exemplars)
                 if self._valid(s)]
        if not self.generator.supports(cluster["category"]):
            return train, train  # replayed tasks: nothing separate to hold out
        held_out = []
        for tier in self.generator.config.tiers:
            exemplar = exemplars[0] if exemplars else None
            spec = self.generator.build(cluster, tier, HELD_OUT_OFFSET + tier, exemplar)
            if self._valid(spec):
                held_out.append(spec)
        return train, held_out

    def _valid(self, spec: EnvSpec) -> bool:
        ok, why = validate_env(spec, self.factory)
        if not ok:
            log.warning("discarding environment %s: %s", spec.id, why)
        return ok

    # ---- the cycle ---------------------------------------------------------------

    def run_cycle(self, trigger: str = "manual") -> CycleResult:
        self.config.data_path.mkdir(parents=True, exist_ok=True)
        lock = open(self.config.data_path / "cycle.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise CycleBusy("another cycle is already running") from None
        cycle_id = self.store.begin_cycle(trigger)
        result = CycleResult(cycle_id)
        try:
            self._cycle(result)
        except Exception as exc:
            result.status, result.note = "failed", f"{type(exc).__name__}: {exc}"
            self.store.end_cycle(cycle_id, "failed", result.to_dict())
            raise
        else:
            self.store.end_cycle(cycle_id, result.status, result.to_dict())
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
        return result

    def _cycle(self, result: CycleResult) -> None:
        vcfg = self.config.verification
        report = self.insights.run()
        result.analyzed = report.analyzed
        self._reopen_solved(report.assignments)

        clusters = self.eligible_clusters()
        if not clusters:
            result.note = "no eligible failure clusters"
            return

        active = self.store.active_model_version()
        baseline = self.engine.shadow(active)
        attempts: dict[str, int] = {}
        train_specs: list[EnvSpec] = []
        eval_specs: dict[str, list[EnvSpec]] = {}
        baseline_rates: dict[str, float] = {}
        for cluster in clusters:
            cid = cluster["id"]
            attempts[cid] = self.store.begin_attempt(cid, result.cycle_id)
            train, held_out = self._environments(cluster)
            if not train or not held_out:
                self._close(result, attempts, cid, "error", {"reason": "no reproducible environment"})
                continue
            rate = self.verifier.mean(self.verifier.evaluate(baseline, held_out))
            if rate >= vcfg.solve_threshold:
                # The live model already handles this failure mode (e.g. fixed by an earlier swap).
                self.store.set_cluster_status(cid, "solved")
                self.verifier.remember_solved(cid, held_out)
                self._close(result, attempts, cid, "already_solved", {"baseline": rate})
                continue
            train_specs += train
            eval_specs[cid] = held_out
            baseline_rates[cid] = rate
        if not eval_specs:
            result.note = "nothing to train on"
            return

        version = new_id("v")
        job = TrainingJob(new_id("job"), version, active, train_specs, self.config.training)
        log.info("submitting %s: %d environments for clusters %s", job.id, len(train_specs), list(eval_specs))
        self.bridge.submit(job)
        status = wait_for(self.bridge, job.id, self.config.training.poll_interval,
                          self.config.training.timeout)
        result.training = {"job": job.id, "state": status.state,
                           **{k: v for k, v in status.metrics.items() if k != "solve_rate_history"}}
        if status.state != "succeeded":
            for cid in eval_specs:
                self._close(result, attempts, cid, "error", {"reason": status.error or status.state})
            result.note = f"training {status.state}: {status.error}"
            return

        try:
            directory, _ = download_artifact(status.artifact, self.versions_dir)
        except (WeightsError, OSError) as exc:
            for cid in eval_specs:
                self._close(result, attempts, cid, "error", {"reason": f"weights rejected: {exc}"})
            result.note = f"weights rejected: {exc}"
            return
        self.store.add_model_version(version, active["id"] if active else None, str(directory),
                                     manifest_digest(directory), "candidate", status.metrics)
        row = self.store.get_model_version(version)
        candidate = self.engine.shadow(row)

        vreport = self.verifier.verify(candidate, baseline, eval_specs, baseline_rates)
        result.verification = vreport.to_dict()
        if not vreport.passed:
            self.store.set_model_status(version, "rejected", {**status.metrics, "verification": vreport.to_dict()})
            result.rejected = version
            result.note = "candidate regressed on previously successful tasks"
            for cid in eval_specs:
                self._close(result, attempts, cid, "regressed", {"regressions": vreport.regressions})
            return
        gains = {cid: t["candidate"] - t["baseline"] for cid, t in vreport.target.items()}
        if max(gains.values()) < vcfg.min_improvement:
            self.store.set_model_status(version, "rejected", {**status.metrics, "verification": vreport.to_dict()})
            result.rejected = version
            result.note = "candidate did not improve on any target cluster"
            for cid in eval_specs:
                self._close(result, attempts, cid, "not_solved", vreport.target[cid])
            return

        # Verified: record the new active version, then swap the live engine.
        self.store.set_model_status(version, "candidate", {**status.metrics, "verification": vreport.to_dict()})
        self.store.activate_model_version(version)
        self.engine.hot_swap(row, candidate)
        result.swapped_to = version
        for cid, scores in vreport.target.items():
            if scores["candidate"] >= vcfg.solve_threshold:
                self.store.set_cluster_status(cid, "solved")
                self.verifier.remember_solved(cid, eval_specs[cid])
                self._close(result, attempts, cid, "solved", scores)
            else:
                self._close(result, attempts, cid, "not_solved", scores)

    def _close(self, result: CycleResult, attempts: dict[str, int], cluster_id: str,
               outcome: str, details: dict) -> None:
        self.store.end_attempt(attempts[cluster_id], outcome, details)
        result.clusters[cluster_id] = outcome
        cluster = self.store.get_cluster(cluster_id)
        if cluster["status"] == "open" and cluster["attempts"] >= self.config.loop.max_attempts_per_cluster:
            self.store.set_cluster_status(cluster_id, "abandoned")
            result.clusters[cluster_id] = f"{outcome} (abandoned after {cluster['attempts']} attempts)"
