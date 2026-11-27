"""Verification sandbox: gate a candidate model before it goes live.

The candidate replays a sample of tasks the agent has previously completed
successfully (plus the environments of clusters already solved). The current
model replays the same sample, and the candidate must not do worse. Only then
is its performance on the target clusters considered.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field

from .config import VerificationConfig
from .envgen import EnvSpec, RLEnvironment, spec_from_goal
from .policy import Policy, rollout
from .sandbox import SandboxFactory
from .store import Store
from .telemetry import Goal

SOLVED_SPECS_KEY = "solved_cluster_specs"


@dataclass
class VerificationReport:
    regression_tasks: int = 0
    baseline_rate: float = 1.0
    candidate_rate: float = 1.0
    regressions: list[str] = field(default_factory=list)  # tasks the baseline solved and the candidate did not
    passed: bool = True
    target: dict[str, dict[str, float]] = field(default_factory=dict)  # cluster -> baseline/candidate

    def to_dict(self) -> dict:
        return asdict(self)


class VerificationSandbox:
    def __init__(self, store: Store, sandbox_factory: SandboxFactory, config: VerificationConfig):
        self.store = store
        self.factory = sandbox_factory
        self.config = config

    def regression_suite(self) -> list[EnvSpec]:
        """A sample of distinct, replayable, previously successful tasks, plus
        the held-out environments of every cluster solved so far."""
        seen, tasks = set(), []
        for episode in self.store.list_episodes(status="success"):
            goal = Goal.from_dict(episode["goal"])
            key = json.dumps(episode["goal"], sort_keys=True)
            if goal.replayable and key not in seen:
                seen.add(key)
                tasks.append(spec_from_goal(goal, f"regress-{episode['id']}", episode["id"]))
        rng = random.Random(self.config.seed)
        if len(tasks) > self.config.regression_sample:
            tasks = rng.sample(tasks, self.config.regression_sample)
        for specs in self.store.kv_get(SOLVED_SPECS_KEY, {}).values():
            tasks += [EnvSpec.from_dict(s) for s in specs]
        return tasks

    def remember_solved(self, cluster_id: str, specs: list[EnvSpec]) -> None:
        saved = self.store.kv_get(SOLVED_SPECS_KEY, {})
        saved[cluster_id] = [s.to_dict() for s in specs]
        self.store.kv_set(SOLVED_SPECS_KEY, saved)

    def evaluate(self, policy: Policy, specs: list[EnvSpec]) -> dict[str, float]:
        """Solve rate per environment over `config.trials` attempts."""
        rates = {}
        for spec in specs:
            solved = 0
            for _ in range(self.config.trials):
                with RLEnvironment(spec, self.factory) as env:
                    try:
                        solved += rollout(policy, env).solved
                    except RuntimeError:
                        pass  # setup failure counts as unsolved for both models alike
            rates[spec.id] = solved / self.config.trials
        return rates

    @staticmethod
    def mean(rates: dict[str, float]) -> float:
        return sum(rates.values()) / len(rates) if rates else 0.0

    def verify(self, candidate: Policy, baseline: Policy,
               targets: dict[str, list[EnvSpec]],
               baseline_targets: dict[str, float] | None = None) -> VerificationReport:
        report = VerificationReport()
        suite = self.regression_suite()
        report.regression_tasks = len(suite)
        if suite:
            base = self.evaluate(baseline, suite)
            cand = self.evaluate(candidate, suite)
            report.baseline_rate, report.candidate_rate = self.mean(base), self.mean(cand)
            report.regressions = sorted(k for k in base if cand[k] < base[k])
            tol = self.config.regression_tolerance
            report.passed = report.candidate_rate >= report.baseline_rate - tol and (
                tol > 0 or not report.regressions
            )
        if not report.passed:
            return report  # do not spend compute on targets for a model that will be rejected
        for cluster_id, specs in targets.items():
            base_rate = (baseline_targets or {}).get(cluster_id)
            if base_rate is None:
                base_rate = self.mean(self.evaluate(baseline, specs))
            report.target[cluster_id] = {
                "baseline": base_rate, "candidate": self.mean(self.evaluate(candidate, specs)),
            }
        return report
