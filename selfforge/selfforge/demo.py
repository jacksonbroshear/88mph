"""Offline end-to-end demonstration using the local sandbox and reference policy.

The agent attempts a set of tasks; some fail in recurring ways. One cycle of the
loop then analyses the failures, synthesizes environments, trains, verifies and
hot-swaps, and the same tasks are attempted again.
"""

from __future__ import annotations

import random

from .config import Config
from .envgen import FAULTS
from .system import System, build_system
from .telemetry import Goal


def demo_config(data_dir: str, iterations: int = 30) -> Config:
    cfg = Config(data_dir=data_dir)
    cfg.sandbox.backend = "local"
    cfg.training.bridge = "local"
    cfg.training.iterations = iterations
    cfg.training.learning_rate = 1.0
    cfg.training.poll_interval = 0.2
    cfg.envgen.tiers = [1, 2, 3]
    cfg.loop.max_clusters_per_cycle = 5
    return cfg


def demo_goals(categories: tuple[str, ...], per_category: int = 3, seed: int = 7) -> list[Goal]:
    """Tasks that fail for the base policy (one fault each) and some that succeed."""
    goals = []
    for category in categories:
        for i in range(per_category):
            fault = FAULTS[category](f"job{i}", random.Random(f"{seed}:{category}:{i}"), {})
            goals.append(Goal(f"Run `{fault.command}` so that {fault.objective}.",
                              checks=fault.checks, setup=fault.setup, max_steps=8))
    for i in range(4):
        goals.append(Goal(
            f"Run `sh build{i}.sh` so that `artifact{i}.txt` is written.",
            checks=[f"grep -qx built{i} artifact{i}.txt"],
            setup=[f"echo 'echo built{i} > artifact{i}.txt' > build{i}.sh"], max_steps=6,
        ))
    return goals


def run_demo(data_dir: str, categories: tuple[str, ...] = ("missing_permissions", "api_syntax_change"),
             iterations: int = 30, out=print) -> tuple[System, dict]:
    system = build_system(demo_config(data_dir, iterations))
    goals = demo_goals(categories)

    def attempt_all() -> int:
        return sum(system.agent.run_task(g)[1] == "success" for g in goals)

    before = attempt_all()
    out(f"before: {before}/{len(goals)} tasks succeed (model: base)")
    reason = system.trigger.check() or "manual"
    out(f"trigger: {reason}")
    result = system.orchestrator.run_cycle(reason)
    for cluster in system.store.list_clusters():
        out(f"cluster {cluster['id']} [{cluster['label']}] size={cluster['size']} "
            f"status={cluster['status']} -> {result.clusters.get(cluster['id'])}")
    if result.verification:
        v = result.verification
        out(f"verification: {v['regression_tasks']} regression tasks, baseline {v['baseline_rate']:.2f} "
            f"-> candidate {v['candidate_rate']:.2f}; targets {v['target']}")
    out(f"cycle: {result.status}; swapped to {result.swapped_to}; {result.note}")
    after = attempt_all()
    out(f"after: {after}/{len(goals)} tasks succeed (model: {system.engine.version_id})")
    return system, {"before": before, "after": after, "total": len(goals), "result": result}
