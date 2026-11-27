"""The primary agent: runs a task in a traced sandbox and logs everything."""

from __future__ import annotations

from .envgen import RLEnvironment, spec_from_goal
from .inference import InferenceEngine
from .policy import Action, rollout
from .sandbox import SandboxFactory
from .store import Store
from .telemetry import Goal, TelemetryManager


class Agent:
    def __init__(self, engine: InferenceEngine, telemetry: TelemetryManager,
                 sandbox_factory: SandboxFactory, store: Store | None = None):
        self.engine = engine
        self.telemetry = telemetry
        self.sandbox_factory = sandbox_factory  # must be a tracing factory
        self.store = store

    def run_task(self, goal: Goal) -> tuple[str, str]:
        """Attempt `goal`. Returns (episode_id, "success" | "failure")."""
        if self.store is not None:
            self.engine.refresh(self.store)
        episode_id = self.telemetry.begin_episode(goal, self.engine.version_id)

        def on_step(step: int, action: Action, env: RLEnvironment) -> None:
            if action.text:
                self.telemetry.record_agent(episode_id, step, action.text)
            self.telemetry.record_exec(episode_id, env.last_result, step)

        with RLEnvironment(spec_from_goal(goal, episode_id), self.sandbox_factory) as env:
            try:
                rollout(self.engine, env, on_step)
            finally:
                status = self.telemetry.finish_episode(episode_id, goal, env.sandbox)
        return episode_id, status
