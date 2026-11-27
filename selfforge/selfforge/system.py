"""Wires the components together from a Config."""

from __future__ import annotations

from dataclasses import dataclass

from .agent import Agent
from .config import Config
from .envgen import EnvironmentGenerator
from .inference import InferenceEngine
from .insights import InsightsEngine
from .loop import Orchestrator
from .sandbox import make_sandbox_factory
from .store import Store
from .telemetry import TelemetryManager
from .training.bridge import make_bridge
from .trigger import Trigger
from .verify import VerificationSandbox


@dataclass
class System:
    config: Config
    store: Store
    telemetry: TelemetryManager
    engine: InferenceEngine
    agent: Agent
    insights: InsightsEngine
    orchestrator: Orchestrator
    trigger: Trigger


def build_system(config: Config, backend=None, bridge=None, reasoner=None) -> System:
    config.data_path.mkdir(parents=True, exist_ok=True)
    store = Store(config.db_path)
    traced = make_sandbox_factory(config.sandbox, trace=True)
    untraced = make_sandbox_factory(config.sandbox, trace=False)
    if backend is None:
        if config.training.bridge == "tinker":
            from .training.tinker_backend import TinkerBackend

            backend = TinkerBackend(config.training.base_model, config.training.max_tokens)
        else:
            from .training.tinker_backend import LocalBackend

            backend = LocalBackend()
    telemetry = TelemetryManager(store, config.data_path / "traces")
    engine = InferenceEngine(backend, store.active_model_version())
    insights = InsightsEngine(store, config.insights, reasoner)
    bridge = bridge or make_bridge(config.training, untraced, config.data_path / "jobs")
    verifier = VerificationSandbox(store, untraced, config.verification)
    orchestrator = Orchestrator(config, store, engine, insights, EnvironmentGenerator(config.envgen),
                                bridge, verifier, untraced)
    trigger = Trigger(store, config.trigger, has_backlog=orchestrator.has_backlog)
    return System(config, store, telemetry, engine, Agent(engine, telemetry, traced, store),
                  insights, orchestrator, trigger)
