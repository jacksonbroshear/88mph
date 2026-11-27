"""Configuration, loaded from a TOML file (see selfforge/selfforge.example.toml)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class SandboxConfig:
    backend: str = "docker"  # "docker" | "local"
    image: str = "selfforge-sandbox:latest"
    trace: str = "all"  # strace -e trace= expression ("all" logs every syscall)
    command_timeout: float = 60.0
    memory: str = "1g"
    pids_limit: int = 256
    network: str = "none"
    max_syscall_events: int = 2000  # per command, in the DB; raw trace is kept in full on disk


@dataclass
class InsightsConfig:
    reasoner: str = "heuristic"  # "heuristic" | "claude"
    model: str = "claude-opus-5-5"
    similarity_threshold: float = 0.55
    embedding_dim: int = 512


@dataclass
class EnvGenConfig:
    tiers: list[int] = field(default_factory=lambda: [1, 2, 3, 4])
    variants_per_tier: int = 2
    seed: int = 0


@dataclass
class TrainingConfig:
    bridge: str = "tinker"  # "tinker" | "local"
    base_model: str = "Qwen/Qwen3-8B"
    lora_rank: int = 32
    iterations: int = 20
    group_size: int = 4  # rollouts per environment per iteration
    learning_rate: float = 1e-5
    max_tokens: int = 256
    poll_interval: float = 5.0
    timeout: float = 6 * 3600.0


@dataclass
class TriggerConfig:
    failure_threshold: int = 20  # run as soon as this many unprocessed failures exist
    idle_window_start: int = 1  # local hour, inclusive
    idle_window_end: int = 5  # local hour, exclusive
    idle_min_failures: int = 1
    max_load_per_cpu: float = 0.5
    poll_seconds: float = 60.0


@dataclass
class VerificationConfig:
    regression_sample: int = 20  # previously successful tasks to replay
    trials: int = 1
    regression_tolerance: float = 0.0  # candidate may be at most this much below baseline
    solve_threshold: float = 0.8  # target-env solve rate to call a cluster "solved"
    min_improvement: float = 0.05  # required gain on target envs to swap at all
    seed: int = 0


@dataclass
class LoopConfig:
    max_attempts_per_cluster: int = 3
    cooldown_hours: float = 12.0  # doubled after every failed attempt
    max_reopens: int = 2  # times a "solved" cluster may be reopened by new failures
    max_clusters_per_cycle: int = 3
    min_cluster_size: int = 1


@dataclass
class Config:
    data_dir: str = ".selfforge"
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    insights: InsightsConfig = field(default_factory=InsightsConfig)
    envgen: EnvGenConfig = field(default_factory=EnvGenConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def db_path(self) -> Path:
        return self.data_path / "state.db"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        cfg = cls()
        for f in fields(cls):
            if f.name not in raw:
                continue
            current = getattr(cfg, f.name)
            if hasattr(current, "__dataclass_fields__"):
                known = {x.name for x in fields(current)}
                unknown = set(raw[f.name]) - known
                if unknown:
                    raise ValueError(f"unknown keys in [{f.name}]: {sorted(unknown)}")
                for key, value in raw[f.name].items():
                    setattr(current, key, value)
            else:
                setattr(cfg, f.name, raw[f.name])
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config sections: {sorted(unknown)}")
        return cfg

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            default = Path("selfforge.toml")
            if not default.exists():
                return cls()
            path = default
        with open(path, "rb") as fh:
            return cls.from_dict(tomllib.load(fh))
