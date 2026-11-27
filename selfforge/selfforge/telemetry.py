"""Telemetry manager: ingests execution traces and tags episodes Success/Failure
against the user-defined goal."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from .sandbox import ExecResult, Sandbox, save_raw_trace
from .store import Store

OUTPUT_LIMIT = 8000


@dataclass
class Goal:
    """What the user asked for, and how to tell whether it happened.

    `checks` are shell commands run in the sandbox after the agent stops; the
    episode is a Success only if all exit 0. `setup` (run as root before the
    agent starts) makes the task replayable, which is what lets a successful
    episode serve later as a regression test.
    """

    description: str
    checks: list[str] = field(default_factory=list)
    setup: list[str] = field(default_factory=list)
    success_pattern: str | None = None  # regex on terminal output, for traces without a sandbox
    max_steps: int = 20

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "Goal":
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__ if k in raw})

    @property
    def replayable(self) -> bool:
        return bool(self.checks)


def _clip(text: str) -> str:
    if len(text) <= OUTPUT_LIMIT:
        return text
    half = OUTPUT_LIMIT // 2
    return text[:half] + f"\n...[{len(text) - OUTPUT_LIMIT} bytes elided]...\n" + text[-half:]


class TelemetryManager:
    def __init__(self, store: Store, traces_dir: str | Path):
        self.store = store
        self.traces_dir = Path(traces_dir)

    def begin_episode(self, goal: Goal, model_version: str | None = None) -> str:
        return self.store.create_episode(goal.to_dict(), model_version)

    def record_exec(self, episode_id: str, result: ExecResult, step: int) -> None:
        """Log one command: terminal output, every parsed syscall and file op.
        The complete raw strace output is kept gzip-compressed on disk."""
        trace_path = None
        if result.raw_trace:
            trace_path = self.traces_dir / episode_id / f"{step:04d}.strace.gz"
            save_raw_trace(trace_path, result.raw_trace)
        events: list[tuple[str, dict]] = [(
            "command",
            {
                "step": step, "command": result.command, "user": result.user,
                "exit_code": result.exit_code, "timed_out": result.timed_out,
                "duration": round(result.duration, 4),
                "stdout": _clip(result.stdout), "stderr": _clip(result.stderr),
                "syscall_total": result.syscall_total,
                "syscall_counts": result.syscall_counts, "error_counts": result.error_counts,
                "raw_trace": str(trace_path) if trace_path else None,
            },
        )]
        events += [("syscall", {"step": step, **s}) for s in result.syscalls]
        events += [("file_op", {"step": step, **f}) for f in result.file_ops]
        self.store.add_events(episode_id, events)

    def record_agent(self, episode_id: str, step: int, text: str) -> None:
        self.store.add_events(episode_id, [("agent", {"step": step, "text": _clip(text)})])

    def finish_episode(self, episode_id: str, goal: Goal, sandbox: Sandbox | None = None) -> str:
        """Tag the episode. With a sandbox the goal's checks decide; otherwise
        the success pattern or the final exit code does."""
        status = "success" if self._evaluate(episode_id, goal, sandbox) else "failure"
        self.store.finish_episode(episode_id, status)
        return status

    def _evaluate(self, episode_id: str, goal: Goal, sandbox: Sandbox | None) -> bool:
        if sandbox is not None and goal.checks:
            passed = True
            events = []
            for check in goal.checks:
                res = sandbox.exec(check, user="root", trace=False)
                events.append(("goal_check", {
                    "check": check, "exit_code": res.exit_code, "output": _clip(res.output),
                }))
                passed = passed and res.ok
            self.store.add_events(episode_id, events)
            return passed
        commands = [e["payload"] for e in self.store.get_events(episode_id, ("command",))]
        if not commands:
            return False
        if goal.success_pattern:
            text = "\n".join(c["stdout"] + c["stderr"] for c in commands)
            return re.search(goal.success_pattern, text, re.M) is not None
        return commands[-1]["exit_code"] == 0

    def ingest(self, records: Iterable[dict]) -> list[tuple[str, str]]:
        """Ingest externally captured raw traces (one dict per episode):

            {"goal": {...Goal...}, "model_version": "...",
             "steps": [{"command", "exit_code", "stdout", "stderr", "strace"?}, ...]}

        Returns [(episode_id, status)].
        """
        out = []
        for rec in records:
            goal = Goal.from_dict(rec["goal"])
            eid = self.begin_episode(goal, rec.get("model_version"))
            for i, step in enumerate(rec.get("steps", []), 1):
                res = ExecResult(
                    command=step["command"], exit_code=int(step.get("exit_code", 0)),
                    stdout=step.get("stdout", ""), stderr=step.get("stderr", ""),
                    duration=float(step.get("duration", 0.0)),
                    timed_out=bool(step.get("timed_out", False)),
                )
                if step.get("strace"):
                    from .sandbox import parse_strace

                    res.raw_trace = step["strace"].encode()
                    parsed = parse_strace(step["strace"])
                    res.syscalls, res.file_ops = parsed["syscalls"], parsed["file_ops"]
                    res.syscall_counts, res.error_counts = parsed["counts"], parsed["errors"]
                    res.syscall_total = parsed["total"]
                self.record_exec(eid, res, i)
            out.append((eid, self.finish_episode(eid, goal)))
        return out

    def ingest_jsonl(self, path: str | Path) -> list[tuple[str, str]]:
        with open(path) as fh:
            return self.ingest(json.loads(line) for line in fh if line.strip())
