"""Policies and rollouts.

A policy maps (task prompt, history of commands and observations) to the next
shell command. `rollout` drives any policy through an `RLEnvironment`; the live
agent, the trainer and the verification sandbox all use it.

`LocalPolicy` is a small trainable reference policy (a linear softmax over
command templates). It exists so the whole loop can run and be tested offline;
production deployments use an LLM policy such as `TinkerPolicy`.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .envgen import RLEnvironment, task_commands

AGENT_SYSTEM_PROMPT = """You are an autonomous agent working in a Linux shell inside a sandbox. \
You are given a task and you complete it by running commands one at a time; after each command \
you are shown its output and exit status.

Reply with the single next command inside a ```bash fenced block. Before the block you may write \
one short sentence of reasoning. When a command fails, read the error, investigate the cause and \
fix it instead of repeating the same command. When the task is complete, reply with the single \
word DONE and no command."""


@dataclass
class Action:
    command: str | None  # None means the policy is finished
    text: str = ""
    meta: dict = field(default_factory=dict)  # backend-specific (tokens, logprobs, features)


class Policy(Protocol):
    def act(self, prompt: str, history: list[tuple[str, str]]) -> Action: ...


def parse_action(text: str) -> str | None:
    """Extract the command from a model reply; None when the model says DONE."""
    fence = re.search(r"```(?:bash|sh|shell)?\s*\n(.*?)```", text, re.S)
    if fence and fence.group(1).strip():
        return fence.group(1).strip()
    if re.search(r"\bDONE\b", text):
        return None
    for line in text.strip().splitlines():
        line = line.strip()
        if line.startswith("$ "):
            return line[2:].strip()
    stripped = text.strip()
    return stripped if stripped and "\n" not in stripped else None


def build_messages(prompt: str, history: list[tuple[str, str]]) -> list[dict]:
    messages = [{"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": f"Task: {prompt}"}]
    for command, observation in history:
        messages.append({"role": "assistant", "content": f"```bash\n{command}\n```"})
        messages.append({"role": "user", "content": observation})
    return messages


@dataclass
class Step:
    action: Action
    observation: str
    reward: float


@dataclass
class Trajectory:
    spec_id: str
    steps: list[Step] = field(default_factory=list)
    solved: bool = False

    @property
    def total_reward(self) -> float:
        return sum(s.reward for s in self.steps)


def rollout(policy: Policy, env: RLEnvironment,
            on_step: Callable[[int, Action, RLEnvironment], None] | None = None) -> Trajectory:
    """Run one episode. The environment is reset here and closed by the caller."""
    prompt = env.reset()
    traj = Trajectory(spec_id=env.spec.id)
    history: list[tuple[str, str]] = []
    while len(traj.steps) < env.spec.max_steps:
        action = policy.act(prompt, history)
        if action.command is None:
            traj.solved = env.solved()
            if traj.steps:
                traj.steps[-1].reward += 1.0 if traj.solved else 0.0
            break
        result = env.step(action.command)
        if on_step:
            on_step(len(traj.steps) + 1, action, env)
        traj.steps.append(Step(action, result.observation, result.reward))
        history.append((action.command, result.observation))
        if result.done:
            traj.solved = result.solved
            break
    return traj


# ---- LocalPolicy: the offline reference policy --------------------------------

ACTIONS = ("run", "chmod", "inspect", "help", "swap_flag", "restore", "path_fix", "pythonpath", "done")
_ERRORS = (
    ("perm", r"permission denied|operation not permitted"),
    ("enoent", r"no such file or directory|cannot (open|read|stat)"),
    ("notfound", r": not found|command not found"),
    ("badopt", r"unrecogni[sz]ed option|invalid option|unknown option|usage:"),
    ("nomodule", r"no module named|modulenotfounderror"),
)
N_FEATURES = 3 + len(_ERRORS) + len(ACTIONS)


def _done_commands(commands: list[str], history: list[tuple[str, str]]) -> int:
    """Index of the first task command that has not yet succeeded."""
    idx = 0
    for task in commands:
        try:
            key = [t for t in shlex.split(task) if not t.startswith("-")]
        except ValueError:
            key = [task]
        if any(all(k in cmd for k in key) and obs.rstrip().endswith("[exit 0]") and not cmd.endswith("--help")
               for cmd, obs in history):
            idx += 1
        else:
            break
    return idx


def _kind_of(command: str) -> int:
    """Which template a past command came from (repairs are recognisable by shape)."""
    if command.startswith("chmod -R"):
        kind = "chmod"
    elif command.startswith("ls -laR"):
        kind = "inspect"
    elif command.endswith("--help"):
        kind = "help"
    elif command.startswith("[ -e "):
        kind = "restore"
    elif command.startswith("f=$("):
        kind = "swap_flag"
    elif command.startswith("PATH="):
        kind = "path_fix"
    elif command.startswith("PYTHONPATH="):
        kind = "pythonpath"
    else:
        kind = "run"
    return ACTIONS.index(kind)


class LocalPolicy:
    """Linear softmax over command templates, trained with REINFORCE.

    Untrained, it knows only how to run the commands a task names and stop;
    training teaches it which repair to try for which error.
    """

    def __init__(self, weights: np.ndarray | None = None, sample: bool = False,
                 temperature: float = 1.0, seed: int | None = None):
        if weights is None:
            weights = np.zeros((len(ACTIONS), N_FEATURES))
            weights[ACTIONS.index("run"), 0] = 2.0  # bias: run the task's commands
            weights[ACTIONS.index("done"), 1] = 6.0  # stop once every command has succeeded
        self.weights = weights
        self.sample = sample
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)

    def features(self, prompt: str, history: list[tuple[str, str]]) -> tuple[np.ndarray, str | None]:
        commands = task_commands(prompt)
        idx = _done_commands(commands, history)
        current = commands[idx] if idx < len(commands) else None
        x = np.zeros(N_FEATURES)
        x[0] = 1.0
        x[1] = 1.0 if current is None else 0.0
        last_obs = history[-1][1].lower() if history else ""
        x[2] = 1.0 if history and not last_obs.rstrip().endswith("[exit 0]") else 0.0
        for i, (_, pattern) in enumerate(_ERRORS):
            x[3 + i] = 1.0 if re.search(pattern, last_obs) else 0.0
        if history:
            x[3 + len(_ERRORS) + _kind_of(history[-1][0])] = 1.0
        return x, current

    def act(self, prompt: str, history: list[tuple[str, str]]) -> Action:
        x, current = self.features(prompt, history)
        logits = self.weights @ x / self.temperature
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        a = int(self.rng.choice(len(ACTIONS), p=probs)) if self.sample else int(np.argmax(probs))
        command = self._render(ACTIONS[a], current, history)
        return Action(command, text=ACTIONS[a], meta={"x": x, "a": a, "probs": probs})

    @staticmethod
    def _render(kind: str, current: str | None, history: list[tuple[str, str]]) -> str | None:
        if kind == "done":
            return None
        if kind == "chmod":
            return "chmod -R u+rwx ."
        if kind == "inspect":
            return "ls -laR . | head -60"
        if current is None:
            return "true"
        argv = shlex.split(current.split(">")[0])
        if kind == "help":
            return f"{argv[0]} --help"
        if kind == "swap_flag":
            # Replace the command's first option with the one its --help documents.
            old = [t for t in argv[1:] if t.startswith("-")]
            if not old:
                return current
            lookup = (f"f=$({argv[0]} --help 2>&1 | grep -oE -- '--[a-z][a-z-]+' | "
                      f"grep -vx -- '--help' | head -1)")
            return f'{lookup}; {current.replace(old[0], chr(34) + "$f" + chr(34), 1)}'
        if kind == "restore":
            paths = [t for t in argv[1:] if not t.startswith("-") and "/" in t]
            fixes = [
                f'[ -e {p} ] || {{ f=$(find . -type f -name "{p.rsplit("/", 1)[-1]}*" | head -1); '
                f'[ -n "$f" ] && cp "$f" {p}; }}' for p in paths
            ]
            return "; ".join(fixes) if fixes else current
        if kind == "path_fix":
            return (f'PATH="$(dirname "$(find "$PWD" -type f -name {shlex.quote(argv[0])} | head -1)")'
                    f':$PATH" {current}')
        if kind == "pythonpath":
            last = history[-1][1] if history else ""
            m = re.search(r"No module named '([\w.]+)'", last)
            if not m:
                return current
            return (f'PYTHONPATH="$(dirname "$(find "$PWD" -name {m.group(1)}.py | head -1)")" {current}')
        return current

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "format": "selfforge-local-policy/1", "actions": list(ACTIONS),
            "n_features": N_FEATURES, "weights": self.weights.tolist(),
        }))

    @classmethod
    def load(cls, path: str | Path, **kwargs) -> "LocalPolicy":
        raw = json.loads(Path(path).read_text())
        if raw.get("format") != "selfforge-local-policy/1" or raw["actions"] != list(ACTIONS):
            raise ValueError(f"{path}: not a compatible local policy file")
        weights = np.array(raw["weights"], dtype=np.float64)
        if weights.shape != (len(ACTIONS), N_FEATURES) or not np.isfinite(weights).all():
            raise ValueError(f"{path}: malformed weights")
        return cls(weights, **kwargs)


def reinforce_update(policy: LocalPolicy, trajectories: list[Trajectory], lr: float,
                     entropy_bonus: float = 0.01) -> None:
    """One policy-gradient step on batch-standardised returns."""
    if not trajectories:
        return
    returns = np.array([t.total_reward for t in trajectories])
    scale = returns.std() + 1e-6
    grad = np.zeros_like(policy.weights)
    for traj, ret in zip(trajectories, returns):
        advantage = (ret - returns.mean()) / scale
        for step in traj.steps:
            x, a, probs = step.action.meta["x"], step.action.meta["a"], step.action.meta["probs"]
            onehot = np.zeros(len(ACTIONS))
            onehot[a] = 1.0
            grad += advantage * np.outer(onehot - probs, x)
            logp = np.log(probs + 1e-12)
            entropy = -(probs * logp).sum()
            grad += entropy_bonus * np.outer(-probs * (logp + entropy), x)
    policy.weights += lr * grad / len(trajectories) / policy.temperature
