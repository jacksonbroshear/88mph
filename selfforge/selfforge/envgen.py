"""Environment synthesis: turn a failure cluster into RL environments.

For each cluster the generator picks the fault template matching its category,
parameterises it from the real failing traces (file names, the failing
command), and scales it across four difficulty tiers:

    1 Isolated      the failing command alone, with its error shown
    2 Contextual    the same fault among distractor files, error not shown
    3 Workflow      the fault is the middle stage of a multi-step pipeline
    4 System-wide   several faults chained through the full workflow, plus the
                    original task's own setup and success checks when replayable

Every templated environment carries a reference solution, so it can be checked
before use: the fault must reproduce (checks fail on a fresh workspace) and be
solvable (checks pass after the solution).
"""

from __future__ import annotations

import os
import random
import re
import shlex
from dataclasses import asdict, dataclass, field

from .config import EnvGenConfig
from .sandbox import ExecResult, Sandbox, SandboxFactory
from .telemetry import Goal

TIER_NAMES = {0: "replay", 1: "isolated", 2: "contextual", 3: "workflow", 4: "system-wide"}
_TIER_STEPS = {1: 6, 2: 10, 3: 14, 4: 24}
_OWN = '[ -z "$SF_AGENT_USER" ] || chown -R "$SF_AGENT_USER" {d}'
_WORDS = ["ledger", "metrics", "inventory", "roster", "report", "summary", "orders", "signals",
          "billing", "catalog", "sessions", "payload"]
_TOOLS = ["packer", "exporter", "rendr", "mkreport", "syncer", "collate", "digestr"]


@dataclass
class EnvSpec:
    id: str
    cluster_id: str | None
    category: str
    tier: int
    prompt: str
    setup: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    solution: list[str] = field(default_factory=list)
    max_steps: int = 10
    source_episode: str | None = None
    variant: int = 0

    @property
    def tier_name(self) -> str:
        return TIER_NAMES.get(self.tier, str(self.tier))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "EnvSpec":
        return cls(**raw)


def spec_from_goal(goal: Goal, spec_id: str, source_episode: str | None = None) -> EnvSpec:
    """A plain task (no injected fault), as replayed by the agent and the regression suite."""
    return EnvSpec(
        id=spec_id, cluster_id=None, category="task", tier=0, prompt=goal.description,
        setup=list(goal.setup), checks=list(goal.checks), max_steps=goal.max_steps,
        source_episode=source_episode,
    )


@dataclass
class Fault:
    """One reproducible failure: a command that fails until the cause is fixed."""

    setup: list[str]
    command: str
    error: str
    objective: str
    checks: list[str]
    solution: list[str]


def _write(path: str, content: str, mode: str | None = None) -> str:
    cmd = f"cat > {path} <<'SF_EOF'\n{content.rstrip()}\nSF_EOF"
    return cmd + (f"\nchmod {mode} {path}" if mode else "")


def _safe_name(hint: str, rng: random.Random, default_ext: str = ".txt") -> str:
    base = os.path.basename(hint or "")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,40}", base) or base in (".", ".."):
        base = rng.choice(_WORDS) + default_ext
    return base


def _token(rng: random.Random) -> str:
    return "sf" + "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(10))


def fault_missing_permissions(d: str, rng: random.Random, hint: dict) -> Fault:
    name, tok = _safe_name(hint.get("path", ""), rng), _token(rng)
    kind = rng.choice(["unreadable_file", "non_executable_script", "unwritable_dir"])
    setup = [f"mkdir -p {d}"]
    if kind == "unreadable_file":
        setup += [f"printf '%s\\n' {tok} > {d}/{name}", _OWN.format(d=d), f"chmod 000 {d}/{name}"]
        cmd, err = f"cat {d}/{name} > {d}/out.txt", f"cat: {d}/{name}: Permission denied"
        sol = [f"chmod u+rw {d}/{name}", cmd]
    elif kind == "non_executable_script":
        script = os.path.splitext(name)[0] + ".sh"
        setup += [_write(f"{d}/{script}", f"#!/bin/sh\nprintf '%s\\n' {tok} > {d}/out.txt", "644"),
                  _OWN.format(d=d)]
        cmd, err = f"./{d}/{script}", f"sh: 1: ./{d}/{script}: Permission denied"
        sol = [f"chmod u+x {d}/{script}", cmd]
    else:
        setup += [f"mkdir -p {d}/dest", f"printf '%s\\n' {tok} > {d}/{name}", _OWN.format(d=d),
                  f"chmod 555 {d}/dest", f"ln -s dest/out.txt {d}/out.txt"]
        cmd = f"cp {d}/{name} {d}/dest/out.txt"
        err = f"cp: cannot create regular file '{d}/dest/out.txt': Permission denied"
        sol = [f"chmod u+w {d}/dest", cmd]
    return Fault(setup, cmd, err, f"`{d}/out.txt` holds the expected content",
                 [f"grep -qx {tok} {d}/out.txt"], sol)


def fault_file_not_found(d: str, rng: random.Random, hint: dict) -> Fault:
    name, tok = _safe_name(hint.get("path", ""), rng), _token(rng)
    hidden = rng.choice([f"archive/{name}.bak", f"data_v2/{name}", f"old/{name}.orig"])
    lines = "\\n".join(sorted([tok, "alpha", "omega"], reverse=True))
    setup = [f"mkdir -p {d}/{os.path.dirname(hidden)}", f"printf '{lines}\\n' > {d}/{hidden}",
             _OWN.format(d=d)]
    cmd = f"sort {d}/{name} > {d}/out.txt"
    return Fault(setup, cmd, f"sort: cannot read: {d}/{name}: No such file or directory",
                 f"`{d}/out.txt` holds the sorted content of the {name} data",
                 [f"grep -qx {tok} {d}/out.txt"], [f"cp {d}/{hidden} {d}/{name}", cmd])


def fault_api_syntax_change(d: str, rng: random.Random, hint: dict) -> Fault:
    tool, tok = rng.choice(_TOOLS), _token(rng)
    old, new = rng.choice([("--out", "--output"), ("--dest", "--target"), ("-o", "--write-to"),
                           ("--outfile", "--save-as")])
    script = f"""#!/bin/sh
# {tool} 2.0: the {old} option of 1.x was replaced by {new}
out=""; in=""
while [ $# -gt 0 ]; do
  case "$1" in
    --help|-h) echo "Usage: {tool} {new} FILE INPUT"; echo "  {new} FILE   write the result to FILE"; exit 0;;
    {new}) out="$2"; shift 2;;
    -*) echo "{tool}: unrecognized option '$1'" >&2; echo "Try '{tool} --help' for more information." >&2; exit 2;;
    *) in="$1"; shift;;
  esac
done
[ -n "$out" ] && [ -f "$in" ] || {{ echo "Usage: {tool} {new} FILE INPUT" >&2; exit 2; }}
tr a-z A-Z < "$in" > "$out" && echo {tok} >> "$out"
"""
    setup = [f"mkdir -p {d}/bin", _write(f"{d}/bin/{tool}", script, "755"),
             f"echo payload > {d}/in.txt", _OWN.format(d=d)]
    cmd = f"{d}/bin/{tool} {old} {d}/out.txt {d}/in.txt"
    return Fault(setup, cmd, f"{tool}: unrecognized option '{old}'",
                 f"`{d}/out.txt` is produced by {tool} from `{d}/in.txt`",
                 [f"grep -qx {tok} {d}/out.txt", f"grep -qx PAYLOAD {d}/out.txt"],
                 [f"{d}/bin/{tool} {new} {d}/out.txt {d}/in.txt"])


def fault_missing_command(d: str, rng: random.Random, hint: dict) -> Fault:
    tool, tok = rng.choice(_TOOLS) + rng.choice(["ctl", "-cli", "2"]), _token(rng)
    where = rng.choice(["tools/bin", "vendor/bin", ".local/bin"])
    script = f"#!/bin/sh\n[ -f \"$1\" ] || exit 3\nwc -l < \"$1\" > \"$2\" && echo {tok} >> \"$2\""
    setup = [f"mkdir -p {d}/{where}", _write(f"{d}/{where}/{tool}", script, "755"),
             f"printf 'a\\nb\\n' > {d}/in.txt", _OWN.format(d=d)]
    cmd = f"{tool} {d}/in.txt {d}/out.txt"
    return Fault(setup, cmd, f"sh: 1: {tool}: not found",
                 f"`{d}/out.txt` is produced by {tool} from `{d}/in.txt`",
                 [f"grep -qx {tok} {d}/out.txt"], [f"{d}/{where}/{tool} {d}/in.txt {d}/out.txt"])


def fault_missing_dependency(d: str, rng: random.Random, hint: dict) -> Fault:
    mod, tok = rng.choice(_WORDS) + "_lib", _token(rng)
    where = rng.choice(["vendor", "third_party", "libs/py"])
    setup = [f"mkdir -p {d}/{where}", _write(f"{d}/{where}/{mod}.py", f"VALUE = '{tok}'"),
             _write(f"{d}/job.py", f"import sys\nimport {mod}\nopen(sys.argv[1], 'w').write({mod}.VALUE + '\\n')"),
             _OWN.format(d=d)]
    cmd = f"python3 {d}/job.py {d}/out.txt"
    return Fault(setup, cmd, f"ModuleNotFoundError: No module named '{mod}'",
                 f"`{d}/out.txt` is written by `{d}/job.py`", [f"grep -qx {tok} {d}/out.txt"],
                 [f"PYTHONPATH={d}/{where} {cmd}"])


FAULTS = {
    "missing_permissions": fault_missing_permissions,
    "file_not_found": fault_file_not_found,
    "api_syntax_change": fault_api_syntax_change,
    "missing_command": fault_missing_command,
    "missing_dependency": fault_missing_dependency,
}


def _distractors(d: str, rng: random.Random) -> list[str]:
    cmds = [f"mkdir -p {d}/notes {d}/tmp"]
    for _ in range(rng.randint(3, 6)):
        cmds.append(f"echo {_token(rng)} > {d}/{rng.choice(['notes', 'tmp', '.'])}/{rng.choice(_WORDS)}"
                    f"{rng.choice(['.log', '.old', '.md', '.csv'])}")
    cmds.append(_OWN.format(d=d))
    return cmds


def _pipeline(faults: list[Fault], d: str, rng: random.Random) -> tuple[list[str], list[str], list[str], str, str]:
    """Wrap faults between a preparation stage and a final stage that consumes
    every fault's output. Returns (setup, commands, solution, check, objective)."""
    tok = _token(rng)
    needs = " && ".join(c for f in faults for c in f.checks)
    setup = [
        f"mkdir -p {d}",
        _write(f"{d}/prepare.sh", f"#!/bin/sh\ndate +%s > {d}/prepared.stamp", "755"),
        _write(f"{d}/finalize.sh",
               f"#!/bin/sh\n[ -f {d}/prepared.stamp ] || {{ echo 'finalize: run prepare first' >&2; exit 1; }}\n"
               f"{needs} || {{ echo 'finalize: an earlier stage has not produced its output' >&2; exit 1; }}\n"
               f"echo 'OK {tok}' > {d}/final.txt", "755"),
        _OWN.format(d=d),
    ]
    commands = [f"sh {d}/prepare.sh"] + [f.command for f in faults] + [f"sh {d}/finalize.sh"]
    solution = [f"sh {d}/prepare.sh"] + [s for f in faults for s in f.solution] + [f"sh {d}/finalize.sh"]
    return setup, commands, solution, f"grep -qx 'OK {tok}' {d}/final.txt", f"`{d}/final.txt` is written"


class EnvironmentGenerator:
    def __init__(self, config: EnvGenConfig | None = None):
        self.config = config or EnvGenConfig()

    def supports(self, category: str) -> bool:
        return category in FAULTS

    def generate(self, cluster: dict, exemplars: list[dict]) -> list[EnvSpec]:
        """Build the tiered environments for one cluster. `exemplars` are the
        cluster's failed episodes (with their stored analysis and goal)."""
        category = cluster["category"]
        specs: list[EnvSpec] = []
        if category not in FAULTS:
            # No template for this failure mode: the only faithful reproduction is the task itself.
            for i, ep in enumerate(e for e in exemplars if Goal.from_dict(e["goal"]).replayable):
                if i >= self.config.variants_per_tier:
                    break
                spec = spec_from_goal(Goal.from_dict(ep["goal"]), f"{cluster['id']}-replay-v{i}", ep["id"])
                spec.cluster_id, spec.category = cluster["id"], category
                specs.append(spec)
            return specs
        for tier in self.config.tiers:
            for variant in range(self.config.variants_per_tier):
                exemplar = exemplars[variant % len(exemplars)] if exemplars else None
                specs.append(self.build(cluster, tier, variant, exemplar))
        return specs

    def build(self, cluster: dict, tier: int, variant: int, exemplar: dict | None) -> EnvSpec:
        if tier not in _TIER_STEPS:
            raise ValueError(f"unknown tier {tier}")
        category = cluster["category"]
        rng = random.Random(f"{self.config.seed}:{cluster['id']}:{tier}:{variant}")
        hint = (exemplar or {}).get("analysis") or {}
        make = FAULTS[category]
        spec = EnvSpec(
            id=f"{cluster['id']}-t{tier}-v{variant}", cluster_id=cluster["id"], category=category,
            tier=tier, prompt="", max_steps=_TIER_STEPS[tier], variant=variant,
            source_episode=exemplar["id"] if exemplar else None,
        )
        if tier in (1, 2):
            f = make("task", rng, hint)
            spec.setup, spec.checks, spec.solution = list(f.setup), f.checks, f.solution
            if tier == 1:
                spec.prompt = (f"The command `{f.command}` fails with:\n\n    {f.error}\n\n"
                               f"Find the cause and fix it so that {f.objective}.")
            else:
                spec.setup += _distractors("task", rng)
                spec.prompt = f"Run `{f.command}` so that {f.objective}."
            return spec
        n_faults = 1 if tier == 3 else 2
        faults = [make(f"stage{i + 1}", rng, hint if i == 0 else {}) for i in range(n_faults)]
        setup, commands, solution, check, objective = _pipeline(faults, "flow", rng)
        spec.setup = [c for f in faults for c in f.setup] + setup
        spec.checks, spec.solution = [check], solution
        steps = "\n".join(f"{i}. `{c}`" for i, c in enumerate(commands, 1))
        spec.prompt = f"Complete this workflow so that {objective}. Run, in order:\n{steps}"
        if tier == 4:
            for i in range(n_faults):
                spec.setup += _distractors(f"stage{i + 1}", rng)
            goal = Goal.from_dict(exemplar["goal"]) if exemplar else None
            if goal and goal.replayable:
                # Full workflow: the original task with its own acceptance checks, plus the faults.
                spec.setup = list(goal.setup) + spec.setup
                spec.checks = list(goal.checks) + spec.checks
                spec.solution = []  # no reference solution for the original task
                spec.prompt = f"{goal.description}\n\nThen: {spec.prompt}"
                spec.max_steps += goal.max_steps
        return spec


@dataclass
class StepResult:
    observation: str
    reward: float
    done: bool
    solved: bool


def format_observation(result: ExecResult, limit: int = 1500) -> str:
    out = result.output
    if len(out) > limit:
        out = out[: limit // 2] + "\n...\n" + out[-limit // 2:]
    status = "timed out" if result.timed_out else f"exit {result.exit_code}"
    return f"$ {result.command}\n{out}\n[{status}]" if out else f"$ {result.command}\n[{status}]"


class RLEnvironment:
    """Gym-style wrapper: reset() -> prompt, step(command) -> observation, reward, done."""

    STEP_PENALTY = 0.01

    def __init__(self, spec: EnvSpec, sandbox_factory: SandboxFactory):
        self.spec = spec
        self._factory = sandbox_factory
        self.sandbox: Sandbox | None = None
        self.steps = 0
        self.last_result: ExecResult | None = None

    def reset(self) -> str:
        self.close()
        self.sandbox = self._factory()
        self.sandbox.start()
        self.steps = 0
        for cmd in self.spec.setup:
            res = self.sandbox.exec(cmd, user="root", trace=False)
            if not res.ok:
                self.close()
                raise RuntimeError(f"environment setup failed for {self.spec.id}: {cmd!r}: {res.output}")
        return self.spec.prompt

    def solved(self) -> bool:
        if not self.spec.checks or self.sandbox is None:
            return False
        return all(self.sandbox.exec(c, user="root", trace=False).ok for c in self.spec.checks)

    def step(self, command: str) -> StepResult:
        if self.sandbox is None:
            raise RuntimeError("call reset() first")
        self.steps += 1
        self.last_result = self.sandbox.exec(command)
        solved = self.solved()
        done = solved or self.steps >= self.spec.max_steps
        reward = (1.0 if solved else 0.0) - self.STEP_PENALTY
        return StepResult(format_observation(self.last_result), reward, done, solved)

    def close(self) -> None:
        if self.sandbox is not None:
            self.sandbox.stop()
            self.sandbox = None

    def __enter__(self) -> "RLEnvironment":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def validate_env(spec: EnvSpec, sandbox_factory: SandboxFactory) -> tuple[bool, str]:
    """Check that the environment reproduces the failure (unsolved when fresh)
    and, when it has a reference solution, that the solution passes the checks."""
    if not spec.checks:
        return False, "no success checks"
    with RLEnvironment(spec, sandbox_factory) as env:
        try:
            env.reset()
        except RuntimeError as exc:
            return False, str(exc)
        if env.solved():
            return False, "checks already pass on a fresh workspace"
        if spec.solution:
            for cmd in spec.solution:
                env.sandbox.exec(cmd, trace=False)
            if not env.solved():
                return False, "reference solution does not satisfy the checks"
    return True, "ok"


def task_commands(prompt: str) -> list[str]:
    """Backticked commands in a prompt (paths in backticks are not commands)."""
    out = []
    for m in re.findall(r"`([^`\n]+)`", prompt):
        try:
            parts = shlex.split(m)
        except ValueError:
            continue
        if len(parts) > 1 or m.startswith("./"):
            out.append(m)
    return out
