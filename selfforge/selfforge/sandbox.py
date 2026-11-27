"""Agent execution sandboxes.

`DockerSandbox` is the production environment: one locked-down container per
episode, every command run under strace so syscalls, file operations and
terminal output are all captured. `LocalSandbox` gives the same interface on
the host (a throwaway directory, optional strace) for development and tests.
"""

from __future__ import annotations

import gzip
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from .config import SandboxConfig

_LINE = re.compile(
    r"^(?P<pid>\d+)\s+(?P<name>\w+)\((?P<args>.*)\)\s+=\s+(?P<ret>-?\d+|\?|0x[0-9a-f]+)"
    r"(?:\s+(?P<errno>E[A-Z0-9]+)\s+\((?P<msg>[^)]*)\))?"
)
_RESUMED = re.compile(
    r"^(?P<pid>\d+)\s+<\.\.\.\s+(?P<name>\w+)\s+resumed>(?P<args>.*)\)\s+=\s+(?P<ret>-?\d+|\?|0x[0-9a-f]+)"
    r"(?:\s+(?P<errno>E[A-Z0-9]+)\s+\((?P<msg>[^)]*)\))?"
)
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"')

_FILE_OPS = {
    "open": "open", "openat": "open", "openat2": "open", "creat": "create",
    "unlink": "delete", "unlinkat": "delete", "rmdir": "delete",
    "rename": "rename", "renameat": "rename", "renameat2": "rename",
    "mkdir": "mkdir", "mkdirat": "mkdir",
    "chmod": "chmod", "fchmodat": "chmod", "chown": "chown", "fchownat": "chown",
    "execve": "exec", "symlink": "link", "symlinkat": "link", "link": "link", "linkat": "link",
    "truncate": "write", "stat": "stat", "lstat": "stat", "newfstatat": "stat", "statx": "stat",
    "access": "stat", "faccessat": "stat", "faccessat2": "stat", "readlink": "stat",
    "readlinkat": "stat", "chdir": "chdir",
}
_NOISE_PREFIXES = ("/lib", "/usr/lib", "/etc/ld.so", "/proc/", "/sys/", "/dev/", "/usr/share/locale")


@dataclass
class ExecResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration: float
    timed_out: bool = False
    user: str = "agent"
    syscalls: list[dict] = field(default_factory=list)
    file_ops: list[dict] = field(default_factory=list)
    syscall_counts: dict[str, int] = field(default_factory=dict)
    error_counts: dict[str, int] = field(default_factory=dict)
    syscall_total: int = 0
    raw_trace: bytes = b""

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    @property
    def output(self) -> str:
        return (self.stdout + self.stderr).strip()


def parse_strace(text: str, max_events: int = 2000) -> dict:
    """Turn `strace -f -o` output into structured syscall and file-op records.

    Failing syscalls are always kept; successful ones fill the remaining
    budget. Counts cover every call regardless of the cap.
    """
    counts: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    failed: list[dict] = []
    succeeded: list[dict] = []
    file_ops: list[dict] = []
    total = 0
    for line in text.splitlines():
        m = _LINE.match(line) or _RESUMED.match(line)
        if not m:
            continue
        total += 1
        name, args, errno = m["name"], m["args"], m["errno"]
        counts[name] += 1
        rec = {"pid": int(m["pid"]), "name": name, "args": args[:300], "ret": m["ret"]}
        if errno:
            rec["errno"] = errno
            errors[errno] += 1
            failed.append(rec)
        elif len(succeeded) < max_events:
            succeeded.append(rec)
        op = _FILE_OPS.get(name)
        if op:
            paths = _QUOTED.findall(args)
            if not paths:
                continue
            path = paths[0]
            if op == "open":
                if "O_CREAT" in args:
                    op = "create"
                elif "O_WRONLY" in args or "O_RDWR" in args:
                    op = "write"
                else:
                    op = "read"
            if not errno and (op == "stat" or path.startswith(_NOISE_PREFIXES)):
                continue
            entry = {"op": op, "path": path}
            if op in ("rename", "link") and len(paths) > 1:
                entry["dest"] = paths[1]
            if errno:
                entry["errno"] = errno
            file_ops.append(entry)
    budget = max(0, max_events - len(failed[:max_events]))
    return {
        "syscalls": failed[:max_events] + succeeded[:budget],
        "file_ops": file_ops[: max_events * 2],
        "counts": dict(counts),
        "errors": dict(errors),
        "total": total,
    }


class Sandbox(Protocol):
    workdir: str

    def start(self) -> None: ...
    def exec(self, command: str, user: str = "agent", timeout: float | None = None,
             trace: bool | None = None) -> ExecResult: ...
    def stop(self) -> None: ...
    def __enter__(self) -> "Sandbox": ...
    def __exit__(self, *exc) -> None: ...


SandboxFactory = Callable[[], Sandbox]


class _Base:
    def __init__(self, config: SandboxConfig, trace: bool = True):
        self.config = config
        self.trace_enabled = trace
        self._n = 0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def _finish(self, command, user, proc_rc, out, err, started, timed_out, trace_bytes):
        res = ExecResult(
            command=command, exit_code=proc_rc, stdout=out, stderr=err,
            duration=time.time() - started, timed_out=timed_out, user=user, raw_trace=trace_bytes,
        )
        if trace_bytes:
            parsed = parse_strace(trace_bytes.decode("utf-8", "replace"), self.config.max_syscall_events)
            res.syscalls, res.file_ops = parsed["syscalls"], parsed["file_ops"]
            res.syscall_counts, res.error_counts = parsed["counts"], parsed["errors"]
            res.syscall_total = parsed["total"]
        return res

    def _strace_argv(self, trace_file: str) -> list[str]:
        return ["strace", "-f", "-qq", "-s", "256", "-o", trace_file, "-e", f"trace={self.config.trace}", "--"]


class DockerSandbox(_Base):
    """A container per episode. The agent runs as the unprivileged `agent` user;
    environment setup runs as root. No network, capped memory and pids."""

    workdir = "/workspace"
    agent_user = "agent"
    _TRACE_DIR = "/var/selfforge-trace"

    def __init__(self, config: SandboxConfig, trace: bool = True):
        super().__init__(config, trace)
        self.container: str | None = None

    def start(self) -> None:
        argv = [
            "docker", "run", "-d", "--rm", "--init",
            "--network", self.config.network,
            "--memory", self.config.memory,
            "--pids-limit", str(self.config.pids_limit),
            "--security-opt", "no-new-privileges",
            "-w", self.workdir, self.config.image, "sleep", "infinity",
        ]
        proc = subprocess.run(argv, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"docker run failed: {proc.stderr.strip()}")
        self.container = proc.stdout.strip()
        self._docker_exec(
            "root", f"mkdir -p {self._TRACE_DIR} && chmod 1777 {self._TRACE_DIR} && "
            f"chown agent:agent {self.workdir}", 30,
        )

    def _docker_exec(self, user: str, command: str, timeout: float, prefix: list[str] | None = None):
        argv = ["docker", "exec", "-u", user, "-e", f"SF_AGENT_USER={self.agent_user}",
                "-w", self.workdir, self.container]
        argv += ["timeout", "-s", "KILL", str(int(timeout) + 1)]
        argv += (prefix or []) + ["sh", "-c", command]
        try:
            proc = subprocess.run(argv, capture_output=True, timeout=timeout + 15)
        except subprocess.TimeoutExpired as exc:
            return 137, (exc.stdout or b""), (exc.stderr or b""), True
        return proc.returncode, proc.stdout, proc.stderr, proc.returncode == 137

    def exec(self, command, user="agent", timeout=None, trace=None) -> ExecResult:
        if self.container is None:
            raise RuntimeError("sandbox not started")
        timeout = timeout or self.config.command_timeout
        trace = self.trace_enabled if trace is None else trace
        self._n += 1
        trace_file = f"{self._TRACE_DIR}/{self._n}.trace"
        started = time.time()
        rc, out, err, timed_out = self._docker_exec(
            user, command, timeout, self._strace_argv(trace_file) if trace else None
        )
        trace_bytes = b""
        if trace:
            got = subprocess.run(
                ["docker", "exec", "-u", "root", self.container, "sh", "-c",
                 f"cat {trace_file} 2>/dev/null; rm -f {trace_file}"],
                capture_output=True,
            )
            trace_bytes = got.stdout
        return self._finish(command, user, rc, out.decode("utf-8", "replace"),
                            err.decode("utf-8", "replace"), started, timed_out, trace_bytes)

    def stop(self) -> None:
        if self.container:
            subprocess.run(["docker", "rm", "-f", self.container], capture_output=True)
            self.container = None


class LocalSandbox(_Base):
    """Host-process sandbox for development and tests: NOT a security boundary.

    Commands run in a throwaway directory. When the host process is root,
    "agent" commands are run as `nobody` so permission faults behave as they
    do in the container.
    """

    def __init__(self, config: SandboxConfig | None = None, trace: bool = True):
        super().__init__(config or SandboxConfig(backend="local"), trace)
        self.workdir = ""
        self._trace_dir = ""
        self._has_strace = shutil.which("strace") is not None
        self._agent_uid: int | None = None
        self.agent_user = ""

    def start(self) -> None:
        root = tempfile.mkdtemp(prefix="selfforge-")
        os.chmod(root, 0o755)
        self._root = root
        self.workdir = os.path.join(root, "workspace")
        self._trace_dir = os.path.join(root, "trace")
        os.mkdir(self.workdir)
        os.mkdir(self._trace_dir)
        os.chmod(self._trace_dir, 0o1777)
        if os.geteuid() == 0:
            try:
                import pwd

                nobody = pwd.getpwnam("nobody")
                self._agent_uid, self._agent_gid = nobody.pw_uid, nobody.pw_gid
                os.chown(self.workdir, self._agent_uid, self._agent_gid)
                self.agent_user = "nobody"
            except KeyError:
                self._agent_uid = None

    def exec(self, command, user="agent", timeout=None, trace=None) -> ExecResult:
        if not self.workdir:
            raise RuntimeError("sandbox not started")
        timeout = timeout or self.config.command_timeout
        trace = (self.trace_enabled if trace is None else trace) and self._has_strace
        self._n += 1
        trace_file = os.path.join(self._trace_dir, f"{self._n}.trace")
        argv = (self._strace_argv(trace_file) if trace else []) + ["sh", "-c", command]
        kwargs: dict = {}
        if user == "agent" and self._agent_uid is not None:
            kwargs = {"user": self._agent_uid, "group": self._agent_gid, "extra_groups": []}
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.workdir, "LANG": "C.UTF-8",
               "SF_AGENT_USER": self.agent_user}
        started = time.time()
        proc = subprocess.Popen(
            argv, cwd=self.workdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, start_new_session=True, **kwargs,
        )
        timed_out = False
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, err = proc.communicate()
        trace_bytes = b""
        if trace and os.path.exists(trace_file):
            trace_bytes = Path(trace_file).read_bytes()
            os.unlink(trace_file)
        rc = 137 if timed_out else proc.returncode
        return self._finish(command, user, rc, out.decode("utf-8", "replace"),
                            err.decode("utf-8", "replace"), started, timed_out, trace_bytes)

    def stop(self) -> None:
        if self.workdir:
            shutil.rmtree(self._root, ignore_errors=True)
            self.workdir = ""


def make_sandbox_factory(config: SandboxConfig, trace: bool = True) -> SandboxFactory:
    if config.backend == "docker":
        return lambda: DockerSandbox(config, trace=trace)
    if config.backend == "local":
        return lambda: LocalSandbox(config, trace=trace)
    raise ValueError(f"unknown sandbox backend: {config.backend!r}")


def save_raw_trace(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as fh:
        fh.write(data)


def sh_quote(value: str) -> str:
    return shlex.quote(value)
