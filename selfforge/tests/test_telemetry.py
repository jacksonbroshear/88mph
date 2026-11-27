from conftest import needs_strace

from selfforge.sandbox import LocalSandbox, parse_strace
from selfforge.telemetry import Goal

TRACE = """\
101 execve("/bin/cat", ["cat", "data.txt"], 0x7ffd /* 5 vars */) = 0
101 openat(AT_FDCWD, "/etc/ld.so.cache", O_RDONLY|O_CLOEXEC) = 3
101 openat(AT_FDCWD, "data.txt", O_RDONLY) = -1 EACCES (Permission denied)
101 openat(AT_FDCWD, "out.txt", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 4
101 read(3,  <unfinished ...>
102 <... read resumed>"x", 1) = 1
101 unlink("tmp.txt") = -1 ENOENT (No such file or directory)
101 +++ exited with 1 +++
"""


def test_parse_strace_extracts_syscalls_and_file_ops():
    parsed = parse_strace(TRACE)
    assert parsed["total"] == 6
    assert parsed["errors"] == {"EACCES": 1, "ENOENT": 1}
    assert parsed["counts"]["openat"] == 3
    ops = {(f["op"], f["path"], f.get("errno")) for f in parsed["file_ops"]}
    assert ("read", "data.txt", "EACCES") in ops
    assert ("create", "out.txt", None) in ops
    assert ("delete", "tmp.txt", "ENOENT") in ops
    assert ("exec", "/bin/cat", None) in ops
    assert not any(p == "/etc/ld.so.cache" for _, p, _ in ops)  # library noise is dropped


def test_parse_strace_keeps_failures_when_capped():
    parsed = parse_strace(TRACE, max_events=1)
    assert [s.get("errno") for s in parsed["syscalls"]] == ["EACCES"]
    assert parsed["total"] == 6


@needs_strace
def test_sandbox_logs_syscalls_files_and_terminal(store, telemetry):
    goal = Goal("write hello", checks=["grep -qx hello out.txt"])
    eid = telemetry.begin_episode(goal)
    with LocalSandbox(trace=True) as sb:
        ok = sb.exec("echo hello > out.txt; echo done")
        bad = sb.exec("cat missing.txt")
        telemetry.record_exec(eid, ok, 1)
        telemetry.record_exec(eid, bad, 2)
        assert telemetry.finish_episode(eid, goal, sb) == "success"
    assert ok.stdout.strip() == "done" and ok.syscall_total > 0
    assert bad.exit_code != 0 and "No such file" in bad.stderr
    commands = [e["payload"] for e in store.get_events(eid, ("command",))]
    assert commands[0]["stdout"].strip() == "done"
    assert commands[1]["error_counts"].get("ENOENT", 0) >= 1
    file_ops = [e["payload"] for e in store.get_events(eid, ("file_op",))]
    assert any(f["op"] == "create" and f["path"] == "out.txt" for f in file_ops)
    assert any(f["path"] == "missing.txt" and f.get("errno") == "ENOENT" for f in file_ops)
    assert store.get_events(eid, ("syscall",))
    # the complete raw trace is kept on disk
    import gzip

    raw = gzip.open(commands[0]["raw_trace"]).read().decode()
    assert "execve(" in raw and "out.txt" in raw
    assert [e["payload"]["exit_code"] for e in store.get_events(eid, ("goal_check",))] == [0]


def test_episode_tagged_failure_when_checks_fail(store, telemetry):
    goal = Goal("write hello", checks=["grep -qx hello out.txt"])
    eid = telemetry.begin_episode(goal)
    with LocalSandbox(trace=False) as sb:
        telemetry.record_exec(eid, sb.exec("echo nope > out.txt"), 1)
        assert telemetry.finish_episode(eid, goal, sb) == "failure"
    assert store.get_episode(eid)["status"] == "failure"


def test_ingest_tags_by_pattern_and_exit_code(telemetry):
    results = telemetry.ingest([
        {"goal": {"description": "a"}, "steps": [{"command": "true", "exit_code": 0}]},
        {"goal": {"description": "b"}, "steps": [{"command": "false", "exit_code": 1}]},
        {"goal": {"description": "c", "success_pattern": "^PASS$"},
         "steps": [{"command": "run", "exit_code": 0, "stdout": "FAIL\n"}]},
        {"goal": {"description": "d"}, "steps": []},
    ])
    assert [s for _, s in results] == ["success", "failure", "failure", "failure"]
