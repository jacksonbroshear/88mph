"""The whole loop, offline: failures -> clusters -> environments -> training ->
verified hot-swap -> the agent succeeds where it failed."""

from selfforge.demo import run_demo


def test_one_cycle_teaches_the_agent_to_recover(tmp_path):
    lines = []
    system, summary = run_demo(str(tmp_path / "data"), categories=("missing_permissions",),
                               iterations=12, out=lines.append)
    result = summary["result"]
    assert summary["before"] == 4 and summary["total"] == 7
    assert result.training["state"] == "succeeded"
    assert result.verification["passed"] and result.verification["regression_tasks"] == 4
    assert result.swapped_to == system.engine.version_id
    assert summary["after"] == 7, "\n".join(lines)
    [cluster] = system.store.list_clusters()
    assert cluster["status"] == "solved" and cluster["category"] == "missing_permissions"
    # the model that wrote each episode is recorded
    versions = {e["model_version"] for e in system.store.list_episodes(status="success")}
    assert versions == {None, result.swapped_to}
