"""The cycle's decisions: verification gate, attempt tracking, bounded retries."""

import pytest
from conftest import StaticBridge, base_weights, broken_weights, skilled_weights

from selfforge.demo import demo_goals
from selfforge.loop import CycleBusy
from selfforge.system import build_system
from selfforge.telemetry import Goal


def system_with(config, weights_fn, tmp_path, **kw):
    bridge = StaticBridge(tmp_path / "published", weights_fn, **kw)
    return build_system(config, bridge=bridge), bridge


def seed(system, n_fail=2):
    """Two tasks the base policy completes, and `n_fail` it fails on permissions."""
    goals = demo_goals(("missing_permissions",), per_category=n_fail)
    for goal in goals:
        system.agent.run_task(goal)
    assert system.store.count_episodes("failure") == n_fail
    assert system.store.count_episodes("success") == 4
    return goals


def only_cluster(system):
    [cluster] = system.store.list_clusters()
    return cluster


def test_improving_candidate_is_swapped_and_cluster_marked_solved(config, tmp_path):
    system, _ = system_with(config, skilled_weights, tmp_path)
    goals = seed(system)
    result = system.orchestrator.run_cycle()
    cluster = only_cluster(system)
    assert result.swapped_to and system.engine.version_id == result.swapped_to
    assert system.store.active_model_version()["id"] == result.swapped_to
    assert cluster["status"] == "solved" and result.clusters[cluster["id"]] == "solved"
    assert result.verification["regression_tasks"] == 4 and result.verification["passed"]
    [attempt] = system.store.list_attempts(cluster["id"])
    assert attempt["outcome"] == "solved" and attempt["details"]["candidate"] == 1.0
    # the live agent now completes the tasks it failed before
    assert all(system.agent.run_task(g)[1] == "success" for g in goals)
    # and a second cycle has nothing left to do
    assert system.orchestrator.run_cycle().note == "no eligible failure clusters"


def test_regressing_candidate_is_rejected_and_never_goes_live(config, tmp_path):
    system, _ = system_with(config, broken_weights, tmp_path)
    seed(system)
    result = system.orchestrator.run_cycle()
    cluster = only_cluster(system)
    assert result.swapped_to is None and result.rejected
    assert system.engine.version_id is None and system.store.active_model_version() is None
    assert system.store.get_model_version(result.rejected)["status"] == "rejected"
    assert result.verification["passed"] is False and len(result.verification["regressions"]) == 4
    assert result.verification["target"] == {}  # targets are not evaluated for a rejected model
    assert cluster["status"] == "open" and result.clusters[cluster["id"]] == "regressed"


def test_tampered_weights_are_rejected_before_verification(config, tmp_path):
    system, _ = system_with(config, skilled_weights, tmp_path, tamper=True)
    seed(system)
    result = system.orchestrator.run_cycle()
    assert result.swapped_to is None and "weights rejected" in result.note
    assert system.store.list_model_versions() == [] and system.engine.version_id is None
    assert system.store.list_attempts()[0]["outcome"] == "error"


def test_unsolvable_cluster_is_abandoned_not_retried_forever(config, tmp_path):
    config.loop.max_attempts_per_cluster = 3
    system, bridge = system_with(config, base_weights, tmp_path)  # training never helps
    seed(system)
    outcomes = []
    for _ in range(6):
        result = system.orchestrator.run_cycle()
        outcomes.append((result.note, dict(result.clusters)))
    cluster = only_cluster(system)
    assert len(bridge.submitted) == 3  # exactly max_attempts training jobs, then it stops
    assert cluster["status"] == "abandoned" and cluster["attempts"] == 3
    assert [a["outcome"] for a in system.store.list_attempts(cluster["id"])] == ["not_solved"] * 3
    assert "abandoned" in outcomes[2][1][cluster["id"]]
    assert all(note == "no eligible failure clusters" for note, _ in outcomes[3:])
    assert system.engine.version_id is None  # a model that does not help is never swapped in
    # new failures of the same kind join the abandoned cluster and do not restart the loop
    system.agent.run_task(demo_goals(("missing_permissions",), per_category=1, seed=99)[0])
    assert system.orchestrator.run_cycle().note == "no eligible failure clusters"
    assert len(bridge.submitted) == 3 and only_cluster(system)["size"] == 3


def test_cooldown_backs_off_between_attempts(config, tmp_path):
    config.loop.cooldown_hours = 1.0
    system, bridge = system_with(config, base_weights, tmp_path)
    seed(system)
    system.orchestrator.run_cycle()
    assert system.orchestrator.run_cycle().note == "no eligible failure clusters"  # cooling down
    assert len(bridge.submitted) == 1
    last = only_cluster(system)["last_attempt_at"]
    assert system.orchestrator.eligible_clusters(now=last + 3599) == []
    assert len(system.orchestrator.eligible_clusters(now=last + 3601)) == 1


def test_solved_cluster_reopens_a_bounded_number_of_times(config, tmp_path):
    config.loop.max_reopens = 1
    system, _ = system_with(config, skilled_weights, tmp_path)
    seed(system)
    system.orchestrator.run_cycle()
    cid = only_cluster(system)["id"]
    assert only_cluster(system)["status"] == "solved"
    # A failure logged by the *old* model does not reopen the cluster...
    system.telemetry.ingest([{"goal": {"description": "x"}, "model_version": None,
                              "steps": [{"command": "cat f", "exit_code": 1,
                                         "stderr": "cat: f: Permission denied"}]}])
    system.orchestrator.run_cycle()
    assert system.store.get_cluster(cid)["status"] == "solved"
    # ...but failures by the current model do, once.
    current = system.engine.version_id

    def fail_again():
        system.telemetry.ingest([{"goal": {"description": "x"}, "model_version": current,
                                  "steps": [{"command": "cat f", "exit_code": 1,
                                             "stderr": "cat: f: Permission denied"}]}])
        system.insights.run()
        report_assignments = {cid: [system.store.list_episodes(status="failure", limit=1)[0]["id"]]}
        system.orchestrator._reopen_solved(report_assignments)

    fail_again()
    reopened = system.store.get_cluster(cid)
    assert reopened["status"] == "open" and reopened["reopens"] == 1 and reopened["attempts"] == 0
    system.store.set_cluster_status(cid, "solved")
    fail_again()
    assert system.store.get_cluster(cid)["status"] == "abandoned"


def test_failure_already_handled_by_live_model_needs_no_training(config, tmp_path):
    system, bridge = system_with(config, skilled_weights, tmp_path)
    seed(system)
    system.orchestrator.run_cycle()
    # A different failure cluster's log arrives, but the live model already copes with it.
    system.telemetry.ingest([{"goal": {"description": "x"}, "model_version": "older",
                              "steps": [{"command": "./run.sh", "exit_code": 126,
                                         "stderr": "operation not permitted while frobnicating widget"}]}])
    system.insights.config.similarity_threshold = 0.99  # force a separate cluster
    system.insights.run()
    assert len(system.store.list_clusters()) == 2
    result = system.orchestrator.run_cycle()
    assert "already_solved" in result.clusters.values()
    assert len(bridge.submitted) == 1  # no second training job


def test_state_survives_restart(config, tmp_path):
    system, _ = system_with(config, skilled_weights, tmp_path)
    goals = seed(system)
    version = system.orchestrator.run_cycle().swapped_to
    system.store.close()
    restarted, bridge = system_with(config, skilled_weights, tmp_path / "second")
    assert restarted.engine.version_id == version  # active weights are reloaded and re-verified
    assert only_cluster(restarted)["status"] == "solved"
    assert restarted.orchestrator.run_cycle().note == "no eligible failure clusters"
    assert bridge.submitted == []
    assert restarted.agent.run_task(goals[0])[1] == "success"


def test_training_failure_is_recorded(config, tmp_path):
    from selfforge.training.bridge import JobStatus

    class FailingBridge:
        def submit(self, job):
            return job.id

        def poll(self, job_id):
            return JobStatus("failed", error="cluster unavailable")

        def cancel(self, job_id):
            pass

    system = build_system(config, bridge=FailingBridge())
    seed(system)
    result = system.orchestrator.run_cycle()
    assert "cluster unavailable" in result.note and result.swapped_to is None
    [attempt] = system.store.list_attempts()
    assert attempt["outcome"] == "error" and only_cluster(system)["attempts"] == 1


def test_only_one_cycle_runs_at_a_time(config, tmp_path):
    import fcntl

    system, _ = system_with(config, base_weights, tmp_path)
    config.data_path.mkdir(parents=True, exist_ok=True)
    with open(config.data_path / "cycle.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(CycleBusy):
            system.orchestrator.run_cycle()
    system.orchestrator.run_cycle()


def test_agent_logs_traces_for_real_failures(config, tmp_path):
    system, _ = system_with(config, base_weights, tmp_path)
    goal = Goal("Run `cat secret.txt > out.txt` so that `out.txt` holds the secret.",
                checks=["grep -qx s3 out.txt"],
                setup=["echo s3 > secret.txt", '[ -z "$SF_AGENT_USER" ] || chown "$SF_AGENT_USER" secret.txt',
                       "chmod 000 secret.txt"], max_steps=4)
    episode, status = system.agent.run_task(goal)
    assert status == "failure"
    system.insights.run()
    analysis = system.store.get_episode(episode)["analysis"]
    assert analysis["category"] == "missing_permissions" and analysis["path"] == "secret.txt"
