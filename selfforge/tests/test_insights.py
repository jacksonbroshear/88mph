import pytest
from conftest import failed_episode

from selfforge.config import InsightsConfig
from selfforge.insights import FailureDigest, HeuristicReasoner, InsightsEngine

CASES = [
    ("cat: /srv/data/report.csv: Permission denied", "missing_permissions"),
    ("sort: cannot read: input/orders.txt: No such file or directory", "file_not_found"),
    ("packer: unrecognized option '--out'\nTry 'packer --help'", "api_syntax_change"),
    ("sh: 1: kubectl: not found", "missing_command"),
    ("ModuleNotFoundError: No module named 'yaml'", "missing_dependency"),
    ("curl: (7) Failed to connect: Connection refused", "network"),
    ("something inexplicable happened", "unknown"),
]


@pytest.mark.parametrize("stderr,category", CASES)
def test_heuristic_categories(stderr, category):
    digest = FailureDigest("ep", {}, failing_commands=[
        {"command": "x", "exit_code": 1, "stderr": stderr, "stdout": ""}])
    assert HeuristicReasoner().analyze(digest).category == category


def test_path_is_extracted_for_env_parameterisation():
    digest = FailureDigest("ep", {}, failing_commands=[
        {"command": "cat a/b.csv", "exit_code": 1, "stderr": "cat: a/b.csv: Permission denied", "stdout": ""}])
    assert HeuristicReasoner().analyze(digest).path == "a/b.csv"


def test_failures_cluster_by_meaning_not_by_instance(store, telemetry):
    perm = [failed_episode(telemetry, f"cat: /data/{n}: Permission denied") for n in ("a.txt", "b/c.csv", "z")]
    perm.append(failed_episode(telemetry, "cp: cannot create regular file 'out/x': Permission denied"))
    nofile = [failed_episode(telemetry, f"sort: cannot read: {n}: No such file or directory")
              for n in ("in.txt", "q/r.dat")]
    syntax = [failed_episode(telemetry, "tool: unrecognized option '--out'")]
    report = InsightsEngine(store, InsightsConfig()).run()
    assert report.analyzed == 7
    by_category = {c["category"]: c for c in store.list_clusters()}
    assert set(by_category) == {"missing_permissions", "file_not_found", "api_syntax_change"}
    assert by_category["missing_permissions"]["size"] == 4
    assert {store.get_episode(e)["cluster_id"] for e in perm} == {by_category["missing_permissions"]["id"]}
    assert {store.get_episode(e)["cluster_id"] for e in nofile} == {by_category["file_not_found"]["id"]}
    assert store.get_episode(syntax[0])["cluster_id"] == by_category["api_syntax_change"]["id"]
    assert by_category["missing_permissions"]["label"] == "missing permissions"


def test_clusters_are_stable_across_runs(store, telemetry):
    engine = InsightsEngine(store, InsightsConfig())
    failed_episode(telemetry, "cat: one.txt: Permission denied")
    engine.run()
    [cluster] = store.list_clusters()
    failed_episode(telemetry, "cat: two.txt: Permission denied")
    report = InsightsEngine(store, InsightsConfig()).run()  # a fresh engine, as in a later cycle
    assert report.analyzed == 1 and report.new_clusters == []
    [again] = store.list_clusters()
    assert again["id"] == cluster["id"] and again["size"] == 2
    assert engine.run().analyzed == 0  # nothing is analysed twice
