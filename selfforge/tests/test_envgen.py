import pytest

from selfforge.config import EnvGenConfig
from selfforge.envgen import FAULTS, EnvironmentGenerator, RLEnvironment, validate_env
from selfforge.telemetry import Goal


@pytest.mark.parametrize("category", sorted(FAULTS))
@pytest.mark.parametrize("tier", [1, 2, 3, 4])
def test_every_tier_reproduces_the_failure_and_is_solvable(category, tier, factory):
    spec = EnvironmentGenerator().build({"id": "c1", "category": category}, tier, 0, None)
    assert spec.solution, "templated environments carry a reference solution"
    assert validate_env(spec, factory) == (True, "ok")


def test_isolated_tier_fails_with_the_cluster_error(factory):
    spec = EnvironmentGenerator().build({"id": "c1", "category": "missing_permissions"}, 1, 0, None)
    command = spec.prompt.split("`")[1]
    with RLEnvironment(spec, factory) as env:
        env.reset()
        step = env.step(command)
        assert "Permission denied" in step.observation and not step.solved
        for fix in spec.solution:
            step = env.step(fix)
        assert step.solved and step.done and step.reward > 0.9


def test_difficulty_scales_with_tier():
    gen = EnvironmentGenerator()
    cluster = {"id": "c1", "category": "api_syntax_change"}
    t1, t2, t3, t4 = (gen.build(cluster, t, 0, None) for t in (1, 2, 3, 4))
    assert "fails with" in t1.prompt and "fails with" not in t2.prompt  # tier 2 hides the error
    assert len(t2.setup) > len(t1.setup)  # distractors
    assert "workflow" in t3.prompt and "prepare.sh" in t3.prompt and "finalize.sh" in t3.prompt
    assert len(t4.solution) > len(t3.solution)  # more faults chained
    assert t1.max_steps < t2.max_steps < t3.max_steps < t4.max_steps


def test_system_wide_tier_embeds_the_original_task(factory):
    goal = Goal("Publish the nightly bundle.", checks=["test -f bundle.done"], setup=["touch source.txt"])
    exemplar = {"id": "ep1", "goal": goal.to_dict(), "analysis": {"path": "nightly/report.csv"}}
    spec = EnvironmentGenerator().build({"id": "c1", "category": "file_not_found"}, 4, 0, exemplar)
    assert spec.prompt.startswith("Publish the nightly bundle.")
    assert "test -f bundle.done" in spec.checks and "touch source.txt" in spec.setup
    assert "report.csv" in spec.prompt  # parameterised from the real trace
    assert validate_env(spec, factory)[0]


def test_generation_is_deterministic_and_varied():
    gen = EnvironmentGenerator(EnvGenConfig(variants_per_tier=3))
    cluster = {"id": "c1", "category": "missing_command"}
    a, b = gen.generate(cluster, []), gen.generate(cluster, [])
    assert [s.to_dict() for s in a] == [s.to_dict() for s in b]
    assert len(a) == 12 and len({s.prompt for s in a}) == 12


def test_uncategorised_cluster_replays_the_original_task():
    goal = Goal("Do the odd thing.", checks=["test -f done"])
    exemplars = [{"id": "ep1", "goal": goal.to_dict(), "analysis": {}},
                 {"id": "ep2", "goal": Goal("no checks").to_dict(), "analysis": {}}]
    specs = EnvironmentGenerator().generate({"id": "c9", "category": "unknown"}, exemplars)
    assert [s.source_episode for s in specs] == ["ep1"]
    assert specs[0].checks == ["test -f done"] and specs[0].cluster_id == "c9"
