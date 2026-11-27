"""Tinker and Claude integrations, exercised against the real SDK types with the
network layer replaced. Skipped when the optional SDKs are not installed."""

import time
from types import SimpleNamespace

import pytest

from selfforge.config import TrainingConfig
from selfforge.envgen import EnvironmentGenerator
from selfforge.insights import ClaudeReasoner, FailureDigest
from selfforge.training.bridge import TinkerBridge, TrainingJob, wait_for
from selfforge.weights import download_artifact


class Done:
    def __init__(self, value=None):
        self.value = value

    def result(self):
        return self.value


class FakeTokenizer:
    eos_token = "<eos>"

    def __init__(self):
        self.replies = {}

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        assert add_generation_prompt and tokenize and messages[0]["role"] == "system"
        self.last_messages = messages
        return list(range(10, 10 + 2 * len(messages)))

    def decode(self, tokens, skip_special_tokens=True):
        return self.replies[tuple(tokens)]


class FakeSampler:
    """Solves every other episode; in the rest it runs a no-op and gives up."""

    def __init__(self, tokenizer, solutions):
        self.tokenizer, self.solutions, self.calls, self.episodes = tokenizer, solutions, 0, 0

    def get_tokenizer(self):
        return self.tokenizer

    def sample(self, prompt, num_samples, sampling_params):
        assert num_samples == 1 and sampling_params.stop == ["<eos>"]
        self.calls += 1
        task = self.tokenizer.last_messages[1]["content"]
        turns = (len(self.tokenizer.last_messages) - 2) // 2
        fixes = next(sol for marker, sol in self.solutions.items() if marker in task)
        if turns == 0:
            self.episodes += 1
        good = self.episodes % 2 == 0
        if good and turns < len(fixes):
            text = f"<think>fix it</think>Trying the fix.\n```bash\n{fixes[turns]}\n```"
        elif good:
            text = "DONE"
        else:
            text = "```bash\ntrue\n```" if turns < 1 else "DONE"
        tokens = (900 + self.calls, 901, 902)
        self.tokenizer.replies[tokens] = text
        seq = SimpleNamespace(tokens=list(tokens), logprobs=[-0.1, -0.2, -0.3])
        return Done(SimpleNamespace(sequences=[seq]))


class FakeTrainer:
    def __init__(self, tokenizer, solutions, external_dir):
        self.tokenizer, self.solutions, self.external_dir = tokenizer, solutions, external_dir
        self.batches, self.steps = [], []

    def get_tokenizer(self):
        return self.tokenizer

    def save_weights_and_get_sampling_client(self, name):
        return Done(FakeSampler(self.tokenizer, self.solutions))

    def forward_backward(self, data, loss_fn):
        self.batches.append((data, loss_fn))
        return Done()

    def optim_step(self, params):
        self.steps.append(params)
        return Done()

    def save_state(self, name):
        return Done(SimpleNamespace(path=f"tinker://run/weights/{name}"))

    def save_weights_for_sampler(self, name):
        return Done(SimpleNamespace(path=f"tinker://run/sampler_weights/{name}"))

    def save_weights_external(self, name):
        return Done(SimpleNamespace(path=f"tinker://run/external_weights/{name}"))


def test_tinker_bridge_trains_and_publishes(tmp_path, factory, monkeypatch):
    tinker = pytest.importorskip("tinker")
    specs = [EnvironmentGenerator().build({"id": "c1", "category": "missing_permissions"}, 1, v, None)
             for v in range(2)]
    solutions = {spec.prompt.split("`")[1]: spec.solution for spec in specs}
    (tmp_path / "adapter_model.safetensors").write_bytes(b"\x00" * 64)
    (tmp_path / "adapter_config.json").write_text("{}")
    trainer = FakeTrainer(FakeTokenizer(), solutions, tmp_path)
    created = {}

    class FakeService:
        def create_lora_training_client(self, base_model, rank):
            created.update(base_model=base_model, rank=rank)
            return Done(trainer)

        def create_rest_client(self):
            return SimpleNamespace(get_external_weights_urls=lambda path: Done(SimpleNamespace(urls={
                "adapter_model.safetensors": (tmp_path / "adapter_model.safetensors").as_uri(),
                "adapter_config.json": (tmp_path / "adapter_config.json").as_uri(),
            })))

    monkeypatch.setattr(tinker, "ServiceClient", FakeService)
    cfg = TrainingConfig(bridge="tinker", iterations=2, group_size=4, learning_rate=2e-5)
    bridge = TinkerBridge(factory, rollout_workers=1)
    job = TrainingJob("job1", "v_tinker", None, specs, cfg)
    bridge.submit(job)
    status = wait_for(bridge, "job1", 0.05, 60)
    assert status.state == "succeeded", status.error
    assert created == {"base_model": cfg.base_model, "rank": cfg.lora_rank}
    assert status.metrics["iteration"] == 2 and status.metrics["solve_rate"] == 0.5

    assert len(trainer.batches) == 2 and len(trainer.steps) == 2
    assert trainer.steps[0].learning_rate == 2e-5
    data, loss_fn = trainer.batches[0]
    assert loss_fn == "importance_sampling" and data
    for datum in data:  # real tinker.Datum objects: shapes must line up token for token
        n = datum.model_input.length
        inputs = datum.loss_fn_inputs
        assert len(inputs["target_tokens"].data) == len(inputs["logprobs"].data) == n
        advantages = list(inputs["advantages"].data)
        assert len(advantages) == n and advantages[-1] != 0 and advantages[0] == 0
    signs = {a > 0 for d in data for a in [list(d.loss_fn_inputs["advantages"].data)[-1]]}
    assert signs == {True, False}  # solved rollouts are reinforced, failed ones discouraged

    directory, manifest = download_artifact(status.artifact, tmp_path / "versions")
    assert sorted(manifest["files"]) == ["adapter_config.json", "adapter_model.safetensors"]
    assert manifest["metadata"]["tinker_sampler_path"] == "tinker://run/sampler_weights/v_tinker"
    assert manifest["metadata"]["tinker_state_path"] == "tinker://run/weights/v_tinker"
    assert manifest["backend"] == "tinker" and (directory / "adapter_model.safetensors").is_file()


def test_tinker_job_failure_is_reported(factory, monkeypatch):
    tinker = pytest.importorskip("tinker")

    class Down:
        def __init__(self):
            raise ConnectionError("no route to tinker")

    monkeypatch.setattr(tinker, "ServiceClient", Down)
    bridge = TinkerBridge(factory)
    bridge.submit(TrainingJob("j", "v", None, [], TrainingConfig()))
    deadline = time.time() + 10
    while bridge.poll("j").state == "running" and time.time() < deadline:
        time.sleep(0.01)
    status = bridge.poll("j")
    assert status.state == "failed" and "no route to tinker" in status.error


DIGEST = FailureDigest("ep1", {"description": "export the report"}, failing_commands=[
    {"command": "exporter --out r.csv", "exit_code": 2, "stdout": "",
     "stderr": "exporter: unrecognized option '--out'"}])


class FakeMessages:
    def __init__(self, respond):
        self.respond, self.calls = respond, []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return self.respond(kwargs)


def fake_client(respond):
    messages = FakeMessages(respond)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def test_claude_reasoner_requests_structured_analysis():
    pytest.importorskip("anthropic")

    def respond(kwargs):
        parsed = kwargs["output_format"](
            category="api_syntax_change", root_cause="The exporter CLI renamed its output flag.",
            signature="cli output flag renamed", failing_command="exporter --out r.csv", path="")
        return SimpleNamespace(stop_reason="end_turn", parsed_output=parsed)

    client, messages = fake_client(respond)
    analysis = ClaudeReasoner(client=client).analyze(DIGEST)
    assert analysis.category == "api_syntax_change"
    assert analysis.signature == "api_syntax_change cli output flag renamed"
    [call] = messages.calls
    assert call["model"] == "claude-opus-5-5" and call["thinking"] == {"type": "adaptive"}
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert "unrecognized option" in call["messages"][0]["content"]
    assert "temperature" not in call and "budget_tokens" not in str(call["thinking"])


def test_claude_reasoner_falls_back_to_heuristics():
    anthropic = pytest.importorskip("anthropic")
    import httpx

    client, _ = fake_client(lambda kw: SimpleNamespace(stop_reason="refusal", parsed_output=None))
    assert ClaudeReasoner(client=client).analyze(DIGEST).category == "api_syntax_change"

    def unreachable(kwargs):
        raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))

    client, _ = fake_client(unreachable)
    reasoner = ClaudeReasoner(client=client)
    assert reasoner.analyze(DIGEST).category == "api_syntax_change"
    assert reasoner.label_cluster("api_syntax_change", [reasoner.analyze(DIGEST)])[0] == "api syntax change"
