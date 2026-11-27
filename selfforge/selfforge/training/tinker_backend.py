"""Tinker-served inference: the policy and the model backend for hot-swapping."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..policy import Action, build_messages, parse_action
from ..weights import MANIFEST, verify_dir


def manifest_metadata(version: dict | None) -> dict:
    if not version or not version.get("artifact_path"):
        return {}
    path = Path(version["artifact_path"]) / MANIFEST
    return json.loads(path.read_text()).get("metadata", {}) if path.is_file() else {}


class TinkerPolicy:
    def __init__(self, sampler, tokenizer, max_tokens: int = 256, temperature: float = 0.0):
        self.sampler = sampler
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.temperature = temperature

    def act(self, prompt: str, history: list[tuple[str, str]]) -> Action:
        from tinker import types

        encoded = self.tokenizer.apply_chat_template(
            build_messages(prompt, history), add_generation_prompt=True, tokenize=True
        )
        prompt_tokens = list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)
        params = types.SamplingParams(
            max_tokens=self.max_tokens, temperature=self.temperature,
            stop=[self.tokenizer.eos_token] if self.tokenizer.eos_token else None,
        )
        response = self.sampler.sample(
            prompt=types.ModelInput.from_ints(prompt_tokens), num_samples=1, sampling_params=params
        ).result()
        seq = response.sequences[0]
        text = self.tokenizer.decode(seq.tokens, skip_special_tokens=True)
        visible = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        return Action(parse_action(visible), text=text, meta={
            "prompt_tokens": prompt_tokens, "tokens": list(seq.tokens),
            "logprobs": list(seq.logprobs or []),
        })


class TinkerBackend:
    """Loads a model version as a Tinker sampling client. The downloaded adapter
    files are re-verified against their pinned digests on every load."""

    def __init__(self, base_model: str, max_tokens: int = 256):
        import tinker

        self.service = tinker.ServiceClient()
        self.base_model = base_model
        self.max_tokens = max_tokens

    def load(self, version: dict | None) -> TinkerPolicy:
        if version is None:
            sampler = self.service.create_sampling_client(base_model=self.base_model).result()
        else:
            manifest = verify_dir(Path(version["artifact_path"]))
            sampler = self.service.create_sampling_client(
                model_path=manifest["metadata"]["tinker_sampler_path"]
            ).result()
        return TinkerPolicy(sampler, sampler.get_tokenizer(), self.max_tokens)


class LocalBackend:
    """Loads the offline reference policy from a verified artifact directory."""

    def load(self, version: dict | None):
        from ..policy import LocalPolicy

        if version is None:
            return LocalPolicy()
        directory = Path(version["artifact_path"])
        verify_dir(directory)
        return LocalPolicy.load(directory / "weights.json")
