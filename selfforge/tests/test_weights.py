import json

import pytest
from conftest import base_weights

from selfforge.inference import InferenceEngine
from selfforge.policy import LocalPolicy
from selfforge.training.tinker_backend import LocalBackend
from selfforge.weights import WeightsError, build_manifest, download_artifact, sign, verify_dir


def publish(tmp_path, version="v1", name="src"):
    src = tmp_path / name
    src.mkdir()
    LocalPolicy(base_weights()).save(src / "weights.json")
    manifest = build_manifest(src, version, None, "local")
    return src, {"manifest": manifest, "signature": None,
                 "urls": {"weights.json": (src / "weights.json").as_uri()}}


def test_download_verifies_and_installs_atomically(tmp_path):
    _, artifact = publish(tmp_path)
    directory, manifest = download_artifact(artifact, tmp_path / "versions")
    assert directory.name == "v1" and verify_dir(directory) == manifest
    assert not list((tmp_path / "versions").glob(".staging-*"))


def test_tampered_download_is_rejected_and_leaves_nothing(tmp_path):
    src, artifact = publish(tmp_path)
    (src / "weights.json").write_text((src / "weights.json").read_text().replace("2.0", "9.0", 1))
    with pytest.raises(WeightsError, match="mismatch"):
        download_artifact(artifact, tmp_path / "versions")
    assert not (tmp_path / "versions" / "v1").exists()
    assert not list((tmp_path / "versions").glob(".staging-*"))


def test_corruption_at_rest_is_caught_on_load(tmp_path):
    _, artifact = publish(tmp_path)
    directory, _ = download_artifact(artifact, tmp_path / "versions")
    version = {"id": "v1", "artifact_path": str(directory)}
    LocalBackend().load(version)
    (directory / "weights.json").write_text((directory / "weights.json").read_text() + " ")
    with pytest.raises(WeightsError):
        LocalBackend().load(version)


def test_signature_is_enforced_when_a_key_is_configured(tmp_path, monkeypatch):
    _, artifact = publish(tmp_path)
    monkeypatch.setenv("SELFFORGE_SIGNING_KEY", "k1")
    with pytest.raises(WeightsError, match="signature"):
        download_artifact(artifact, tmp_path / "versions")
    artifact["signature"] = sign(artifact["manifest"], b"wrong")
    with pytest.raises(WeightsError, match="signature"):
        download_artifact(artifact, tmp_path / "versions")
    artifact["signature"] = sign(artifact["manifest"], b"k1")
    directory, _ = download_artifact(artifact, tmp_path / "versions")
    verify_dir(directory)
    (directory / "manifest.sig").write_text("0" * 64)
    with pytest.raises(WeightsError, match="signature"):
        verify_dir(directory)


@pytest.mark.parametrize("rel", ["../evil.json", "/etc/evil", "a/../../evil"])
def test_path_traversal_is_refused(tmp_path, rel):
    src, artifact = publish(tmp_path)
    artifact["manifest"]["files"] = {}
    artifact["urls"] = {rel: (src / "weights.json").as_uri()}
    with pytest.raises(WeightsError, match="unsafe path"):
        download_artifact(artifact, tmp_path / "versions")


def test_plain_http_is_refused(tmp_path):
    _, artifact = publish(tmp_path)
    artifact["urls"] = {"weights.json": "http://example.invalid/weights.json"}
    with pytest.raises(WeightsError, match="https"):
        download_artifact(artifact, tmp_path / "versions")


def test_digests_are_pinned_when_the_remote_publishes_none(tmp_path):
    src, artifact = publish(tmp_path)
    artifact["manifest"]["files"] = {}
    directory, manifest = download_artifact(artifact, tmp_path / "versions")
    assert manifest["files"]["weights.json"]["sha256"]
    assert manifest["metadata"]["digests_pinned_at_download"] is True
    (directory / "weights.json").write_text("{}")
    with pytest.raises(WeightsError):
        verify_dir(directory)


def test_malformed_weights_are_refused(tmp_path):
    bad = tmp_path / "weights.json"
    bad.write_text(json.dumps({"format": "selfforge-local-policy/1", "actions": ["x"], "weights": []}))
    with pytest.raises(ValueError):
        LocalPolicy.load(bad)


class Tagged:
    def __init__(self, tag):
        self.tag = tag

    def act(self, prompt, history):
        from selfforge.policy import Action

        return Action(self.tag)


class TagBackend:
    def load(self, version):
        return Tagged(version["id"] if version else "base")


def test_hot_swap_rollback_and_refresh(store):
    engine = InferenceEngine(TagBackend())
    assert engine.act("p", []).command == "base" and engine.version_id is None
    held = engine._active  # a request already in flight keeps the model it started with
    assert engine.hot_swap({"id": "v1"}) is None
    assert engine.act("p", []).command == "v1" and held.policy.act("p", []).command == "base"
    assert engine.rollback() is None and engine.act("p", []).command == "base"
    with pytest.raises(RuntimeError):
        engine.rollback()
    # an engine in another process follows the store's active version
    store.add_model_version("v2", None, None, None)
    assert engine.refresh(store) is False
    store.activate_model_version("v2")
    assert engine.refresh(store) is True and engine.version_id == "v2"
    assert engine.refresh(store) is False
