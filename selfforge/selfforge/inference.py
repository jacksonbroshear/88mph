"""The live inference engine and its hot-swap.

The engine holds the active model behind a lock. A swap loads the new model
completely before the pointer moves, so requests in flight finish on the model
they started with and no request ever sees a half-loaded model. The previous
model stays loaded for an immediate rollback.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Protocol

from .policy import Action, Policy

log = logging.getLogger(__name__)


class ModelBackend(Protocol):
    """Turns a stored model version into something that can act."""

    def load(self, version: dict | None) -> Policy:
        """`version` is a model_versions row; None means the base model."""
        ...


@dataclass
class LoadedModel:
    version_id: str | None
    policy: Policy


class InferenceEngine:
    def __init__(self, backend: ModelBackend, version: dict | None = None):
        self.backend = backend
        self._lock = threading.Lock()
        self._active = LoadedModel(version["id"] if version else None, backend.load(version))
        self._previous: LoadedModel | None = None

    @property
    def version_id(self) -> str | None:
        with self._lock:
            return self._active.version_id

    def act(self, prompt: str, history: list[tuple[str, str]]) -> Action:
        with self._lock:
            model = self._active  # take a reference; inference runs outside the lock
        return model.policy.act(prompt, history)

    def shadow(self, version: dict | None) -> Policy:
        """Load a version without activating it (for the verification sandbox)."""
        return self.backend.load(version)

    def hot_swap(self, version: dict, policy: Policy | None = None) -> str | None:
        """Activate `version`. Returns the id of the version it replaced."""
        loaded = LoadedModel(version["id"], policy or self.backend.load(version))
        with self._lock:
            self._previous, self._active = self._active, loaded
            replaced = self._previous.version_id
        log.info("hot-swapped %s -> %s", replaced, loaded.version_id)
        return replaced

    def refresh(self, store) -> bool:
        """Follow the store's active version. Lets an agent in another process
        pick up a swap made by the training daemon. Returns True if it swapped."""
        active = store.active_model_version()
        target = active["id"] if active else None
        if target == self.version_id or active is None:
            return False
        self.hot_swap(active)
        return True

    def rollback(self) -> str | None:
        """Return to the model that was active before the last swap."""
        with self._lock:
            if self._previous is None:
                raise RuntimeError("no previous model to roll back to")
            self._active, self._previous = self._previous, None
            return self._active.version_id
