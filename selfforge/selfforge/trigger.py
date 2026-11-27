"""Event-driven trigger: decide when a training cycle should run.

Two conditions start a cycle:
  * threshold: enough unprocessed failure logs have accumulated;
  * idle:      it is inside the configured quiet window (night, by default),
               the machine is idle, no agent episode is running, and there is
               something to work on. At most one idle run per window.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta
from typing import Callable

from .config import TriggerConfig
from .store import Store

log = logging.getLogger(__name__)
_LAST_IDLE_KEY = "last_idle_window"


class Trigger:
    def __init__(self, store: Store, config: TriggerConfig,
                 now: Callable[[], datetime] = datetime.now,
                 loadavg: Callable[[], float] = lambda: os.getloadavg()[0],
                 has_backlog: Callable[[], bool] = lambda: False):
        self.store = store
        self.config = config
        self._now = now
        self._loadavg = loadavg
        self._has_backlog = has_backlog  # open clusters whose cooldown has elapsed

    def pending_failures(self) -> int:
        return self.store.count_episodes("failure", analyzed=False)

    def _window_id(self, now: datetime) -> str | None:
        start, end, hour = self.config.idle_window_start, self.config.idle_window_end, now.hour
        if start == end:
            return None
        if start < end:
            return now.strftime("%Y-%m-%d") if start <= hour < end else None
        if hour >= start:  # window wraps midnight; identify it by the day it began
            return now.strftime("%Y-%m-%d")
        if hour < end:
            return (now - timedelta(days=1)).strftime("%Y-%m-%d")
        return None

    def _machine_idle(self) -> bool:
        if self._loadavg() / (os.cpu_count() or 1) > self.config.max_load_per_cpu:
            return False
        recent = time.time() - 3600
        return not any(e["started_at"] > recent for e in self.store.list_episodes(status="running"))

    def check(self) -> str | None:
        """Return the reason to run a cycle now, or None."""
        pending = self.pending_failures()
        if pending >= self.config.failure_threshold:
            return f"threshold: {pending} unprocessed failures"
        window = self._window_id(self._now())
        if window is None or self.store.kv_get(_LAST_IDLE_KEY) == window:
            return None
        if pending < self.config.idle_min_failures and not self._has_backlog():
            return None
        if not self._machine_idle():
            return None
        return f"idle: window {window}, {pending} unprocessed failures"

    def mark_ran(self, reason: str) -> None:
        if reason.startswith("idle"):
            window = self._window_id(self._now())
            if window:
                self.store.kv_set(_LAST_IDLE_KEY, window)

    def run_forever(self, run_cycle: Callable[[str], object], stop: Callable[[], bool] = lambda: False) -> None:
        while not stop():
            reason = self.check()
            if reason:
                log.info("starting cycle (%s)", reason)
                self.mark_ran(reason)
                try:
                    run_cycle(reason)
                except Exception:
                    log.exception("cycle failed")
            time.sleep(self.config.poll_seconds)
