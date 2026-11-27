from datetime import datetime

from conftest import failed_episode

from selfforge.config import TriggerConfig
from selfforge.trigger import Trigger


def make(store, hour, load=0.0, backlog=False, **cfg):
    clock = {"now": datetime(2026, 3, 10, hour, 30)}
    config = TriggerConfig(failure_threshold=3, idle_window_start=1, idle_window_end=5, **cfg)
    trigger = Trigger(store, config, now=lambda: clock["now"], loadavg=lambda: load,
                      has_backlog=lambda: backlog)
    return trigger, clock


def test_threshold_fires_at_any_hour(store, telemetry):
    trigger, _ = make(store, hour=14)
    for _ in range(2):
        failed_episode(telemetry, "boom")
    assert trigger.check() is None
    failed_episode(telemetry, "boom")
    assert trigger.check().startswith("threshold: 3")


def test_idle_window_fires_once_per_night(store, telemetry):
    failed_episode(telemetry, "boom")
    day, _ = make(store, hour=14)
    assert day.check() is None
    night, clock = make(store, hour=2)
    reason = night.check()
    assert reason.startswith("idle")
    night.mark_ran(reason)
    assert night.check() is None  # already ran in this window
    clock["now"] = datetime(2026, 3, 11, 2, 0)
    assert night.check().startswith("idle")  # next night


def test_idle_needs_work_and_a_quiet_machine(store, telemetry):
    assert make(store, hour=2)[0].check() is None  # nothing to do
    assert make(store, hour=2, backlog=True)[0].check().startswith("idle")  # retry backlog counts
    failed_episode(telemetry, "boom")
    assert make(store, hour=2, load=10_000.0)[0].check() is None  # machine busy
    store.create_episode({"description": "in flight"}, None)
    assert make(store, hour=2)[0].check() is None  # agent mid-task


def test_window_wrapping_midnight(store, telemetry):
    failed_episode(telemetry, "boom")
    clock = {"now": datetime(2026, 3, 10, 23, 0)}
    trigger = Trigger(store, TriggerConfig(idle_window_start=22, idle_window_end=4),
                      now=lambda: clock["now"], loadavg=lambda: 0.0)
    reason = trigger.check()
    assert reason and "2026-03-10" in reason
    trigger.mark_ran(reason)
    clock["now"] = datetime(2026, 3, 11, 3, 0)  # same window, after midnight
    assert trigger.check() is None
    clock["now"] = datetime(2026, 3, 11, 12, 0)
    assert trigger.check() is None
