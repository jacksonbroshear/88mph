"""Command-line interface: `python -m selfforge <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from .config import Config
from .telemetry import Goal

EXAMPLE_CONFIG = Path(__file__).resolve().parent / "selfforge.example.toml"


def _system(args):
    from .system import build_system

    return build_system(Config.load(args.config))


def cmd_init(args) -> int:
    target = Path("selfforge.toml")
    if target.exists():
        print(f"{target} already exists; leaving it untouched")
    else:
        target.write_text(EXAMPLE_CONFIG.read_text())
        print(f"wrote {target}")
    print("build the sandbox image with:  docker build -t selfforge-sandbox:latest docker/")
    return 0


def cmd_run_task(args) -> int:
    goal = Goal.from_dict(json.loads(Path(args.goal).read_text()))
    episode, status = _system(args).agent.run_task(goal)
    print(f"{episode}: {status}")
    return 0 if status == "success" else 1


def cmd_ingest(args) -> int:
    results = _system(args).telemetry.ingest_jsonl(args.file)
    failures = sum(status == "failure" for _, status in results)
    print(f"ingested {len(results)} episodes ({failures} failures)")
    return 0


def cmd_analyze(args) -> int:
    system = _system(args)
    report = system.insights.run()
    print(f"analyzed {report.analyzed} failures; {len(report.new_clusters)} new clusters")
    _print_clusters(system.store)
    return 0


def cmd_envs(args) -> int:
    system = _system(args)
    cluster = system.store.get_cluster(args.cluster)
    if cluster is None:
        print(f"no such cluster: {args.cluster}", file=sys.stderr)
        return 2
    train, held_out = system.orchestrator._environments(cluster)
    json.dump({"train": [s.to_dict() for s in train], "held_out": [s.to_dict() for s in held_out]},
              sys.stdout, indent=2)
    print()
    return 0


def cmd_cycle(args) -> int:
    from .loop import CycleBusy

    system = _system(args)
    reason = system.trigger.check()
    if reason is None and not args.force:
        print("no trigger condition is met (use --force to run anyway)")
        return 0
    try:
        result = system.orchestrator.run_cycle(reason or "manual")
    except CycleBusy as exc:
        print(exc, file=sys.stderr)
        return 3
    if reason:
        system.trigger.mark_ran(reason)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def cmd_daemon(args) -> int:
    system = _system(args)
    print("watching for trigger conditions; Ctrl-C to stop")
    try:
        system.trigger.run_forever(system.orchestrator.run_cycle)
    except KeyboardInterrupt:
        pass
    return 0


def _print_clusters(store) -> None:
    for c in store.list_clusters():
        outcomes = [a["outcome"] for a in store.list_attempts(c["id"])]
        print(f"  {c['id']}  {c['status']:<9} size={c['size']:<4} attempts={c['attempts']} "
              f"reopens={c['reopens']}  [{c['category']}] {c['label']}  {outcomes}")


def cmd_status(args) -> int:
    system = _system(args)
    store = system.store
    print(f"episodes: {store.count_episodes('success')} success, {store.count_episodes('failure')} failure "
          f"({store.count_episodes('failure', analyzed=False)} unprocessed)")
    active = store.active_model_version()
    print(f"active model: {active['id'] if active else 'base'}")
    for v in store.list_model_versions():
        print(f"  {v['id']}  {v['status']:<9} parent={v['parent']}  "
              f"{datetime.fromtimestamp(v['created_at']):%Y-%m-%d %H:%M}")
    print("failure clusters (attempted vs solved):")
    _print_clusters(store)
    print("recent cycles:")
    for c in store.list_cycles(5):
        print(f"  {c['id']}  {c['status']:<9} {datetime.fromtimestamp(c['started_at']):%Y-%m-%d %H:%M}  "
              f"{c['trigger']}  {c['summary'].get('note', '')}")
    print(f"trigger now: {system.trigger.check() or 'none'}")
    return 0


def cmd_demo(args) -> int:
    from .demo import run_demo

    with tempfile.TemporaryDirectory(prefix="selfforge-demo-") as tmp:
        _, summary = run_demo(tmp, iterations=args.iterations)
    return 0 if summary["after"] > summary["before"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="selfforge", description=__doc__)
    parser.add_argument("-c", "--config", help="path to selfforge.toml (default: ./selfforge.toml)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="write an example config").set_defaults(fn=cmd_init)
    p = sub.add_parser("run-task", help="run the agent on a goal (JSON file) in a traced sandbox")
    p.add_argument("goal")
    p.set_defaults(fn=cmd_run_task)
    p = sub.add_parser("ingest", help="ingest externally captured traces (JSONL)")
    p.add_argument("file")
    p.set_defaults(fn=cmd_ingest)
    sub.add_parser("analyze", help="run failure analysis and clustering").set_defaults(fn=cmd_analyze)
    p = sub.add_parser("envs", help="print the environments synthesized for a cluster")
    p.add_argument("cluster")
    p.set_defaults(fn=cmd_envs)
    p = sub.add_parser("cycle", help="run one training cycle if a trigger condition is met")
    p.add_argument("--force", action="store_true", help="run even if no trigger condition is met")
    p.set_defaults(fn=cmd_cycle)
    sub.add_parser("daemon", help="run cycles whenever a trigger condition is met").set_defaults(fn=cmd_daemon)
    sub.add_parser("status", help="show models, clusters, attempts and cycles").set_defaults(fn=cmd_status)
    p = sub.add_parser("demo", help="offline end-to-end run with the local sandbox and reference policy")
    p.add_argument("--iterations", type=int, default=20)
    p.set_defaults(fn=cmd_demo)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        return args.fn(args)
    except ModuleNotFoundError as exc:
        extras = {"tinker": "tinker", "anthropic": "claude", "pydantic": "claude"}
        if exc.name not in extras:
            raise
        print(f"the configured backend needs the '{exc.name}' package: "
              f"pip install 'selfforge[{extras[exc.name]}]'", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
