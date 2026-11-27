# selfforge

A self-improving agent loop. The agent works in a traced sandbox; its failures are
analysed and clustered; each cluster is turned into reinforcement-learning
environments of graded difficulty; training is offloaded to a remote cluster; and
the resulting weights are hot-swapped into the live agent only after they pass a
regression suite built from tasks the agent already handles.

```
 agent ──► sandbox (Docker + strace) ──► telemetry store (SQLite)
   ▲                                          │  Success / Failure tags
   │ hot-swap                                 ▼
 inference engine ◄── verification ◄── weights ◄── cloud bridge ◄── environments ◄── insights
                      sandbox           (verified)  (Tinker)        (4 tiers)        (clusters)
```

## Quick start

```bash
pip install -e .                 # add ".[tinker]" and/or ".[claude]" for the integrations
python -m selfforge demo         # offline end-to-end run, about 40 seconds
python -m pytest                 # test suite
```

The demo uses the local sandbox and a small built-in reference policy, so it needs
no container runtime, API key or GPU. Typical output: the base model completes 4 of
10 tasks, one cycle finds two failure clusters, trains, passes verification and
swaps, and the new model completes 10 of 10.

For real use:

```bash
docker build -t selfforge-sandbox:latest docker/
python -m selfforge init                      # writes selfforge.toml
export TINKER_API_KEY=...                     # training and inference on Tinker
export ANTHROPIC_API_KEY=...                  # only if [insights] reasoner = "claude"
export SELFFORGE_SIGNING_KEY=...              # recommended: sign weight manifests

python -m selfforge run-task goal.json        # run the agent on one task
python -m selfforge daemon                    # run cycles when a trigger condition is met
python -m selfforge status                    # models, clusters, attempts, cycles
```

A goal file says what to do and how to tell that it worked:

```json
{
  "description": "Export last month's orders to `out/orders.csv`.",
  "setup": ["mkdir -p out && cp /fixtures/orders.db ."],
  "checks": ["test -s out/orders.csv", "head -1 out/orders.csv | grep -q order_id"],
  "max_steps": 20
}
```

`checks` are shell commands run in the sandbox when the agent stops; the episode is
tagged Success only if all exit 0. `setup` makes the task replayable, which is what
allows a successful episode to be used later as a regression test.

## How the blueprint maps to the code

| Blueprint item | Module | What it does |
|---|---|---|
| Agent environment | `sandbox.py`, `agent.py` | One container per episode: no network, memory and pid limits, unprivileged `agent` user. Every command runs under `strace -f`; syscalls, file operations and terminal output go to the store, and the complete raw trace is kept gzip-compressed on disk. |
| Telemetry manager | `telemetry.py`, `store.py` | Ingests traces (live, or from JSONL with `ingest`) and tags each episode Success or Failure against the goal's checks. |
| Insights engine | `insights.py` | A reasoning model (Claude, or built-in rules) names the root cause of each failure. Failures are embedded and clustered by cosine similarity; centroids persist, so a failure mode keeps its cluster across cycles. |
| Generator | `envgen.py` | Picks the fault template for the cluster's category, parameterises it from the real trace, and emits environments with a reset/step interface. Each is checked before use: the failure must reproduce and the reference solution must pass. |
| Difficulty scaling | `envgen.py` | Tier 1 *isolated* (the failing command and its error), tier 2 *contextual* (distractors, error hidden), tier 3 *workflow* (fault inside a pipeline), tier 4 *system-wide* (several faults chained, plus the original task's own setup and checks). |
| Cloud offload bridge | `training/bridge.py` | `TinkerBridge` runs LoRA RL fine-tuning on Tinker: sampling and gradient steps happen remotely, the host only steps sandboxes. Submit / poll / cancel interface. |
| Weight update protocol | `weights.py`, `inference.py` | HTTPS-only download into a staging directory, HMAC-signed manifest, SHA-256 per file, atomic rename into place, digests re-checked on every load. The engine loads the new model fully before moving its pointer, keeps the old one for rollback, and in-flight requests finish on the model they started with. |
| Event-driven trigger | `trigger.py` | Runs a cycle when unprocessed failures reach a threshold, or once per night-time window when the machine is idle and no episode is running. |
| Verification sandbox | `verify.py` | Before any swap, the candidate and the current model both replay a sample of previously successful tasks (plus held-out environments of clusters already solved). Any regression rejects the candidate. It must then also improve on held-out environments of the target clusters. |
| State persistence | `store.py`, `loop.py` | Every attempt on a cluster is recorded with its outcome. A cluster is abandoned after `max_attempts_per_cluster` unsolved attempts, retries back off exponentially, and a solved cluster can be reopened by new failures at most `max_reopens` times. |

## One cycle

1. Analyse new failures and assign them to clusters.
2. Select open clusters that still have attempts left and are past their cooldown.
3. Synthesize and validate training environments and separate held-out ones.
4. If the live model already solves the held-out set, mark the cluster solved and skip it.
5. Submit one training job covering the remaining clusters; wait for it.
6. Download the weights and verify signature and digests.
7. Run the verification sandbox. Regression, or no improvement: reject, record the attempt.
8. Otherwise record the new active version, hot-swap, and mark each cluster solved or not.

An agent running in a different process from the daemon picks up the swap by
following the store's active version before each task.

## Failure categories

Templated, with reference solutions: `missing_permissions`, `file_not_found`,
`api_syntax_change`, `missing_command`, `missing_dependency`. Other categories
(`timeout`, `network`, `syntax_error`, `resource_exhausted`, `unknown`) have no
template; their environments replay the original failed task, which requires that
task to have `checks`. To cover a new failure mode, add a function to `FAULTS` in
`envgen.py` that returns a `Fault` (setup, failing command, checks, solution).

## Limits to know about

- **Tinker and Claude have not been run against the live services from this
  repository.** Both integrations are tested against the real SDK types with the
  network layer replaced (`tests/test_integrations.py`). Expect to tune
  `[training]` hyperparameters, and check the chat template and stop sequence for
  your base model, on first real use.
- Tinker publishes no checksums for exported weights, so digests are pinned at
  download time and enforced afterwards. With Tinker, the hot-swapped model is
  served by Tinker's sampler; the downloaded adapter is the verified local copy.
- `LocalSandbox` runs commands on the host and is not a security boundary. Use it
  for development and tests only.
- `LocalPolicy` is a reference policy for exercising the loop offline (a linear
  softmax over repair templates). It is not a general agent.
- Environment setup and goal checks run as root inside the sandbox container.
