"""Insights engine: failure analysis and semantic clustering.

Each failed episode is condensed into a digest, a reasoning model names the
root cause, and the analyses are clustered by embedding similarity. Clusters
are persisted with their centroids so the same failure mode maps to the same
cluster across cycles; that is what makes attempted-vs-solved tracking work.
"""

from __future__ import annotations

import json
import logging
import re
import zlib
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np

from .config import InsightsConfig
from .store import Store, new_id

log = logging.getLogger(__name__)

CATEGORIES = (
    "missing_permissions", "file_not_found", "api_syntax_change", "missing_command",
    "missing_dependency", "timeout", "network", "syntax_error", "resource_exhausted", "unknown",
)


@dataclass
class FailureDigest:
    episode_id: str
    goal: dict
    failing_commands: list[dict] = field(default_factory=list)  # command, exit_code, stderr, stdout
    all_commands: list[str] = field(default_factory=list)
    errnos: dict[str, int] = field(default_factory=dict)
    failed_file_ops: list[dict] = field(default_factory=list)
    failed_checks: list[dict] = field(default_factory=list)
    timed_out: bool = False


@dataclass
class FailureAnalysis:
    category: str
    root_cause: str
    signature: str  # instance-independent phrase used for clustering
    failing_command: str = ""
    path: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def build_digest(store: Store, episode: dict) -> FailureDigest:
    digest = FailureDigest(episode_id=episode["id"], goal=episode["goal"])
    errnos: Counter[str] = Counter()
    for ev in store.get_events(episode["id"]):
        p = ev["payload"]
        if ev["kind"] == "command":
            digest.all_commands.append(p["command"])
            digest.timed_out = digest.timed_out or p.get("timed_out", False)
            if p["exit_code"] != 0:
                digest.failing_commands.append({
                    "command": p["command"], "exit_code": p["exit_code"],
                    "stderr": p["stderr"][-1500:], "stdout": p["stdout"][-500:],
                    "timed_out": p.get("timed_out", False),
                })
            errnos.update(p.get("error_counts", {}))
        elif ev["kind"] == "file_op" and p.get("errno"):
            digest.failed_file_ops.append(p)
        elif ev["kind"] == "goal_check" and p["exit_code"] != 0:
            digest.failed_checks.append(p)
    digest.errnos = dict(errnos)
    digest.failing_commands = digest.failing_commands[-8:]
    digest.failed_file_ops = digest.failed_file_ops[-40:]
    return digest


class Reasoner(Protocol):
    def analyze(self, digest: FailureDigest) -> FailureAnalysis: ...
    def label_cluster(self, category: str, analyses: list[FailureAnalysis]) -> tuple[str, str]: ...


# Ordered: the first rule that matches the error text wins.
_RULES: list[tuple[str, str, str]] = [
    ("missing_permissions", r"permission denied|operation not permitted|EACCES|EPERM|not writable|read-only file system",
     "the process lacked permission on a path it needed"),
    ("missing_command", r"command not found|: not found$|executable file not found|No such file or directory.*exec",
     "a required executable was not on PATH"),
    ("missing_dependency", r"ModuleNotFoundError|ImportError|No module named|cannot find module|cannot open shared object|package .* is not installed",
     "a required library or module was not installed"),
    ("api_syntax_change", r"unrecogni[sz]ed (option|argument)|invalid option|unknown (option|flag|command|argument)|illegal option|no such option|unexpected (keyword )?argument|is deprecated|has been removed|usage:",
     "the command or API was called with syntax it no longer accepts"),
    ("file_not_found", r"no such file or directory|cannot (open|stat|access)|does not exist|ENOENT|FileNotFoundError|not found",
     "an expected file or directory was missing"),
    ("network", r"connection refused|could not resolve|name or service not known|network is unreachable|timed out connecting|temporary failure in name resolution",
     "a network endpoint was unreachable"),
    ("resource_exhausted", r"no space left|out of memory|cannot allocate memory|too many open files|killed|ENOSPC|ENOMEM",
     "the environment ran out of a resource"),
    ("syntax_error", r"syntax error|SyntaxError|unexpected token|parse error|unterminated",
     "the agent produced malformed code or shell syntax"),
]
_PATH_PATTERNS = [
    r"^[\w./+-]+: (?:cannot \w+ |can't \w+ )?['\"`]?([^'\"`:\n]+?)['\"`]?: (?:Permission denied|No such file)",
    r"(?:No such file or directory|Permission denied):? ['\"]([^'\"\n]+)['\"]",
    r"(?:cannot|can't) (?:open|stat|access|create|read|write)(?: file)? ['\"`]?([^'\"`:\n]+)",
    r"^(?:sh|bash|dash): \d+: (?:cannot (?:open|create) )?([^:\n]+): ",
    r"^(?:sh|bash|dash): \d+: ([^:\n]+): (?:Permission denied|not found)",
]


def _extract_path(text: str) -> str:
    for pat in _PATH_PATTERNS:
        m = re.search(pat, text, re.M)
        if m:
            return m.group(1).strip()
    return ""


class HeuristicReasoner:
    """Rule-based failure analysis. Needs no model or network; also the
    fallback when the model-backed reasoner is unavailable."""

    def analyze(self, digest: FailureDigest) -> FailureAnalysis:
        if digest.timed_out:
            cmd = next((c["command"] for c in digest.failing_commands if c.get("timed_out")), "")
            return FailureAnalysis("timeout", "a command exceeded its time limit",
                                   "timeout command exceeded time limit", cmd)
        for failing in reversed(digest.failing_commands):
            text = failing["stderr"] + "\n" + failing["stdout"]
            for category, pattern, cause in _RULES:
                if re.search(pattern, text, re.I | re.M):
                    return FailureAnalysis(
                        category, cause, f"{category} {cause} {_normalize(_error_line(text, pattern))}",
                        failing["command"], _extract_path(text),
                    )
        for errno, category in (("EACCES", "missing_permissions"), ("EPERM", "missing_permissions")):
            ops = [f for f in digest.failed_file_ops if f.get("errno") == errno]
            if ops:
                cause = next(c for cat, _, c in _RULES if cat == category)
                cmd = digest.failing_commands[-1]["command"] if digest.failing_commands else ""
                return FailureAnalysis(category, cause, f"{category} {cause}", cmd, ops[-1]["path"])
        if digest.failing_commands:
            last = digest.failing_commands[-1]
            text = (last["stderr"] or last["stdout"]).strip().splitlines()
            line = text[-1] if text else f"exit code {last['exit_code']}"
            return FailureAnalysis("unknown", "a command failed for an unrecognised reason",
                                   f"unknown command failed {_normalize(line)}", last["command"])
        return FailureAnalysis(
            "unknown", "every command succeeded but the goal checks did not pass",
            "unknown goal not reached " + _normalize(" ".join(c["check"] for c in digest.failed_checks)),
        )

    def label_cluster(self, category: str, analyses: list[FailureAnalysis]) -> tuple[str, str]:
        cause = Counter(a.root_cause for a in analyses).most_common(1)[0][0]
        return category.replace("_", " "), cause


def _error_line(text: str, pattern: str) -> str:
    for line in text.splitlines():
        if re.search(pattern, line, re.I):
            return line
    return ""


def _normalize(text: str) -> str:
    """Strip instance detail (paths, quoted strings, numbers) from an error line."""
    text = re.sub(r"'[^']*'|\"[^\"]*\"|`[^`]*`", " ", text)
    text = re.sub(r"[\w.+-]*/[\w./+-]*", " ", text)
    text = re.sub(r"\b[\w-]+\.[a-z]{1,5}\b", " ", text)
    text = re.sub(r"\d+", " ", text)
    return " ".join(re.findall(r"[a-zA-Z_]{2,}", text.lower()))


SYSTEM_PROMPT = """You analyse why an autonomous shell agent failed a task.

You receive a JSON digest of one failed episode: the goal, the commands that exited non-zero with \
their output, failing syscalls and file operations, and the goal checks that did not pass.

Identify the single root cause that most directly prevented the goal. Distinguish the root cause \
from its downstream symptoms: a later "file not found" is often the consequence of an earlier \
command that failed for a different reason.

The `signature` field is used to group this failure with others of the same kind, so write it as a \
short lowercase phrase that describes the failure mode and would read the same for any other \
episode failing in the same way. Leave out file names, paths, numbers and anything else specific \
to this episode. Use category "unknown" when the evidence does not support one of the others."""


class ClaudeReasoner:
    """Failure analysis by a reasoning model through the Anthropic API."""

    def __init__(self, model: str = "claude-opus-5-5", client=None):
        import anthropic
        from pydantic import BaseModel

        from typing import Literal

        self._anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.model = model
        self._fallback = HeuristicReasoner()

        class Analysis(BaseModel):
            category: Literal[CATEGORIES]  # type: ignore[valid-type]
            root_cause: str
            signature: str
            failing_command: str
            path: str

        class ClusterLabel(BaseModel):
            label: str
            description: str

        self._Analysis, self._ClusterLabel = Analysis, ClusterLabel

    def _parse(self, system: str, content: str, schema):
        try:
            response = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=16000,
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
                # If a safety classifier declines, the API reruns the request on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=system,
                messages=[{"role": "user", "content": content}],
                output_format=schema,
            )
        except self._anthropic.RateLimitError:
            log.warning("reasoner rate limited; using heuristic analysis")
            return None
        except self._anthropic.APIStatusError as exc:
            log.warning("reasoner request failed (%s); using heuristic analysis", exc.status_code)
            return None
        except self._anthropic.APIConnectionError:
            log.warning("reasoner unreachable; using heuristic analysis")
            return None
        if response.stop_reason in ("refusal", "max_tokens"):
            log.warning("reasoner stopped with %s; using heuristic analysis", response.stop_reason)
            return None
        return response.parsed_output

    def analyze(self, digest: FailureDigest) -> FailureAnalysis:
        parsed = self._parse(SYSTEM_PROMPT, json.dumps(asdict(digest), indent=1), self._Analysis)
        if parsed is None:
            return self._fallback.analyze(digest)
        return FailureAnalysis(
            parsed.category, parsed.root_cause, f"{parsed.category} {parsed.signature}",
            parsed.failing_command, parsed.path,
        )

    def label_cluster(self, category: str, analyses: list[FailureAnalysis]) -> tuple[str, str]:
        parsed = self._parse(
            "You name clusters of related agent failures. Given the root causes of the failures in "
            "one cluster, return a label of at most five words and a one-sentence description of "
            "what they have in common.",
            json.dumps({"category": category, "root_causes": [a.root_cause for a in analyses[:30]]}),
            self._ClusterLabel,
        )
        if parsed is None:
            return self._fallback.label_cluster(category, analyses)
        return parsed.label, parsed.description


class HashingEmbedder:
    """Dependency-free text embedding: hashed unigrams and bigrams, L2-normalised.
    Swap in a learned embedding model by passing any object with `embed`."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        words = re.findall(r"[a-z_]{2,}", text.lower())
        vec = np.zeros(self.dim, dtype=np.float64)
        for token in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
            h = zlib.crc32(token.encode())
            vec[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


@dataclass
class InsightsReport:
    analyzed: int = 0
    new_clusters: list[str] = field(default_factory=list)
    assignments: dict[str, list[str]] = field(default_factory=dict)  # cluster_id -> episode ids


def make_reasoner(config: InsightsConfig) -> Reasoner:
    if config.reasoner == "claude":
        return ClaudeReasoner(config.model)
    if config.reasoner == "heuristic":
        return HeuristicReasoner()
    raise ValueError(f"unknown reasoner: {config.reasoner!r}")


class InsightsEngine:
    def __init__(self, store: Store, config: InsightsConfig, reasoner: Reasoner | None = None,
                 embedder=None):
        self.store = store
        self.config = config
        self.reasoner = reasoner or make_reasoner(config)
        self.embedder = embedder or HashingEmbedder(config.embedding_dim)

    def run(self, limit: int | None = None) -> InsightsReport:
        """Analyse every failure not yet processed and fold it into the clusters."""
        report = InsightsReport()
        clusters = {c["id"]: c for c in self.store.list_clusters()}
        centroids = {cid: np.array(c["centroid"]) for cid, c in clusters.items()}
        touched: dict[str, list[FailureAnalysis]] = {}
        pending = self.store.list_episodes(status="failure", analyzed=False, limit=limit)
        for episode in reversed(pending):  # oldest first
            analysis = self.reasoner.analyze(build_digest(self.store, episode))
            if analysis.category not in CATEGORIES:
                analysis.category = "unknown"
            vec = self.embedder.embed(analysis.signature)
            best, best_sim = None, self.config.similarity_threshold
            for cid, centroid in centroids.items():
                if clusters[cid]["category"] != analysis.category:
                    continue
                sim = _cos(vec, centroid)
                if sim >= best_sim:
                    best, best_sim = cid, sim
            if best is None:
                best = new_id("cl")
                clusters[best] = {"id": best, "label": analysis.category, "category": analysis.category,
                                  "description": analysis.root_cause, "size": 0}
                centroids[best] = np.zeros_like(vec)
                report.new_clusters.append(best)
            n = clusters[best]["size"]
            centroids[best] = (centroids[best] * n + vec) / (n + 1)
            clusters[best]["size"] = n + 1
            touched.setdefault(best, []).append(analysis)
            report.assignments.setdefault(best, []).append(episode["id"])
            self.store.upsert_cluster({**clusters[best], "centroid": centroids[best].tolist()})
            self.store.mark_analyzed(episode["id"], best, analysis.to_dict())
            report.analyzed += 1
        for cid in report.new_clusters:
            label, description = self.reasoner.label_cluster(clusters[cid]["category"], touched[cid])
            clusters[cid].update(label=label, description=description)
            self.store.upsert_cluster({**clusters[cid], "centroid": centroids[cid].tolist()})
        return report
