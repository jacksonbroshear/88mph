"""Weight update protocol: fetch trained weights and prove they are intact.

A training job publishes an artifact described by a manifest:

    {"version": "...", "parent": "...", "backend": "local" | "tinker",
     "files": {"<relative path>": {"sha256": "...", "size": N}}, "metadata": {...}}

signed with HMAC-SHA256 under a key shared by trainer and host
(`SELFFORGE_SIGNING_KEY`). The host downloads into a staging directory, checks
the signature, sizes and digests, then renames the directory into place; a
version is never visible half-written. Digests are re-checked every time a
version is loaded.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

MANIFEST = "manifest.json"
SIGNATURE = "manifest.sig"
MAX_FILE_BYTES = 20 * 1024**3
_CHUNK = 1 << 20


class WeightsError(Exception):
    pass


def signing_key() -> bytes | None:
    key = os.environ.get("SELFFORGE_SIGNING_KEY")
    return key.encode() if key else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def canonical(manifest: dict) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def sign(manifest: dict, key: bytes) -> str:
    return hmac.new(key, canonical(manifest), hashlib.sha256).hexdigest()


def build_manifest(directory: Path, version: str, parent: str | None, backend: str,
                   metadata: dict | None = None) -> dict:
    """Describe the files in `directory` and write manifest (and signature if a key is set)."""
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name not in (MANIFEST, SIGNATURE):
            files[path.relative_to(directory).as_posix()] = {
                "sha256": sha256_file(path), "size": path.stat().st_size,
            }
    manifest = {"version": version, "parent": parent, "backend": backend, "files": files,
                "metadata": metadata or {}}
    (directory / MANIFEST).write_bytes(canonical(manifest))
    key = signing_key()
    if key:
        (directory / SIGNATURE).write_text(sign(manifest, key))
    return manifest


def _safe_join(root: Path, rel: str) -> Path:
    if rel.startswith(("/", "\\")) or ".." in Path(rel).parts or "\x00" in rel:
        raise WeightsError(f"unsafe path in manifest: {rel!r}")
    return root / rel


def _fetch(url: str, dest: Path, expected_size: int | None) -> None:
    scheme = urllib.parse.urlparse(url).scheme
    dest.parent.mkdir(parents=True, exist_ok=True)
    if scheme == "file":
        src = Path(urllib.request.url2pathname(urllib.parse.urlparse(url).path))
        if src.stat().st_size > MAX_FILE_BYTES:
            raise WeightsError(f"{src} exceeds the size limit")
        shutil.copyfile(src, dest)
        return
    if scheme != "https":
        raise WeightsError(f"refusing to download weights over {scheme!r}; https is required")
    request = urllib.request.Request(url, headers={"User-Agent": "selfforge"})
    limit = expected_size if expected_size is not None else MAX_FILE_BYTES
    written = 0
    with urllib.request.urlopen(request, timeout=300) as resp, open(dest, "wb") as out:
        while chunk := resp.read(_CHUNK):
            written += len(chunk)
            if written > limit:
                raise WeightsError(f"download of {dest.name} exceeded {limit} bytes")
            out.write(chunk)


def verify_dir(directory: Path, require_signature: bool | None = None) -> dict:
    """Check signature (when a key is configured), sizes and digests. Returns the manifest."""
    manifest_path = directory / MANIFEST
    if not manifest_path.is_file():
        raise WeightsError(f"{directory}: no manifest")
    raw = manifest_path.read_bytes()
    try:
        manifest = json.loads(raw)
    except ValueError as exc:
        raise WeightsError(f"{directory}: manifest is not valid JSON") from exc
    key = signing_key()
    if require_signature is None:
        require_signature = key is not None
    if require_signature:
        if key is None:
            raise WeightsError("signature required but SELFFORGE_SIGNING_KEY is not set")
        sig_path = directory / SIGNATURE
        if not sig_path.is_file():
            raise WeightsError(f"{directory}: manifest is unsigned")
        if not hmac.compare_digest(sig_path.read_text().strip(), sign(manifest, key)):
            raise WeightsError(f"{directory}: manifest signature does not match")
    listed = set(manifest.get("files", {}))
    present = {p.relative_to(directory).as_posix() for p in directory.rglob("*")
               if p.is_file() and p.name not in (MANIFEST, SIGNATURE)}
    if present - listed:
        raise WeightsError(f"{directory}: files not in manifest: {sorted(present - listed)}")
    for rel, info in manifest["files"].items():
        path = _safe_join(directory, rel)
        if not path.is_file():
            raise WeightsError(f"{directory}: missing file {rel}")
        if path.stat().st_size != info["size"]:
            raise WeightsError(f"{directory}: size mismatch for {rel}")
        if sha256_file(path) != info["sha256"]:
            raise WeightsError(f"{directory}: digest mismatch for {rel}")
    return manifest


def manifest_digest(directory: Path) -> str:
    return sha256_file(directory / MANIFEST)


def download_artifact(artifact: dict, versions_dir: Path) -> tuple[Path, dict]:
    """Fetch a published artifact into `versions_dir/<version>` and verify it.

    `artifact` is what the bridge reports for a finished job:
        {"manifest": {...}, "signature": "..."|None, "urls": {relpath: url}}
    When the manifest carries no digests (the remote service publishes none),
    they are pinned at download time and enforced from then on.
    """
    manifest = dict(artifact["manifest"])
    version = manifest["version"]
    if not version or "/" in version or version.startswith("."):
        raise WeightsError(f"bad version id {version!r}")
    final = versions_dir / version
    if final.exists():
        raise WeightsError(f"version {version} already exists")
    key = signing_key()
    if key is not None:
        signature = artifact.get("signature")
        if not signature or not hmac.compare_digest(signature, sign(manifest, key)):
            raise WeightsError(f"artifact {version}: manifest signature missing or invalid")
    staging = versions_dir / f".staging-{version}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        files = manifest.setdefault("files", {})
        for rel, url in artifact["urls"].items():
            info = files.get(rel)
            dest = _safe_join(staging, rel)
            _fetch(url, dest, info["size"] if info else None)
            if info is None:
                files[rel] = {"sha256": sha256_file(dest), "size": dest.stat().st_size}
                manifest.setdefault("metadata", {})["digests_pinned_at_download"] = True
        missing = set(files) - set(artifact["urls"])
        if missing:
            raise WeightsError(f"artifact {version}: no download URL for {sorted(missing)}")
        (staging / MANIFEST).write_bytes(canonical(manifest))
        if key is not None:
            (staging / SIGNATURE).write_text(sign(manifest, key))
        verify_dir(staging)
        os.replace(staging, final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final, manifest
