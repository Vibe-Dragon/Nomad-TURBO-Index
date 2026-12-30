"""Compatibility for a hand-installed loopback bridge from before 1.4.0.

Turbo ships its own router now (remote_search.py). One earlier setup used a
separate host service that imports these names and reads a flag file. That
service is not part of Turbo. When it is installed and NOMAD points at one
of its loopback ports, the Models switch keeps using it.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

EMBED_MODEL = "nomic-embed-text:v1.5"
EMBED_PORT = 11434
FLAG_NAME = "strata-kb-patch"
BRIDGE_UNIT = Path("/etc/systemd/system/strata-nomad-loopback.service")
BRIDGE_PORTS = (47831, 47832, 18500)


def bridge_serves(url: str, unit: Path = BRIDGE_UNIT) -> bool:
    """True when the old bridge is installed and this address goes through it."""
    try:
        parts = urlsplit(url)
        if parts.hostname not in ("127.0.0.1", "localhost", "::1") or parts.port not in BRIDGE_PORTS:
            return False
        return unit.is_file()
    except (ValueError, OSError):
        return False


def flag_path(directory: Path) -> Path:
    return directory / FLAG_NAME


def kb_enabled(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def route_for(path: str) -> str:
    """Which listener a collapsed /v1 path uses while the patch is on."""
    clean = path.split("?", 1)[0]
    if clean == "/v1/embeddings":
        return "embed"
    if clean == "/v1/models":
        return "models"
    return "share"


def add_embed_model(body: bytes, model: str = EMBED_MODEL) -> bytes:
    """Add the embedder to an OpenAI model list. Leave any other body alone."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return body
    rows = data.get("data") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return body
    if any(isinstance(row, dict) and row.get("id") == model for row in rows):
        return body
    rows.append({"id": model, "object": "model", "owned_by": "ollama"})
    return json.dumps(data, separators=(",", ":")).encode()


def set_patch(on: bool, directory: Path, container: str, runner=subprocess.run) -> str:
    """Turn the patch on or off. On starts the local embedder first."""
    path = flag_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not on:
        path.unlink(missing_ok=True)
        return "Library search is off. Chat stays on the remote AI server."
    if not container:
        raise RuntimeError("The local embedder container was not found.")
    _start_embedder(container, runner)
    path.write_text("on\n", encoding="utf-8")
    return "Library search uses the local embedder. Chat stays on the remote AI server."


def _start_embedder(container: str, runner) -> None:
    started = runner(
        ["docker", "start", container],
        text=True,
        capture_output=True,
    )
    if started.returncode != 0:
        detail = (started.stderr or started.stdout or "").strip()
        raise RuntimeError(detail or "The local embedder did not start.")
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        ready = runner(
            ["docker", "exec", container, "ollama", "list"],
            text=True,
            capture_output=True,
        )
        if ready.returncode == 0:
            return
        time.sleep(0.4)
    raise RuntimeError("The local embedder did not answer in time.")
