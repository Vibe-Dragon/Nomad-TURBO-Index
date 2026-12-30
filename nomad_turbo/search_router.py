"""Router that sits between NOMAD and a remote AI server.

NOMAD sends chat and library search to one address. This router sends the
embedding calls library search needs to the local Ollama container and sends
everything else to the remote AI server. It adds the embedding model to the
model list, so NOMAD finds it, and it tells NOMAD when the remote server says
a model reads images.

This file runs alone inside its own container, with only the standard
library. It does not import the rest of Turbo and does not patch NOMAD.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import select
import signal
import socket
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urljoin, urlsplit

DEFAULT_MODEL = "nomic-embed-text:v1.5"
# NOMAD looks for this text in the model list before it searches.
NOMAD_MODEL_MARK = "nomic-embed-text"
HEALTH_PATH = "/nomad-turbo/health"
CHECK_PATH = "/nomad-turbo/check"

EMBED_PATHS = ("/v1/embeddings", "/api/embed", "/api/embeddings")
# Ollama calls that name one model. For the embedding model they go local.
MODEL_PATHS = ("/api/show", "/api/generate", "/api/pull")
LIST_PATHS = ("/v1/models", "/api/tags")

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "expect",
}
CONNECT_SECONDS = 8
# A cold model load or a long prompt can stay quiet for many minutes.
READ_SECONDS = 1800
MAX_BODY = 256 * 1024 * 1024
MAX_LIST = 32 * 1024 * 1024
PROBE_SECONDS = 1.0
PROBE_KEEP = 60.0
PROBE_MISS_KEEP = 600.0


def log(message: str) -> None:
    print(message, flush=True)


def _json(body: bytes):
    try:
        return json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None


def _dump(value) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


# ---------------------------------------------------------------- addresses


class Target:
    """One server the router forwards to."""

    def __init__(self, url: str) -> None:
        parts = urlsplit((url or "").strip())
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"not an http or https address: {url!r}")
        self.scheme = parts.scheme
        self.host = parts.hostname
        self.port = parts.port or (443 if parts.scheme == "https" else 80)
        self.path = parts.path.rstrip("/")
        self.query = parts.query
        self.auth = ""
        if parts.username:
            pair = f"{unquote(parts.username)}:{unquote(parts.password or '')}"
            self.auth = "Basic " + base64.b64encode(pair.encode()).decode()

    def origin(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{self.scheme}://{host}:{self.port}"

    def connect(self, timeout: float = READ_SECONDS) -> http.client.HTTPConnection:
        if self.scheme == "https":
            connection = http.client.HTTPSConnection(
                self.host, self.port, timeout=min(CONNECT_SECONDS, timeout), context=_tls()
            )
        else:
            connection = http.client.HTTPConnection(self.host, self.port, timeout=min(CONNECT_SECONDS, timeout))
        connection.connect()
        connection.sock.settimeout(timeout)
        return connection


_tls_context = None


def _tls() -> ssl.SSLContext:
    global _tls_context
    if _tls_context is None:
        _tls_context = ssl.create_default_context()
    return _tls_context


def split_base(path: str) -> tuple[str, str]:
    """Split a saved base path into (server root, API root).

    NOMAD adds /v1 to every OpenAI-style call. A saved address that already
    ends in /v1 is the API root, so that /v1 is used once.
    """
    path = path.rstrip("/")
    if path == "/v1" or path.endswith("/v1"):
        return path[:-3], path
    return path, path + "/v1"


def join_path(root: str, api: str, path: str) -> str:
    """Map a path NOMAD asked for onto the remote server's layout."""
    if path == "/v1" or path.startswith("/v1/"):
        return (api + path[3:]) or "/"
    return (root + path) or "/"


# ---------------------------------------------------------------- model lists


def advertised_name(model: str) -> str:
    """The name NOMAD is shown. NOMAD only searches with a nomic-embed-text name."""
    return model if NOMAD_MODEL_MARK in model.lower() else DEFAULT_MODEL


def is_embed_model(name, model: str) -> bool:
    if not isinstance(name, str) or not name:
        return False
    low = name.lower()
    return low == model.lower() or NOMAD_MODEL_MARK in low


def _words(value) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {item.strip().lower() for item in value if isinstance(item, str)}


_IMAGE_WORDS = {"image", "images", "vision", "image_url"}
_IMAGE_CAPS = {"vision", "image", "images", "image_input", "image-input", "image_to_text"}
_IMAGE_FLAGS = (
    "vision",
    "supports_vision",
    "supportsVision",
    "supports_images",
    "supports_image_input",
    "supports_image_in",
    "image_input",
)


def _flag(holder: dict, names) -> bool | None:
    for name in names:
        value = holder.get(name)
        if isinstance(value, bool):
            return value
        if isinstance(value, dict) and isinstance(value.get("supported"), bool):
            return value["supported"]
    return None


def reads_images(entry: dict) -> bool | None:
    """What the server itself says about image input. None when it says nothing.

    Nothing is guessed from the model's name.
    """
    architecture = entry.get("architecture") if isinstance(entry.get("architecture"), dict) else {}
    modalities = entry.get("modalities")
    caps = entry.get("capabilities")

    outputs = _words(architecture.get("output_modalities")) | _words(entry.get("output_modalities"))
    if isinstance(modalities, dict):
        outputs |= _words(modalities.get("output"))
    if outputs and "text" not in outputs:
        # An image maker or an embedder is not a chat model.
        return False
    kind = entry.get("type")
    kind = kind.lower() if isinstance(kind, str) else ""
    if kind in ("embedding", "embeddings", "image", "decision"):
        return False
    if kind == "vlm":
        return True

    answers: list[bool] = []
    lists = [
        architecture.get("input_modalities"),
        entry.get("input_modalities"),
        entry.get("supported_input_modalities"),
        entry.get("input"),
    ]
    if isinstance(modalities, list):
        lists.append(modalities)
    elif isinstance(modalities, dict):
        lists += [modalities.get("input"), modalities.get("input_modalities")]
        flag = _flag(modalities, ("vision", "image"))
        if flag is not None:
            answers.append(flag)
    for value in lists:
        found = _words(value)
        if found & _IMAGE_WORDS:
            answers.append(True)
        elif "text" in found:
            answers.append(False)

    legacy = architecture.get("modality")
    if isinstance(legacy, str) and "->" in legacy:
        given, _, made = legacy.lower().partition("->")
        if "text" not in made.split("+"):
            return False
        answers.append(bool(set(given.split("+")) & _IMAGE_WORDS))

    if isinstance(caps, list) and _words(caps) & _IMAGE_CAPS:
        answers.append(True)
    elif isinstance(caps, dict):
        flag = _flag(caps, ("vision", "image", "image_input", "supports_vision"))
        if flag is not None:
            answers.append(flag)
    flag = _flag(entry, _IMAGE_FLAGS)
    if flag is not None:
        answers.append(flag)
    if not answers:
        return None
    return any(answers)


def mark_images(entry: dict) -> bool:
    """Add "vision" to the list NOMAD reads. Other entries in that list stay.

    "thinking" is never added, so how the model reasons is left as it was.
    """
    caps = entry.get("capabilities")
    if not isinstance(caps, list) or not all(isinstance(item, str) for item in caps):
        caps = []
    if "vision" in caps:
        return False
    entry["capabilities"] = [*caps, "vision"]
    return True


def native_list_images(payload) -> dict[str, bool] | None:
    """Image support from LM Studio's own model list, keyed by model id."""
    if not isinstance(payload, dict):
        return None
    found: dict[str, bool] = {}
    rows = payload.get("models")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("key"), str):
                continue
            caps = row.get("capabilities")
            answer = caps.get("vision") if isinstance(caps, dict) else None
            if not isinstance(answer, bool):
                continue
            names = [row["key"]]
            for loaded in row.get("loaded_instances") or []:
                if isinstance(loaded, dict) and isinstance(loaded.get("id"), str):
                    names.append(loaded["id"])
            names += [name for name in row.get("variants") or [] if isinstance(name, str)]
            for name in names:
                found[name] = answer
        return found or None
    rows = payload.get("data")
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("id"), str) and row.get("type") in ("vlm", "llm"):
                found[row["id"]] = row["type"] == "vlm"
        return found or None
    return None


def rewrite_models(body: bytes, model: str, lookup=None) -> bytes:
    """Rewrite an OpenAI-style model list. Any other body is returned as it was."""
    payload = _json(body)
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return body
    unknown = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or is_embed_model(row["id"], model):
            continue
        answer = reads_images(row)
        if answer:
            mark_images(row)
        elif answer is None and "embed" not in row["id"].lower():
            unknown.append(row)
    if unknown and lookup is not None:
        known = lookup() or {}
        for row in unknown:
            if known.get(row["id"]):
                mark_images(row)
    name = advertised_name(model)
    if not any(isinstance(row, dict) and row.get("id") == name for row in rows):
        rows.append({"id": name, "object": "model", "created": 0, "owned_by": "ollama"})
    return _dump(payload)


def rewrite_tags(body: bytes, model: str, local_row=None) -> bytes:
    """Add the embedding model to an Ollama-style list. Other bodies stay."""
    payload = _json(body)
    rows = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return body
    name = advertised_name(model)
    if any(isinstance(row, dict) and row.get("name") == name for row in rows):
        return body
    row = dict(local_row() or {}) if local_row is not None else {}
    row.setdefault("size", 0)
    row.setdefault("details", {})
    row["name"] = name
    row["model"] = name
    rows.append(row)
    return _dump(payload)


# ---------------------------------------------------------------- forwarding


class Unreachable(OSError):
    pass


class Router:
    def __init__(self, upstream: str, embedder: str, model: str = DEFAULT_MODEL) -> None:
        self.upstream = Target(upstream)
        self.embedder = Target(embedder)
        self.model = model or DEFAULT_MODEL
        self.root, self.api = split_base(self.upstream.path)
        # A base such as /v1beta/openai may already be the API root.
        self._layout_known = not self.upstream.path or self.root != self.upstream.path
        self._layout_retry = 0.0
        self._lock = threading.Lock()
        self._probe: dict[str, bool] = {}
        self._probe_until = 0.0
        self._local_row: dict | None = None

    # -- low level

    def _open(self, target: Target, method: str, path: str, body: bytes, headers: dict, timeout=READ_SECONDS, watch=None):
        """Send one request and follow a few redirects. Returns (connection, response)."""
        headers = dict(headers)
        if target.auth:
            headers["authorization"] = target.auth
        for _hop in range(4):
            try:
                connection = target.connect(timeout)
            except (OSError, http.client.HTTPException) as exc:
                raise Unreachable(str(exc)) from exc
            if watch is not None:
                watch.attach(connection.sock)
            try:
                connection.request(method, path, body=body if body or method in ("POST", "PUT") else None, headers=headers)
                response = connection.getresponse()
            except (OSError, http.client.HTTPException, ValueError) as exc:
                connection.close()
                raise Unreachable(str(exc)) from exc
            location = response.getheader("Location")
            if response.status not in (301, 302, 303, 307, 308) or not location:
                return connection, response
            following = urlsplit(urljoin(target.origin() + path, location))
            if following.scheme not in ("http", "https") or not following.hostname:
                return connection, response
            connection.close()
            moved = Target(f"{following.scheme}://{following.netloc}")
            if (moved.scheme, moved.host, moved.port) != (target.scheme, target.host, target.port):
                headers.pop("authorization", None)
                headers.pop("cookie", None)
            target = moved
            path = (following.path or "/") + (f"?{following.query}" if following.query else "")
            if response.status == 303 or (response.status in (301, 302) and method == "POST"):
                method, body = "GET", b""
                headers.pop("content-type", None)
        raise Unreachable("too many redirects")

    def _fetch(self, target: Target, method: str, path: str, body: bytes = b"", headers=None, timeout=10.0):
        sent = {"accept": "application/json", "accept-encoding": "identity"}
        if body:
            sent["content-type"] = "application/json"
        sent.update(headers or {})
        connection, response = self._open(target, method, path, body, sent, timeout)
        try:
            return response.status, response.read(MAX_LIST)
        except (OSError, http.client.HTTPException) as exc:
            raise Unreachable(str(exc)) from exc
        finally:
            connection.close()

    # -- layout

    def _with_query(self, path: str, query: str = "") -> str:
        joined = "&".join(part for part in (self.upstream.query, query) if part)
        return f"{path}?{joined}" if joined else path

    def _settle_layout(self, headers: dict) -> None:
        if self._layout_known or time.monotonic() < self._layout_retry:
            return
        with self._lock:
            if self._layout_known or time.monotonic() < self._layout_retry:
                return
            base = self.upstream.path
            status, body = self._fetch(self.upstream, "GET", self._with_query(base + "/v1/models"), headers=headers)
            if status == 200 and _is_model_list(body):
                self._layout_known = True
                return
            status, body = self._fetch(self.upstream, "GET", self._with_query(base + "/models"), headers=headers)
            if status == 200 and _is_model_list(body):
                self.api = base
                self._layout_known = True
            self._layout_retry = time.monotonic() + 10

    def upstream_path(self, path: str, query: str = "", headers: dict | None = None) -> str:
        self._settle_layout(headers or {})
        return self._with_query(join_path(self.root, self.api, path), query)

    # -- extra lookups

    def lookup_images(self, headers: dict) -> dict[str, bool]:
        """Ask servers that keep image support in a list of their own."""
        now = time.monotonic()
        if now < self._probe_until:
            return self._probe
        found = None
        deadline = now + 1.5
        for path in ("/api/v1/models", "/api/v0/models"):
            left = deadline - time.monotonic()
            if left <= 0.1:
                break
            try:
                status, body = self._fetch(
                    self.upstream, "GET", self._with_query(self.root + path), headers=headers,
                    timeout=min(PROBE_SECONDS, left),
                )
            except Unreachable:
                break
            if status == 200:
                found = native_list_images(_json(body))
                if found:
                    break
        self._probe = found or {}
        self._probe_until = time.monotonic() + (PROBE_KEEP if found else PROBE_MISS_KEEP)
        return self._probe

    def local_row(self) -> dict:
        if self._local_row is None:
            try:
                status, body = self._fetch(self.embedder, "GET", "/api/tags", timeout=2.0)
            except Unreachable:
                return {}
            payload = _json(body) if status == 200 else None
            rows = payload.get("models") if isinstance(payload, dict) else None
            for row in rows if isinstance(rows, list) else []:
                if isinstance(row, dict) and self.model in (row.get("name"), row.get("model")):
                    self._local_row = row
                    break
        return self._local_row or {}

    # -- choice

    def choose(self, method: str, path: str, body: bytes) -> tuple[str, bytes]:
        """Pick "embed", "refuse", or "chat" for one request, with the body to send."""
        if path in EMBED_PATHS and method == "POST":
            payload = _json(body)
            if not isinstance(payload, dict):
                return "embed", body
            name = payload.get("model")
            if name and not is_embed_model(name, self.model):
                return "chat", body
            if name != self.model:
                payload["model"] = self.model
                body = _dump(payload)
            return "embed", body
        if path in MODEL_PATHS or path == "/api/delete":
            payload = _json(body) if body else None
            if isinstance(payload, dict):
                key = "model" if payload.get("model") else "name"
                if is_embed_model(payload.get(key), self.model):
                    if path == "/api/delete":
                        return "refuse", body
                    if payload[key] != self.model:
                        payload[key] = self.model
                        body = _dump(payload)
                    return "embed", body
        return "chat", body

    def check(self) -> dict:
        """Walk the same steps NOMAD takes before a library search."""
        name = advertised_name(self.model)
        headers = {"authorization": "Bearer ollama", "accept": "application/json"}
        try:
            status, body = self._fetch(self.upstream, "GET", self.upstream_path("/api/tags", "", headers), headers=headers, timeout=5)
            tags = _json(rewrite_tags(body, self.model)) if status == 200 else None
            native = isinstance(tags, dict) and isinstance(tags.get("models"), list)
            status, body = self._fetch(self.upstream, "GET", self.upstream_path("/v1/models", "", headers), headers=headers)
        except Unreachable as exc:
            return {"ok": False, "stage": "chat", "detail": str(exc)}
        listed = _json(rewrite_models(body, self.model)) if status == 200 else None
        if not (isinstance(listed, dict) and isinstance(listed.get("data"), list)):
            return {"ok": False, "stage": "chat", "status": status, "detail": f"HTTP {status}"}
        names = [row.get("name") for row in tags["models"] if isinstance(row, dict)] if native else [
            row.get("id") for row in listed["data"] if isinstance(row, dict)
        ]
        if name not in names:
            return {"ok": False, "stage": "chat", "detail": "the model list could not be read"}
        path = "/api/embed" if native else "/v1/embeddings"
        request = {"model": name, "input": ["search_query: water"], "truncate": True}
        if not native:
            request["encoding_format"] = "float"
        _, sent = self.choose("POST", path, _dump(request))
        try:
            status, body = self._fetch(self.embedder, "POST", path, sent, timeout=90)
        except Unreachable as exc:
            return {"ok": False, "stage": "embed", "detail": str(exc)}
        payload = _json(body)
        try:
            vector = payload["embeddings"][0] if native else payload["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError):
            vector = None
        if status != 200 or not isinstance(vector, list) or not vector:
            return {"ok": False, "stage": "embed", "status": status, "detail": body[:200].decode("utf-8", "replace")}
        return {"ok": True, "native": native, "models": len(names) - 1, "vector": vector}


def _is_model_list(body: bytes) -> bool:
    payload = _json(body)
    return isinstance(payload, dict) and isinstance(payload.get("data"), list)


class _Watch:
    """Close the upstream call when NOMAD gives up, so the model stops working."""

    def __init__(self, client: socket.socket) -> None:
        self.client = client
        self.sock = None
        self.done = threading.Event()
        self.gone = False

    def attach(self, sock) -> None:
        self.sock = sock

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self.done.set()

    def _run(self) -> None:
        poller = select.poll()
        poller.register(self.client, select.POLLIN | select.POLLRDHUP)
        while not self.done.is_set():
            try:
                events = poller.poll(500)
            except (OSError, ValueError):
                return
            if self.done.is_set():
                return
            if not events:
                continue
            flags = events[0][1]
            if not flags & (select.POLLRDHUP | select.POLLHUP | select.POLLERR):
                return
            self.gone = True
            sock = self.sock
            if sock is not None:
                try:
                    socket.socket.shutdown(sock, socket.SHUT_RDWR)
                except OSError:
                    pass
            return


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "nomad-turbo"
    sys_version = ""
    disable_nagle_algorithm = True
    timeout = 300

    def log_message(self, fmt, *args) -> None:
        pass

    def do_GET(self):  # noqa: N802
        self._handle()

    do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = do_GET

    # -- replies

    def _reply(self, status: int, payload) -> None:
        body = _dump(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _body(self) -> bytes:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            parts, total = [], 0
            while True:
                size = int(self.rfile.readline(1024).split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline(8192).strip():
                        pass
                    return b"".join(parts)
                total += size
                if size < 0 or total > MAX_BODY:
                    raise ValueError("body too large")
                parts.append(self.rfile.read(size))
                self.rfile.readline(8)
        size = int(self.headers.get("Content-Length") or 0)
        if size < 0 or size > MAX_BODY:
            raise ValueError("body too large")
        return self.rfile.read(size) if size else b""

    def _handle(self) -> None:
        router: Router = self.server.router
        if not self.path.startswith("/"):
            self.close_connection = True
            self._reply(400, {"error": "bad path"})
            return
        path, _, query = self.path.partition("?")
        try:
            body = self._body()
        except (ValueError, OSError):
            self.close_connection = True
            return
        if path == HEALTH_PATH:
            self._reply(200, {"ok": True, "model": router.model})
            return
        if path == CHECK_PATH:
            self._reply(200, router.check())
            return

        headers = {
            key.lower(): value for key, value in self.headers.items() if key.lower() not in HOP_BY_HOP
        }
        headers["accept-encoding"] = "identity"
        clean = path.rstrip("/") or "/"
        kind, body = router.choose(self.command, clean, body)
        if kind == "refuse":
            self._reply(403, {"error": "The local search model is not deleted through this route."})
            return
        listing = self.command == "GET" and clean in LIST_PATHS
        probe_headers = {key: value for key, value in headers.items() if key in ("authorization", "x-api-key", "user-agent")}
        if listing:
            for key in ("if-none-match", "if-modified-since", "range"):
                headers.pop(key, None)

        watch = _Watch(self.connection)
        watch.start()
        connection = None
        try:
            try:
                if kind == "embed":
                    target, sent_path = router.embedder, self.path
                else:
                    target, sent_path = router.upstream, router.upstream_path(path, query, probe_headers)
                connection, response = router._open(target, self.command, sent_path, body, headers, watch=watch)
                whole = response.read(MAX_LIST + 1) if listing else None
            except (OSError, http.client.HTTPException) as exc:
                if watch.gone:
                    self.close_connection = True
                    return
                log(f"{self.command} {path} -> {kind} failed: {exc}")
                if clean == "/api/tags":
                    # A dropped connection leaves NOMAD's guess about the
                    # server type open. An error status would settle it wrong.
                    self.close_connection = True
                    return
                where = "The local search model" if kind == "embed" else "The remote AI server"
                self._reply(502, {"error": f"{where} is not reachable."})
                return
            try:
                if whole is not None:
                    self._send_list(router, clean, response, whole, probe_headers)
                else:
                    self._stream(response, whole)
            except (OSError, http.client.HTTPException):
                self.close_connection = True
        finally:
            watch.stop()
            if connection is not None:
                connection.close()

    def _head(self, response, drop=()) -> None:
        self.send_response_only(response.status, response.reason)
        for key, value in response.getheaders():
            low = key.lower()
            if low in HOP_BY_HOP or low in drop:
                continue
            self.send_header(key, value)

    def _send_list(self, router: Router, clean: str, response, body: bytes, probe_headers: dict) -> None:
        out = body
        if response.status == 200 and len(body) <= MAX_LIST and not response.getheader("Content-Encoding"):
            if clean == "/v1/models":
                out = rewrite_models(body, router.model, lambda: router.lookup_images(probe_headers))
            else:
                out = rewrite_tags(body, router.model, router.local_row)
        self._head(response, drop=("etag", "last-modified") if out is not body else ())
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def _stream(self, response, _unused=None) -> None:
        self._head(response)
        if self.command == "HEAD" or response.status in (204, 304) or response.status < 200:
            length = response.getheader("Content-Length")
            if length and self.command == "HEAD":
                self.send_header("Content-Length", length)
            self.end_headers()
            return
        length = response.getheader("Content-Length")
        chunked = False
        if length is not None and not response.chunked:
            self.send_header("Content-Length", length)
        elif self.request_version == "HTTP/1.1":
            chunked = True
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.close_connection = True
            self.send_header("Connection", "close")
        self.end_headers()
        while True:
            piece = response.read1(65536)
            if not piece:
                break
            self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece) if chunked else piece)
        if response.length:
            # The upstream stopped early. Dropping the connection shows that.
            self.close_connection = True
            return
        if chunked:
            self.wfile.write(b"0\r\n\r\n")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, address, router: Router) -> None:
        self.router = router
        super().__init__(address, Handler)

    def handle_error(self, request, client_address) -> None:
        error = sys.exc_info()[1]
        if not isinstance(error, (ConnectionError, TimeoutError)):
            log(f"request failed: {error!r}")


def self_call(port: int, path: str, timeout: float) -> dict:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", path)
        return json.loads(connection.getresponse().read())
    finally:
        connection.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", nargs="?", default="serve", choices=("serve", "health", "check"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("ROUTER_PORT", "8080")))
    args = parser.parse_args(argv)
    if args.action != "serve":
        path = HEALTH_PATH if args.action == "health" else CHECK_PATH
        try:
            print(json.dumps(self_call(args.port, path, 5 if args.action == "health" else 150)))
        except (OSError, ValueError, http.client.HTTPException) as exc:
            print(json.dumps({"ok": False, "stage": "router", "detail": str(exc)}))
            return 1
        return 0
    router = Router(
        os.environ["ROUTER_UPSTREAM"],
        os.environ["ROUTER_EMBEDDER"],
        os.environ.get("ROUTER_MODEL", DEFAULT_MODEL),
    )
    server = Server(("0.0.0.0", args.port), router)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    log(f"listening on {args.port}; chat -> {router.upstream.origin()}{router.upstream.path}; search -> {router.embedder.origin()}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
