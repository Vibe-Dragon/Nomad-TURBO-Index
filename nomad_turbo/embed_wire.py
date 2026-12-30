"""Compact transport between the embed server and Qdrant.

Vectors travel as packed 32-bit floats. A list of Python floats takes about
eight times that memory, and parsing one from JSON costs far more. The
numbers are the ones the embed server computed. They are written for Qdrant
with seven significant digits, which is finer than the server's own noise
between two batch shapes.
"""

from __future__ import annotations

import array
import base64
import http.client
import io
import json
import math
import sys
import threading
import urllib.error
import urllib.parse

from nomad_turbo.runtime import RuntimeError_, collect_embeddings

# One HTTP answer. Requests here are short, so this only catches a dead server.
WIRE_TIMEOUT = 180.0

_local = threading.local()
# Servers that refused base64. They are asked for plain JSON from then on.
_plain_only: set[str] = set()
_formats: dict[int, str] = {}


class PackedVector:
    """One vector held as little-endian 32-bit floats."""

    __slots__ = ("raw",)

    def __init__(self, raw: bytes) -> None:
        self.raw = raw

    def __len__(self) -> int:
        return len(self.raw) // 4

    def __bool__(self) -> bool:
        return bool(self.raw)

    def values(self) -> array.array:
        out = array.array("f")
        out.frombytes(self.raw)
        if sys.byteorder != "little":
            out.byteswap()
        return out

    def tolist(self) -> list[float]:
        return self.values().tolist()

    def json_text(self) -> str:
        values = self.values()
        count = len(values)
        shape = _formats.get(count)
        if shape is None:
            shape = "[" + ",".join(["%.7g"] * count) + "]"
            _formats[count] = shape
        text = shape % tuple(values)
        if "n" in text or "i" in text:
            # nan or inf. JSON has no such number, so refuse it here.
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError_("embedder returned a vector that is not finite")
        return text


def pack(values) -> PackedVector:
    out = array.array("f", values)
    if sys.byteorder != "little":
        out.byteswap()
    return PackedVector(out.tobytes())


def _connection(base_url: str, timeout: float) -> http.client.HTTPConnection:
    held = getattr(_local, "held", None)
    if held is not None and held[0] == base_url:
        conn = held[1]
        conn.timeout = timeout
        if conn.sock is not None:
            conn.sock.settimeout(timeout)
        return conn
    drop_connection()
    parts = urllib.parse.urlsplit(base_url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout)
    _local.held = (base_url, conn)
    return conn


def drop_connection() -> None:
    held = getattr(_local, "held", None)
    _local.held = None
    if held is not None:
        try:
            held[1].close()
        except Exception:
            pass


def _send(base_url: str, body: bytes, timeout: float) -> bytes:
    """POST on a kept connection. A connection the server closed while idle is reopened once."""
    for attempt in range(2):
        reused = getattr(_local, "held", None) is not None
        conn = _connection(base_url, timeout)
        try:
            conn.request("POST", "/v1/embeddings", body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
        except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            drop_connection()
            if reused and attempt == 0:
                continue
            raise
        except http.client.HTTPException as exc:
            drop_connection()
            raise OSError(f"connection failed: {exc}") from exc
        except BaseException:
            drop_connection()
            raise
        if response.will_close:
            drop_connection()
        if response.status != 200:
            if response.status == 500 and b"too large to process" in data:
                # Older servers report an oversized input this way. It is
                # one input to cut, the same as a 400.
                raise urllib.error.HTTPError(base_url, 400, response.reason, response.headers, io.BytesIO(data))
            raise urllib.error.HTTPError(base_url, response.status, response.reason, response.headers, io.BytesIO(data))
        return data
    raise OSError("connection failed")


def decode(body: dict, expected: int) -> list[PackedVector]:
    data = body.get("data") or []
    if len(data) != expected:
        raise RuntimeError_(f"embedder returned {len(data)} vectors for {expected} texts")
    out: list = [None] * expected
    for position, item in enumerate(data):
        index = int(item.get("index", position) or 0)
        if not 0 <= index < expected or out[index] is not None:
            raise RuntimeError_(f"embedder returned misnumbered vectors for {expected} texts")
        value = item.get("embedding")
        if isinstance(value, str):
            raw = base64.b64decode(value)
            if not raw or len(raw) % 4:
                raise RuntimeError_(f"embedder returned broken vectors for {expected} texts")
            out[index] = PackedVector(raw)
        elif value:
            out[index] = pack(value)
        else:
            raise RuntimeError_(f"embedder returned empty vectors for {expected} texts")
    return out


def post_packed(base_url: str, texts: list[str], timeout: float = WIRE_TIMEOUT) -> list[PackedVector]:
    request: dict = {"input": texts}
    compact = base_url not in _plain_only
    if compact:
        request["encoding_format"] = "base64"
    try:
        data = _send(base_url, json.dumps(request).encode(), timeout)
    except urllib.error.HTTPError as exc:
        if not compact or exc.code not in (400, 422, 501):
            raise
        detail = exc.read()
        if b"encoding" not in detail.lower() and b"base64" not in detail.lower():
            raise urllib.error.HTTPError(base_url, exc.code, exc.msg, exc.hdrs, io.BytesIO(detail)) from None
        _plain_only.add(base_url)
        data = _send(base_url, json.dumps({"input": texts}).encode(), timeout)
    return decode(json.loads(data), len(texts))


def embed_packed(base_url: str, texts: list[str], timeout: float = WIRE_TIMEOUT) -> list[PackedVector]:
    """One packed vector per text, in the order given.

    A refused input raises ChunkRejected and a silent one ChunkTimedOut, the
    same way the plain embed call does.
    """
    return collect_embeddings(lambda batch: post_packed(base_url, batch, timeout), texts)


def points_body(points: list[dict]) -> bytes:
    """The Qdrant upsert body. Packed vectors skip the general JSON encoder."""
    parts = []
    dumps = json.dumps
    for point in points:
        vector = point["vector"]
        text = vector.json_text() if hasattr(vector, "json_text") else dumps(vector)
        parts.append(
            '{"id":' + dumps(point["id"]) + ',"vector":' + text + ',"payload":' + dumps(point["payload"]) + "}"
        )
    return ('{"points":[' + ",".join(parts) + "]}").encode()
