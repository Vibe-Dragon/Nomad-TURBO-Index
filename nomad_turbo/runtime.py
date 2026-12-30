"""Docker, Redis, and the embed server. Only containers this tool created are stopped.

Stock NOMAD embeds inside the admin container. Turbo starts its own
llama-server (`nomad-turbo-embed`) from the same Ollama image and does not
patch the admin container. Worker scripts live beside this package so a
system install and a source checkout both find them.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import struct
import subprocess
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path

from nomad_turbo.discover import Install, state_dir
from nomad_turbo.passes import normalize_ocr_quality
from nomad_turbo.progress import ocr_status_level

REPO = Path(__file__).resolve().parent.parent
QUEUECTL = REPO / "worker" / "queuectl.mjs"
EXTRACT = REPO / "worker" / "extract.mjs"
ZIM_ORDER = REPO / "worker" / "zim-order.mjs"
OCR = REPO / "worker" / "ocr.mjs"
ZIM_EXTRA = REPO / "worker" / "zim-extra.mjs"
TESSDATA = REPO / "worker" / "tessdata"
OCR_NAME = "nomad-turbo-ocr"
GS_SHIM = REPO / "worker" / "gs-shim"
WORDS = REPO / "worker" / "words.txt"
# The image PATH, with the shim directory first so `gs` is the wrapper.
OCR_PATH = "/opt/nomad-gs:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


class RuntimeError_(RuntimeError):
    pass


log = logging.getLogger("nomad_turbo")


def redis_int(install: Install, key: str) -> int:
    try:
        out = subprocess.check_output(
            ["docker", "exec", install.redis_container, "redis-cli", "LLEN", key],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError_(f"redis LLEN {key} failed") from exc
    return int(out.strip() or "0")


def active_embeds(install: Install) -> int:
    return redis_int(install, f"bull:{install.queue}:active")


def queue_is_paused(install: Install) -> bool:
    """True when BullMQ has the file-embeddings queue paused."""
    try:
        out = subprocess.check_output(
            [
                "docker",
                "exec",
                install.redis_container,
                "redis-cli",
                "HGET",
                f"bull:{install.queue}:meta",
                "paused",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError_(f"redis HGET bull:{install.queue}:meta paused failed") from exc
    return out.strip() == "1"


def queuectl(install: Install, *args: str, stdin: str = "") -> str:
    command = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--network",
        install.network,
        "--pull",
        "never",
        "-e",
        f"REDIS_HOST={install.redis_host}",
        "-e",
        f"REDIS_PORT={install.redis_port}",
        "-e",
        f"QUEUE_NAME={install.queue}",
        "-v",
        f"{QUEUECTL}:/app/nomad-turbo-queuectl.mjs:ro",
        "-w",
        "/app",
        "--entrypoint",
        "node",
        install.admin_image,
        "/app/nomad-turbo-queuectl.mjs",
        *args,
    ]
    try:
        result = subprocess.run(command, input=stdin, text=True, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip().splitlines()
        raise RuntimeError_("queue control failed: " + (detail[-1] if detail else "unknown")) from exc
    return result.stdout


def list_jobs(install: Install) -> list[dict]:
    return json.loads(queuectl(install, "jobs") or "[]")


def gpu_rows() -> list[tuple[int, int, int]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        rows.append((int(parts[0]), int(float(parts[1])), int(float(parts[2]))))
    return rows


def _container_present(name: str) -> bool:
    result = subprocess.run(
        ["docker", "inspect", "-f", "{{.Id}}", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def _remove_ours(name: str) -> None:
    """Remove one of our containers and wait until the name is free.

    A forced remove can outlive the client that asked for it. Starting a
    replacement while that name is still taken makes `docker run` print its
    help text and leave no server.
    """
    if not name.startswith("nomad-turbo-"):
        raise RuntimeError_(f"refusing to remove {name}")
    deadline = time.monotonic() + 60
    while _container_present(name):
        try:
            subprocess.run(
                ["docker", "rm", "-f", name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=20,
            )
        except subprocess.TimeoutExpired:
            log.warning("timed out removing %s", name)
        if not _container_present(name):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError_(f"could not remove {name}")
        time.sleep(1)


def release_extract(proc: subprocess.Popen) -> None:
    """Kill the attached `docker run` before `docker rm`.

    `docker rm -f` waits for that client to disconnect, and the client waits
    for the remove to finish. Handoff has to be able to move on.

    Kill before closing the pipes. A reader thread blocked in readline holds
    the pipe lock, so close() waits until that read returns. A document OCR
    writes nothing to stdout until the whole file is done, and that close
    then waits for the rest of the file. Stop never reaches the kill.
    """
    if proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            log.warning("extract client did not exit yet")
    for stream in (proc.stdout, proc.stderr):
        if stream is None:
            continue
        try:
            stream.close()
        except Exception:
            pass
    stop_named(["nomad-turbo-extract"])


def model_blob_from_manifest(data: dict) -> str:
    """Container path of the GGUF blob named by an Ollama manifest."""
    for layer in data.get("layers") or []:
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            digest = str(layer["digest"]).replace(":", "-", 1)
            return f"/root/.ollama/models/blobs/{digest}"
    raise RuntimeError_("ollama manifest has no model layer")


def embed_model_path(install: Install) -> str:
    name, sep, tag = install.embed_model.partition(":")
    if not sep:
        tag = "latest"
    manifest = Path(install.models_dir) / "manifests" / "registry.ollama.ai" / "library" / name / tag
    try:
        data = json.loads(manifest.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError_(f"could not read the embed model manifest {manifest}") from exc
    return model_blob_from_manifest(data)


def start_embedder(
    install: Install,
    index: int,
    use_gpu: bool,
    gpu_index: int | None,
    sequences: int = 1,
    shape: tuple[int, int] | None = None,
    cache: str = "",
) -> tuple[str, str]:
    """One llama-server. The model is loaded once.

    `shape` is (slots, batch tokens) chosen by the server plan. `cache` names
    a Docker volume that keeps compiled GPU kernels between starts.

    Sequences are slots in that server. Each keeps a 2048-token context, and
    the total context grows with the slot count. Callers send many chunks
    per request.
    """
    del index  # one server, whatever the pool asks for
    from nomad_turbo.slots import embed_server_shape

    slot_count, total_ctx = embed_server_shape(sequences)
    batch_tokens = 8192
    if shape is not None:
        from nomad_turbo.slots import SEQUENCE_CONTEXT

        slot_count = max(1, int(shape[0]))
        total_ctx = slot_count * SEQUENCE_CONTEXT
        batch_tokens = max(SEQUENCE_CONTEXT, int(shape[1]))
    name = "nomad-turbo-embed"
    _remove_ours(name)
    command = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--label",
        "nomad-turbo=embed",
        "--network",
        install.network,
        "--pull",
        "never",
        "--restart",
        "no",
        "-p",
        "127.0.0.1::11434",
        "-v",
        f"{install.models_dir}:/root/.ollama/models:ro",
    ]
    if use_gpu and gpu_index is not None:
        command += [
            "--gpus",
            f"device={gpu_index}",
            "-e",
            "LD_LIBRARY_PATH=/usr/lib/ollama:/usr/lib/ollama/cuda_v13:/usr/lib/ollama/mlx_cuda_v13",
            "-e",
            "GGML_BACKEND_PATH=/usr/lib/ollama/cuda_v13/libggml-cuda.so",
            "-e",
            "CUDA_VISIBLE_DEVICES=0",
        ]
        if cache:
            # The driver compiles kernels on first use. Keeping them makes
            # the next start, and the first requests, much quicker.
            command += [
                "-v",
                f"{cache}:/cuda-cache",
                "-e",
                "CUDA_CACHE_PATH=/cuda-cache",
                "-e",
                "CUDA_CACHE_MAXSIZE=536870912",
            ]
    command += [
        "--entrypoint",
        "/usr/lib/ollama/llama-server",
        install.ollama_image,
        "--model",
        embed_model_path(install),
        "--host",
        "0.0.0.0",
        "--port",
        "11434",
        "--no-webui",
        "--offline",
        "--embedding",
        "--flash-attn",
        "on",
        "-ngl",
        "999" if use_gpu and gpu_index is not None else "0",
        "-c",
        str(total_ctx),
        "-np",
        str(slot_count),
        "-b",
        str(batch_tokens),
        "-ub",
        str(batch_tokens),
    ]
    if use_gpu and gpu_index is not None:
        # Matmul stays on the card. The extra CPU threads only spin between
        # kernels, and the launch thread waits on that barrier.
        command += ["-t", "1", "-tb", "1"]
    command += [
        "--context-shift",
        "--keep",
        "4",
        # Wait for the card by polling instead of sleeping. A sleep between
        # forwards shows up as a lower one-second utilization. The slot count
        # and the batch stay put.
        "--poll",
        "100",
    ]
    last_detail = name
    started = False
    for _attempt in range(3):
        _remove_ours(name)
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            started = True
            break
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip().splitlines()
            last_detail = " | ".join(detail[-4:]) if detail else name
            log.warning("embed container start failed: %s", last_detail)
            time.sleep(1)
    if not started:
        raise RuntimeError_("could not start an embed container: " + last_detail)
    mapping = subprocess.check_output(["docker", "port", name, "11434/tcp"], text=True).strip().splitlines()
    if not mapping:
        raise RuntimeError_(f"{name} did not publish a port")
    port = mapping[0].rsplit(":", 1)[-1]
    return f"http://127.0.0.1:{port}", name


def stop_named(names: list[str]) -> None:
    for name in names:
        _remove_ours(name)


def stop_ours() -> None:
    """Remove every container this tool created, including ones left by an old run."""
    try:
        out = subprocess.check_output(
            ["docker", "ps", "-a", "--filter", "label=nomad-turbo", "--format", "{{.Names}}"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return
    names = [name.strip() for name in out.splitlines() if name.strip().startswith("nomad-turbo-")]
    stop_named(names)


class ChunkRejected(RuntimeError_):
    """One input in a batch was rejected. index is into that batch."""

    def __init__(self, index: int, detail: str):
        super().__init__(detail)
        self.index = int(index)
        self.detail = detail


class ChunkTimedOut(ChunkRejected):
    """One input did not come back. The rest of the file can continue."""


class WorkloadEmbedStalled(RuntimeError_):
    """The workload child never returned this embed call.

    The parent raises this when its own deadline passes. A ChunkTimedOut is
    the child reporting its HTTP timeout, and that path leaves the workload
    and the embed server running. This one asks the caller to replace both.
    """

    def __init__(self, index: int, detail: str):
        super().__init__(detail)
        self.index = int(index)
        self.detail = detail


class _BatchRejected(Exception):
    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


_RETRY_HTTP = {408, 429, 500, 502, 503, 504}


def embed_call_plan(status: int | None, attempt: int, limit: int = 3) -> str:
    """split, retry, or raise. A 400 is one bad input, not a dead server."""
    if status == 400:
        return "split"
    if status not in _RETRY_HTTP and status is not None:
        return "raise"
    if attempt + 1 >= limit:
        return "raise"
    return "retry"


def http_error_detail(exc: urllib.error.HTTPError) -> str:
    raw = ""
    try:
        raw = exc.read().decode("utf-8", "replace")
    except Exception:
        raw = str(getattr(exc, "reason", "") or "")
    text = raw.strip()
    if text.startswith("{"):
        try:
            body = json.loads(text)
        except json.JSONDecodeError:
            body = None
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                text = str(err["message"])
            elif isinstance(err, str):
                text = err
    text = " ".join(text.split())
    if len(text) > 240:
        text = text[:240]
    return text or f"HTTP {exc.code}"


def vectors_from_openai(body: dict, expected: int) -> list[list[float]]:
    data = body.get("data") or []
    ordered = sorted(data, key=lambda item: int(item.get("index") or 0))
    vectors = [list(item.get("embedding") or []) for item in ordered]
    if len(vectors) != expected or any(not vector for vector in vectors):
        raise RuntimeError_(f"embedder returned {len(vectors)} vectors for {expected} texts")
    return vectors


def _post_embeddings(base_url: str, texts: list[str], timeout: float) -> dict:
    payload = json.dumps({"input": texts if len(texts) > 1 else texts[0]}).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def wait_embedder(
    base_url: str,
    model: str,
    timeout: float = 180,
    *,
    warm_through: int | None = None,
) -> None:
    del model  # llama-server is already bound to the one model
    deadline = time.time() + timeout
    last = "embedder did not become ready"
    while time.time() < deadline:
        try:
            body = _post_embeddings(base_url, ["search_document: ready"], 30)
            vectors = vectors_from_openai(body, 1)
            if vectors and vectors[0]:
                # The first forward of a token count can sit for seconds while
                # the card is idle. Later forwards of that count take a few
                # milliseconds. Pay the slow one before any stored slice.
                high = warm_through
                if high is None:
                    from nomad_turbo.slots import SEQUENCE_CONTEXT

                    high = SEQUENCE_CONTEXT
                _warm_embed_shapes(base_url, int(high))
                return
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError, RuntimeError_) as exc:
            message = str(exc)
            if message != last:
                log.info("embedder not ready yet: %s", message)
            last = message
        time.sleep(2)
    raise RuntimeError_(last)


def _post_with_retry(post, texts: list[str], attempts: int, pause) -> list[list[float]]:
    last = "embedder did not answer"
    for attempt in range(attempts):
        try:
            vectors = post(texts)
            if len(vectors) != len(texts) or any(not vector for vector in vectors):
                raise RuntimeError_(f"embedder returned {len(vectors)} vectors for {len(texts)} texts")
            return vectors
        except _BatchRejected:
            raise
        except urllib.error.HTTPError as exc:
            detail = http_error_detail(exc)
            last = f"HTTP {exc.code}: {detail}"
            plan = embed_call_plan(exc.code, attempt, attempts)
            if plan == "split":
                raise _BatchRejected(detail) from exc
            if plan == "retry":
                log.warning("embedder call failed (%s). Trying again.", last)
                pause(min(4, 2**attempt))
                continue
            raise RuntimeError_(f"embedder {last}") from exc
        except (TimeoutError, urllib.error.URLError, OSError, json.JSONDecodeError, RuntimeError_) as exc:
            last = str(getattr(exc, "reason", exc))
            if _server_gone(exc):
                raise RuntimeError_(f"embedder {last}") from exc
            if embed_call_plan(None, attempt, attempts) == "retry":
                log.warning("embedder call failed (%s). Trying again.", last)
                pause(min(4, 2**attempt))
                continue
            raise RuntimeError_(f"embedder {last}") from exc
    raise RuntimeError_(f"embedder {last}")


def _reraise_rejected(err: ChunkRejected, shift: int) -> None:
    """Keep a timeout on its own type. The index is into the call that was split."""
    kind = ChunkTimedOut if isinstance(err, ChunkTimedOut) else ChunkRejected
    raise kind(err.index + shift, err.detail) from err


def _call_unanswered(exc: BaseException) -> bool:
    """True when the embedder did not answer, rather than returning a bad vector."""
    text = str(exc).lower()
    if "vectors" in text and "returned" in text:
        return False
    return (
        "timed out" in text
        or "timeout" in text
        or "connection" in text
        or "did not answer" in text
    )


def _server_gone(exc: BaseException) -> bool:
    """The embed server is gone. Splitting the batch would only retry the miss."""
    reason = getattr(exc, "reason", None)
    blob = f"{exc} {reason or ''}".lower()
    return any(
        mark in blob
        for mark in (
            "connection refused",
            "connection reset",
            "connection aborted",
            "broken pipe",
            "remote end closed",
            "no route to host",
            "network is unreachable",
        )
    )


def collect_embeddings(post, texts: list[str], attempts: int = 3, pause=time.sleep) -> list[list[float]]:
    """One vector per text. A 400 is split until the bad input is alone.

    That input raises ChunkRejected. The caller splits or skips it and continues
    the file. A call that does not answer is split the same way. One input that
    still does not answer raises ChunkTimedOut.
    """
    if not texts:
        return []
    return _collect(post, list(texts), attempts, pause)


def _collect(post, texts: list[str], attempts: int, pause) -> list[list[float]]:
    try:
        # A wide call that does not answer is split on the first miss. Retrying
        # that same call is what held a file until it was marked failed.
        tries = 1 if len(texts) > 1 else attempts
        return _post_with_retry(post, texts, tries, pause)
    except _BatchRejected as exc:
        if len(texts) == 1:
            raise ChunkRejected(0, exc.detail) from exc
        mid = max(1, len(texts) // 2)
        try:
            left = _collect(post, texts[:mid], attempts, pause)
        except ChunkRejected as err:
            _reraise_rejected(err, 0)
        try:
            right = _collect(post, texts[mid:], attempts, pause)
        except ChunkRejected as err:
            _reraise_rejected(err, mid)
        return left + right
    except RuntimeError_ as exc:
        if _server_gone(exc) or not _call_unanswered(exc):
            raise
        if len(texts) == 1:
            raise ChunkTimedOut(0, str(exc)) from exc
        mid = max(1, len(texts) // 2)
        try:
            left = _collect(post, texts[:mid], attempts, pause)
        except ChunkRejected as err:
            _reraise_rejected(err, 0)
        try:
            right = _collect(post, texts[mid:], attempts, pause)
        except ChunkRejected as err:
            _reraise_rejected(err, mid)
        return left + right


# The first request of a run uses this flag. After that, the next request
# starts at whichever end is nearer the chunk the previous request finished
# on, so the GPU program is not rebuilt at the boundary.
_embed_order_lock = threading.Lock()
_embed_next_descending = False
# (token count, character length) of the last chunk handed to the server.
_embed_last_token: tuple[int, int] | None = None
# Tests pin this. None means count with the embed model's own tokenizer.
_embed_token_count = None
# Counts are reused while a file is open. The text is already in the feed;
# this only keeps the integer. A bound keeps a long file from pinning every chunk.
_token_cache: OrderedDict[str, int] = OrderedDict()
_token_cache_lock = threading.Lock()
_TOKEN_CACHE_MAX = 65536

_WORD_RE = re.compile(r"[^\W_]+|_|\s+|[^\w\s]", re.UNICODE)
_PART_RE = re.compile(r"[^\W_]+|_|[^\w\s]", re.UNICODE)
_TOKEN_END = None


def _gguf_tokenizer_tokens(blob: Path) -> list[str]:
    """Vocabulary strings from a GGUF file. Tensors are not read."""
    with blob.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise RuntimeError_("embed model is not a GGUF file")
        struct.unpack("<I", handle.read(4))
        struct.unpack("<Q", handle.read(8))
        pairs, = struct.unpack("<Q", handle.read(8))

        def read_str() -> str:
            size, = struct.unpack("<Q", handle.read(8))
            return handle.read(size).decode("utf-8", "replace")

        widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        for _pair in range(pairs):
            key = read_str()
            value_type, = struct.unpack("<I", handle.read(4))
            if value_type == 8:
                read_str()
                continue
            if value_type != 9:
                handle.read(widths[value_type])
                continue
            element, = struct.unpack("<I", handle.read(4))
            count, = struct.unpack("<Q", handle.read(8))
            if key == "tokenizer.ggml.tokens" and element == 8:
                return [read_str() for _index in range(count)]
            if element == 8:
                for _index in range(count):
                    read_str()
            else:
                handle.seek(count * widths[element], 1)
    raise RuntimeError_("embed model has no tokenizer vocabulary")


class _NomicCounter:
    """Token count for nomic-embed-text, matching llama-server's pieces.

    The card keeps one GPU program while successive chunks have nearly the
    same token count, and rebuilds it when the count jumps. Character length
    does not follow that count. Whole words are one lookup. A word that is
    not itself a token is split the same way the server splits it: a leading
    piece, then the longest continuation pieces.
    """

    def __init__(self, vocab: list[str]) -> None:
        self.whole: set[str] = set()
        self.start: dict = {}
        self.cont: dict = {}
        for token in vocab:
            if token.startswith("▁"):
                body = token[1:]
                self.whole.add(body)
                node = self.start
            else:
                body = token
                node = self.cont
            for char in body:
                node = node.setdefault(char, {})
            node[_TOKEN_END] = True
        mapping = {}
        for code in range(0x10000):
            char = chr(code)
            category = unicodedata.category(char)
            if category == "Mn" or (category[0] == "C" and not char.isspace()):
                mapping[code] = None
        self._strip = str.maketrans(mapping)
        # ASCII has no combining marks. Only its control characters are stripped.
        self._strip_ascii = str.maketrans({code: None for code in mapping if code < 128})
        self._pieces: dict[str, int] = {}

    def _longest(self, trie: dict, chars: str, start: int, end: int) -> int | None:
        node = trie
        best = None
        index = start
        while index < end and chars[index] in node:
            node = node[chars[index]]
            index += 1
            if _TOKEN_END in node:
                best = index
        return best

    def count(self, text: str) -> int:
        text = text.lower()
        if text.isascii():
            text = text.translate(self._strip_ascii)
        else:
            text = unicodedata.normalize("NFD", text).translate(self._strip)
        total = 0
        whole = self.whole
        pieces = self._pieces
        for part in _PART_RE.findall(text):
            if part in whole:
                total += 1
                continue
            known = pieces.get(part)
            if known is None:
                known = self._split_count(part)
                if len(pieces) > 100000:
                    pieces.clear()
                if len(part) <= 64:
                    pieces[part] = known
            total += known
        return total

    def _split_count(self, part: str) -> int:
        total = 0
        end = len(part)
        pos = 0
        first = True
        while pos < end:
            nxt = self._longest(self.start if first else self.cont, part, pos, end)
            total += 1
            if nxt is None:
                pos += 1
            else:
                pos = nxt
            first = False
        return total


_nomic_counter: _NomicCounter | None | bool = None
_nomic_counter_lock = threading.Lock()


def _nomic_counter_load() -> _NomicCounter | None:
    """Vocabulary from the saved model directory. This does not call Docker.

    An embed request orders chunks before it posts. Discovering the install
    runs `docker ps`, and that wait held the request while OCR was using
    Docker. A missing config or blob counts by character length instead.
    """
    global _nomic_counter
    with _nomic_counter_lock:
        if _nomic_counter is not None:
            return _nomic_counter if _nomic_counter is not False else None
        try:
            from nomad_turbo.discover import Install, config_path

            saved = Install.from_json(config_path().read_text(encoding="utf-8"))
            container_path = embed_model_path(saved)
            blob = Path(saved.models_dir) / "blobs" / container_path.rsplit("/", 1)[-1]
            _nomic_counter = _NomicCounter(_gguf_tokenizer_tokens(blob))
        except Exception:
            log.warning("could not read the embed tokenizer; ordering chunks by character length", exc_info=True)
            _nomic_counter = False
            return None
        return _nomic_counter


def nomic_token_count(text: str) -> int:
    """How many tokens llama-server will see. Character length if the vocab is missing."""
    if _embed_token_count is not None:
        return int(_embed_token_count(text))
    with _token_cache_lock:
        cached = _token_cache.get(text)
        if cached is not None:
            _token_cache.move_to_end(text)
            return cached
    counter = _nomic_counter_load()
    count = len(text) if counter is None else counter.count(text)
    with _token_cache_lock:
        _token_cache[text] = count
        _token_cache.move_to_end(text)
        while len(_token_cache) > _TOKEN_CACHE_MAX:
            _token_cache.popitem(last=False)
    return count


# One HTTP call warms this many token counts. Each count is still its own
# forward on the one sequence. A larger body would only make a rejected
# count harder to skip.
_WARM_BATCH = 32


def embed_shape_text(count: int) -> str:
    """A string the nomic tokenizer splits into exactly this many tokens.

    "the" is one piece, and repeating it does not merge into a shorter
    count. The embed server is the thing that sees the count.
    """
    count = int(count)
    if count < 1:
        raise ValueError("a token count has to be at least 1")
    return " ".join(["the"] * count)


def _warm_batch(base_url: str, pairs: list[tuple[int, str]], accepted: list[int]) -> None:
    """One request for this group. A count the context refuses is skipped."""
    if not pairs:
        return
    texts = [text for _count, text in pairs]
    try:
        body = _post_embeddings(base_url, texts, 180)
        vectors_from_openai(body, len(texts))
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        detail = http_error_detail(exc)
        if len(pairs) == 1:
            log.info("embed shape %s did not fit the context: %s", pairs[0][0], detail)
            return
        mid = len(pairs) // 2
        _warm_batch(base_url, pairs[:mid], accepted)
        _warm_batch(base_url, pairs[mid:], accepted)
        return
    accepted.extend(count for count, _text in pairs)


def _warm_embed_shapes(base_url: str, high: int) -> int:
    """Run one forward for every token count the context can hold.

    Returns the highest count the server accepted. Zero when there is
    nothing to warm. A count that does not fit is left out; the rest
    still run. Nothing here is written to the knowledge base.
    """
    global _embed_last_token
    high = int(high)
    if high < 1:
        return 0
    started = time.perf_counter()
    accepted: list[int] = []
    batch: list[tuple[int, str]] = []

    def flush() -> None:
        nonlocal batch
        if not batch:
            return
        _warm_batch(base_url, batch, accepted)
        batch = []

    for count in range(1, high + 1):
        batch.append((count, embed_shape_text(count)))
        if len(batch) >= _WARM_BATCH:
            flush()
    flush()
    highest = max(accepted) if accepted else 0
    if highest:
        with _embed_order_lock:
            _embed_last_token = (highest, len(embed_shape_text(highest)))
    log.info(
        "warmed %s embed shapes through %s tokens in %.0f ms",
        len(accepted),
        high,
        (time.perf_counter() - started) * 1000,
    )
    return highest


def embed_run_end() -> int | None:
    """Token count of the last chunk sent. None before the first request."""
    last = _embed_last_token
    if last is None:
        return None
    return int(last[0])


def embed_in_length_order(post, texts: list[str]) -> list[list[float]]:
    """Send similar token counts together. Put each vector back with its own text.

    The embedder keeps one GPU program for a run of chunks and rebuilds it
    when the next chunk has a very different token count. A rebuild is about
    half the speed, and the card's utilization falls with it, while the
    request is still in flight. The walk starts at the end nearest the chunk
    the previous request finished on, and leaves from the other end. The
    caller still gets one vector per text, in the order it passed them.
    """
    global _embed_next_descending, _embed_last_token
    if len(texts) < 2:
        if texts:
            count = nomic_token_count(texts[0])
            with _embed_order_lock:
                _embed_last_token = (count, len(texts[0]))
        return post(texts)
    keys = [(nomic_token_count(text), len(text), index) for index, text in enumerate(texts)]
    with _embed_order_lock:
        last = _embed_last_token
        if last is None:
            descending = _embed_next_descending
        else:
            low_count = min(key[0] for key in keys)
            high_count = max(key[0] for key in keys)
            low = min((key[1] for key in keys if key[0] == low_count), default=0)
            high = max((key[1] for key in keys if key[0] == high_count), default=0)
            descending = (abs(high_count - last[0]), abs(high - last[1])) < (
                abs(low_count - last[0]),
                abs(low - last[1]),
            )
        _embed_next_descending = not descending
        order = sorted(range(len(texts)), key=lambda index: keys[index], reverse=descending)
        end = keys[order[-1]]
        _embed_last_token = (end[0], end[1])
    if order == list(range(len(texts))):
        return post(texts)
    ordered = [texts[index] for index in order]
    vectors = post(ordered)
    if len(vectors) != len(texts):
        raise RuntimeError_(f"embedder returned {len(vectors)} vectors for {len(texts)} texts")
    restored: list = [None] * len(texts)
    for src, dst in enumerate(order):
        restored[dst] = vectors[src]
    return restored


# The child uses a 180s HTTP timeout and returns that failure itself.
# Waiting a little longer lets that answer arrive. Past this, the child
# never came back. A split that is still walking inside the child is the
# same case: the parent does not sit through the rest of that walk.
EMBED_PARENT_WAIT = 240


def embed(base_url: str, model: str, texts: list[str]) -> list[list[float]]:
    from nomad_turbo.live import Workload, WorkloadTimedOut

    host = Workload.current()
    if host is not None and not Workload.inside():
        try:
            return host.call(
                "nomad_turbo.runtime:embed",
                (base_url, model, texts),
                timeout=EMBED_PARENT_WAIT,
            )
        except WorkloadTimedOut as exc:
            raise WorkloadEmbedStalled(0, "embedder did not answer") from exc
    del model
    if not texts:
        return []

    def post(batch: list[str]) -> list[list[float]]:
        def raw(ordered: list[str]) -> list[list[float]]:
            body = _post_embeddings(base_url, ordered, 180)
            return vectors_from_openai(body, len(ordered))

        return embed_in_length_order(raw, batch)

    return collect_embeddings(post, texts)


# Date reads use their own container so they cannot remove the live extractor.
ZIM_DATE_NAME = "nomad-turbo-zimdate"


def zim_date_command(install: Install, host_zim: str) -> list[str]:
    """Docker argv that prints one ZIM's Date and exits.

    The container name is not the extractor. This does not pause NOMAD
    and does not index articles.
    """
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        ZIM_DATE_NAME,
        "--label",
        "nomad-turbo=zimdate",
        "--network",
        "none",
        "--pull",
        "never",
        "-v",
        f"{install.storage_host}:{install.container_storage}:ro",
        "-v",
        f"{EXTRACT}:/app/nomad-turbo-extract.mjs:ro",
        "-v",
        f"{ZIM_ORDER}:/app/zim-order.mjs:ro",
        "-w",
        "/app",
        "--entrypoint",
        "node",
        install.admin_image,
        "/app/nomad-turbo-extract.mjs",
        "--zim",
        host_to_container(install, host_zim),
        "--meta-only",
    ]


def read_zim_date(install: Install, host_zim: str, *, run=None) -> str | None:
    """Archive Date for one zim. Failure returns None and leaves the extractor alone."""
    command = zim_date_command(install, host_zim)
    if ZIM_DATE_NAME == "nomad-turbo-extract":
        raise RuntimeError_("a date read must not use the extract container")
    if run is None:
        _remove_ours(ZIM_DATE_NAME)
        run = subprocess.run
    try:
        completed = run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=90, check=False)
    except (OSError, subprocess.SubprocessError):
        log.warning("could not read the ZIM date for %s", host_zim)
        return None
    if getattr(completed, "returncode", 1) != 0:
        return None
    raw = getattr(completed, "stdout", "") or ""
    for line in raw.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            event = json.loads(text)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "meta":
            return str(event.get("date") or "")
    return None


def container_ocr_env(*, socket: bool, device: str = "", reader: str = "") -> dict[str, str]:
    """Paths inside the OCR container. The host writes the same state directory."""
    env = {"NOMAD_TURBO_OCR_BUDGET": "/turbo-state/ocr-budget"}
    if device:
        env["NOMAD_TURBO_OCR_DEVICE"] = device
    if reader:
        env["NOMAD_TURBO_OCR_READER"] = reader
    if socket:
        env["NOMAD_TURBO_OCR_SOCKET"] = "/turbo-state/ocr.sock"
    return env


def _gs_version(binary: str) -> tuple[int, ...]:
    try:
        out = subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ()
    parts: list[int] = []
    for piece in out.strip().split("."):
        if not piece.isdigit():
            break
        parts.append(int(piece))
    return tuple(parts)


def _host_gs_mounts() -> list[str]:
    """Mount a host Ghostscript 10.02 or newer. Computed once, before tests mock Popen."""
    binary = shutil.which("gs")
    linker = Path("/lib64/ld-linux-x86-64.so.2")
    libs = Path("/lib/x86_64-linux-gnu")
    share = Path("/usr/share/ghostscript")
    if not (
        binary
        and _gs_version(binary) >= (10, 2)
        and linker.is_file()
        and libs.is_dir()
        and Path(binary).is_file()
        and share.is_dir()
    ):
        return []
    return [
        "-v",
        f"{linker}:/host-gs/ld-linux:ro",
        "-v",
        f"{binary}:/host-gs/gs:ro",
        "-v",
        f"{libs}:/host-gs/lib:ro",
        "-v",
        f"{share}:/usr/share/ghostscript:ro",
    ]


_HOST_GS_MOUNTS = _host_gs_mounts()


def ocr_reader_mounts() -> list[str]:
    """Mounts and PATH for the OCR container.

    GraphicsMagick executes `gs` from PATH. The shim is that name. When the
    computer has Ghostscript 10.02 or newer, the shim runs that binary, so a
    vector page does not sit in Ghostscript 10.00.0 until the 120 second kill.
    The kill and the Poppler fallback stay. `words.txt` is the dictionary the
    reader uses to keep an English label plate.
    """
    args = [
        "-v",
        f"{GS_SHIM}:/opt/nomad-gs:ro",
        "-v",
        f"{WORDS}:/app/words.txt:ro",
        "-e",
        f"PATH={OCR_PATH}",
    ]
    args.extend(_HOST_GS_MOUNTS)
    return args


def _env_args(env: dict[str, str] | None) -> list[str]:
    args: list[str] = []
    for key, value in (env or {}).items():
        if key and value:
            args.extend(["-e", f"{key}={value}"])
    return args


def start_extract(
    install: Install,
    host_zim: str,
    skip: int,
    after_path: str | None,
    index_start: int,
    *,
    after_dirent: int | None = None,
    quality: str | None = None,
    spill_id: str | None = None,
    zim_pass: str | None = None,
    resume_path: str | None = None,
    ocr_env: dict[str, str] | None = None,
    ocr_ahead: bool = False,
    ocr_queue: bool = False,
    zim_documents: bool = False,
    ocr_every_pdf: bool = False,
    defer_documents: bool = False,
    only_path: str | None = None,
    cluster_order: bool = False,
    prefix_dirent: int | None = None,
    prefix_trusted: bool = False,
    dirent_bits: str | None = None,
) -> subprocess.Popen:
    name = "nomad-turbo-extract"
    _remove_ours(name)
    state = state_dir()
    (state / "spill").mkdir(parents=True, exist_ok=True)
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--label",
        "nomad-turbo=extract",
        "--network",
        "none",
        "--pull",
        "never",
        "-v",
        f"{install.storage_host}:{install.container_storage}:ro",
        "-v",
        f"{EXTRACT}:/app/nomad-turbo-extract.mjs:ro",
        "-v",
        f"{ZIM_ORDER}:/app/zim-order.mjs:ro",
        "-v",
        f"{ZIM_EXTRA}:/app/zim-extra.mjs:ro",
        "-v",
        f"{OCR}:/app/nomad-turbo-ocr.mjs:ro",
        "-v",
        f"{TESSDATA}:/tessdata:ro",
        "-v",
        f"{state}:/turbo-state",
        *_env_args(ocr_env),
        *ocr_reader_mounts(),
        "-w",
        "/app",
        "--entrypoint",
        "node",
        install.admin_image,
        "--expose-gc",
        "/app/nomad-turbo-extract.mjs",
        "--zim",
        host_to_container(install, host_zim),
        "--skip",
        str(skip),
        "--index-start",
        str(index_start),
    ]
    if after_path:
        command += ["--after-path", after_path]
    if after_path and isinstance(after_dirent, int) and not isinstance(after_dirent, bool) and after_dirent >= 0:
        command += ["--after-dirent", str(after_dirent)]
    if quality:
        command += ["--quality", normalize_ocr_quality(quality)]
    if spill_id:
        command += ["--spill-id", spill_id]
    if zim_pass:
        command += ["--pass", zim_pass]
    if resume_path:
        command += ["--resume-path", resume_path]
    if ocr_ahead:
        command += ["--ocr-ahead"]
    if ocr_queue:
        command += ["--ocr-queue"]
    if zim_documents:
        command += ["--zim-documents"]
    if ocr_every_pdf:
        command += ["--ocr-every-pdf"]
    if defer_documents:
        command += ["--defer-documents"]
    if only_path:
        command += ["--only", only_path]
    if cluster_order:
        command += ["--cluster-order"]
        if prefix_trusted:
            command += ["--prefix-trusted"]
        if isinstance(prefix_dirent, int) and not isinstance(prefix_dirent, bool) and prefix_dirent >= 0:
            command += ["--prefix-dirent", str(prefix_dirent)]
        if dirent_bits:
            command += ["--dirent-bits", dirent_bits]
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def visual_text(returncode: int, stdout: str) -> str | None:
    """A failed read is not an empty document. Empty text is a real read."""
    if int(returncode) != 0:
        return None
    return stdout


def visual_pages(returncode: int, stdout: str) -> dict | None:
    """Page JSON from the OCR reader. A failed read is None, not an empty document.

    When the reader did not print JSON, the text is kept as one plain body.
    """
    if int(returncode) != 0:
        return None
    raw = stdout or ""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {"text": raw, "drew": False, "pages": []}
    if isinstance(data, dict):
        return data
    return {"text": raw, "drew": False, "pages": []}


def read_visual(
    install: Install,
    host_path: str,
    kind: str,
    stop: threading.Event | None = None,
    on_status=None,
    quality: str = "medium",
    ocr_env: dict[str, str] | None = None,
    ocr_every_pdf: bool = False,
) -> dict | None:
    """Pages of one uploaded PDF or picture, using the NOMAD image's OCR libraries.

    The text layer is kept. A page that already has text is drawn when
    ocr_every_pdf is set. A page with no text is drawn either way.
    Turbo embeds the result itself and does not write it back into the file.
    """
    from nomad_turbo.live import Workload

    host = Workload.current()
    if host is not None and not Workload.inside():
        return host.read_visual(install, host_path, kind, stop, on_status, quality, ocr_env, ocr_every_pdf)
    if kind not in ("pdf", "image"):
        return None
    if not (TESSDATA / "eng.traineddata.gz").is_file():
        log.warning("english ocr data is missing from %s", TESSDATA)
        return None
    _remove_ours(OCR_NAME)
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        OCR_NAME,
        "--label",
        "nomad-turbo=ocr",
        "--network",
        "none",
        "--pull",
        "never",
        "-v",
        f"{install.storage_host}:{install.container_storage}:ro",
        "-v",
        f"{OCR}:/app/nomad-turbo-ocr.mjs:ro",
        "-v",
        f"{TESSDATA}:/tessdata:ro",
        "-v",
        f"{state_dir()}:/turbo-state",
        *_env_args(ocr_env),
        *ocr_reader_mounts(),
        "-w",
        "/app",
        "--entrypoint",
        "node",
        install.admin_image,
        "/app/nomad-turbo-ocr.mjs",
        "--file",
        container_file(install, host_path),
        "--kind",
        kind,
        "--quality",
        normalize_ocr_quality(quality),
        "--format",
        "pages",
    ]
    if ocr_every_pdf:
        command.append("--ocr-every-pdf")
    try:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except OSError as exc:
        log.warning("could not start ocr: %s", exc)
        return None
    out_box = {"text": ""}

    def _stdout() -> None:
        if proc.stdout is None:
            return
        out_box["text"] = proc.stdout.read()

    def _stderr() -> None:
        if proc.stderr is None:
            return
        try:
            for raw in proc.stderr:
                text = raw.strip()
                if not text:
                    continue
                if on_status is None:
                    log.log(ocr_status_level(text), "ocr: %s", text[:300])
                    continue
                try:
                    on_status(text)
                except Exception:
                    log.debug("ocr status failed", exc_info=True)
        except ValueError:
            return

    out_thread = threading.Thread(target=_stdout, name="nomad-turbo-ocr-out", daemon=True)
    err_thread = threading.Thread(target=_stderr, name="nomad-turbo-ocr-wait", daemon=True)
    out_thread.start()
    err_thread.start()
    stopped = False
    try:
        while proc.poll() is None:
            if stop is not None and stop.is_set():
                stopped = True
                proc.kill()
                break
            time.sleep(0.2)
    finally:
        if proc.poll() is None:
            proc.kill()
        out_thread.join(10)
        err_thread.join(10)
        _remove_ours(OCR_NAME)
    if stopped:
        raise RuntimeError("stopped")
    stdout = out_box["text"]
    parsed = visual_pages(proc.returncode or 0, stdout)
    if parsed is None:
        log.warning("ocr failed for %s", host_path)
    return parsed


def container_file(install: Install, host_path: str) -> str:
    """Path inside the OCR container.

    Library files live under NOMAD storage. A PDF copied out of a ZIM lives
    under the turbo state directory, which the container sees at /turbo-state.
    """
    path = Path(host_path).resolve()
    state = state_dir().resolve()
    try:
        relative = path.relative_to(state)
    except ValueError:
        return host_to_container(install, host_path)
    return str(Path("/turbo-state") / relative)


def host_to_container(install: Install, host_path: str) -> str:
    host_root = Path(install.storage_host).resolve()
    path = Path(host_path).resolve()
    relative = path.relative_to(host_root)
    return str(Path(install.container_storage) / relative)
