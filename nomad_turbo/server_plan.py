"""Shape of the embed server and how many chunks it should run at once.

One llama-server opens several sequence slots, as many as free video memory
comfortably allows. Short chunks go much faster side by side. Long chunks
can be slower that way. Instead of restarting the server to change the slot
count, Turbo limits how many chunks of each length are outstanding. The best
limit for each length is measured once on the computer running Turbo and
remembered for that server image, model, and card.

If the server fails, or another program takes the memory it was using, it
comes back in a smaller shape.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nomad_turbo import embed_wire, gpu_share, runtime
from nomad_turbo.pace import PaceTuner

log = logging.getLogger("nomad_turbo")

# (free MiB needed, slots, batch tokens). The need leaves room for another
# program to grow beside the embed server.
# A modest batch keeps the server's memory close to that of a single slot.
SHAPES = (
    (3072, 16, 4096),
    (1536, 16, 2048),
    (1024, 4, 2048),
)
SMALL = (1, 2048)
CACHE_VOLUME = "nomad-turbo-cuda-cache"

# Upper token bound of each length band, and the length measured for it.
BANDS = ((64, 40), (128, 96), (256, 180), (512, 360), (1 << 30, 700))
# Used until a measurement exists. 0 means no limit.
DEFAULT_LIMITS = (0, 16, 8, 4, 2)
PLAN_VERSION = 2
# A wider limit within this margin of the fastest is preferred.
WIDER_GAIN = 1.06
PROBE_SECONDS = 0.3
CALIBRATE_SECONDS = 90.0
# Do not resize for memory more often than this.
RESIZE_GAP = 120.0
# A server that was shrunk may grow back after this long.
REGROW_GAP = 1800.0

ACTIVE: "Control | None" = None


def choose_shape(use_gpu: bool, free_mib: int, ceiling: tuple | None = None) -> tuple[int, int]:
    """(slots, batch tokens) for the free video memory."""
    if not use_gpu:
        return (1, 8192)
    for need, slots, batch in SHAPES:
        if free_mib >= need and (not ceiling or (slots, batch) <= tuple(ceiling)):
            return (slots, batch)
    return SMALL


def smaller_shape(shape: tuple[int, int]) -> tuple[int, int]:
    for _need, slots, batch in SHAPES:
        if (slots, batch) < tuple(shape):
            return (slots, batch)
    return SMALL


def band_of(tokens: int) -> int:
    for index, (upper, _probe) in enumerate(BANDS):
        if tokens < upper:
            return index
    return len(BANDS) - 1


_WORDS = (
    "water river stone light history people city music garden engine winter market "
    "silver window forest number letter bridge morning paper island doctor school "
    "energy animal picture country machine summer village travel science"
).split()


def probe_texts(tokens: int, count: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed * 1000 + tokens)
    return ["search_document: " + " ".join(rng.choices(_WORDS, k=max(4, tokens - 4))) for _ in range(count)]


def split_for(limit: int) -> tuple[int, int]:
    """(chunks per request, requests outstanding) that keep `limit` chunks out."""
    if limit <= 0:
        return (128, 2)
    if limit == 1:
        return (1, 1)
    return (max(1, limit // 2), 2)


def measure(post, texts: list[str], limit: int, seconds: float = 0.0) -> float:
    """Chunks per second at one limit. With `seconds`, stop early once that has passed."""
    size, depth = split_for(limit)
    if not limit:
        size = max(1, min(size, len(texts) // 4))
    groups = iter([texts[i : i + size] for i in range(0, len(texts), size)])
    lock = threading.Lock()
    done = [0]
    started = time.perf_counter()

    def work() -> None:
        try:
            while True:
                with lock:
                    if seconds and done[0] and time.perf_counter() - started >= seconds:
                        return
                    group = next(groups, None)
                if group is None:
                    return
                post(group)
                with lock:
                    done[0] += len(group)
        finally:
            if depth > 1:
                embed_wire.drop_connection()

    if depth == 1:
        work()
    else:
        with ThreadPoolExecutor(max_workers=depth) as workers:
            for future in [workers.submit(work) for _ in range(depth)]:
                future.result()
    return done[0] / max(1e-6, time.perf_counter() - started)


def pick_limit(rates: dict[int, float]) -> int:
    """The widest limit that is close to the fastest one measured."""
    top = max(rates.values())
    for limit in sorted(rates, key=lambda v: v or 1 << 30, reverse=True):
        if rates[limit] * WIDER_GAIN >= top:
            return limit
    return 0


def calibrate(post, slots: int, stop=None, budget: float = CALIBRATE_SECONDS) -> list[int]:
    """Best outstanding-chunk limit per band. 0 means the full width."""
    deadline = time.monotonic() + budget
    limits: list[int] = []
    candidates = [c for c in (2, 4, 8, 16) if c <= slots] + [0]

    def halted() -> bool:
        return stop is not None and stop.is_set()

    for index, (_upper, length) in enumerate(BANDS):
        fallback = DEFAULT_LIMITS[index] if DEFAULT_LIMITS[index] <= slots else 0
        if halted() or time.monotonic() > deadline:
            limits.append(fallback)
            continue
        # Longer chunks rarely want more company than shorter ones.
        ceiling = limits[-1] if limits else 0
        order = [c for c in candidates if not ceiling or (c and c <= ceiling)]
        if len(order) == 1:
            limits.append(order[0])
            continue
        # Each measurement takes a fraction of a second, fast or slow.
        rate = measure(post, probe_texts(length, 256), order[-1], 0.25)
        count = int(max(32, min(2048, rate * PROBE_SECONDS * 1.5)))
        texts = probe_texts(length, count, 1)
        seen: dict[int, list[float]] = {}
        for _round in range(3):
            top = max((max(v) for v in seen.values()), default=0.0)
            for limit in order:
                if halted():
                    break
                # Clear losers are not measured again.
                if limit in seen and max(seen[limit]) < top * 0.8:
                    continue
                seen.setdefault(limit, []).append(measure(post, texts, limit, PROBE_SECONDS))
            order.reverse()
        if not seen:
            limits.append(fallback)
            continue
        # Drop the slowest reading of each, which is the likeliest disturbance.
        limits.append(pick_limit({k: sum(sorted(v)[1:] or v) / len(sorted(v)[1:] or v) for k, v in seen.items()}))
    return limits


def _plan_file() -> Path:
    from nomad_turbo.discover import state_dir

    return state_dir() / "embed-plan.json"


def _load_plans() -> dict:
    try:
        data = json.loads(_plan_file().read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_plan(key: str, limits: list[int]) -> None:
    plans = _load_plans()
    plans[key] = limits
    try:
        path = _plan_file()
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(plans))
        temporary.replace(path)
    except OSError:
        log.debug("could not save the embed plan", exc_info=True)


def _image_id(image: str) -> str:
    try:
        out = subprocess.run(
            ["docker", "image", "inspect", "-f", "{{.Id}}", image], capture_output=True, text=True, timeout=10
        ).stdout.strip()
        return out or image
    except (OSError, subprocess.SubprocessError):
        return image


def _gpu_name(index: int) -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "-i", str(index), "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def wait_ready(url: str, name: str, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    last = "embedder did not become ready"
    try:
        while time.monotonic() < deadline:
            try:
                embed_wire.post_packed(url, ["search_document: ready"], 60)
                return
            except (OSError, ValueError, RuntimeError) as exc:
                last = str(exc)
            if not gpu_share.container_pid(name):
                raise RuntimeError(f"the embed server exited while starting: {last}")
            time.sleep(0.5)
        raise RuntimeError(last)
    finally:
        embed_wire.drop_connection()


class Control:
    """Per-run state shared by the pool and the pipeline."""

    def __init__(self, pool, start_chunks: int, stop=None, auto: bool = False) -> None:
        self.pool = pool
        self.stop = stop
        self.gpu = bool(pool.use_gpu and pool.gpu_index is not None)
        self.shape = SMALL
        self.ceiling = None
        self.limits = list(DEFAULT_LIMITS)
        self.share = gpu_share.GpuShare(pool.gpu_index) if self.gpu else None
        self.tuner = PaceTuner(start_chunks, gpu=self.gpu)
        self.tuner.follow(start_chunks, auto)
        self.resized_at = time.monotonic() - RESIZE_GAP
        self.cache = CACHE_VOLUME
        self._identity = ""
        self.per_token = 1

    # ----- server -----

    def _free(self) -> int:
        for index, total, used in runtime.gpu_rows():
            if index == self.pool.gpu_index:
                return max(0, total - used)
        return max(0, self.pool.total_mib - self.pool.used_before)

    def start_server(self, pool) -> None:
        shape = choose_shape(self.gpu, self._free() if self.gpu else 0, self.ceiling)
        while True:
            try:
                self._launch(pool, shape)
                break
            except Exception as exc:
                if not self.gpu or shape == SMALL or (self.stop is not None and self.stop.is_set()):
                    raise
                log.warning("the embed server did not start with %s sequences (%s). Trying fewer.", shape[0], exc)
                shape = smaller_shape(shape)
                self.ceiling = shape[0]
        self.shape = shape
        pool.sequences = shape[0]
        if self.share is not None:
            self.share.attach(pool.names[0])
            self.share.start()
        # Without the vocabulary, counts are characters.
        if runtime._embed_token_count is None and runtime._nomic_counter_load() is None:
            self.per_token = 4
        self._choose_limits(pool.urls[0])

    def _launch(self, pool, shape) -> None:
        url, name = runtime.start_embedder(
            pool.install, 1, pool.use_gpu, pool.gpu_index, 1, shape=shape, cache=self.cache if self.gpu else ""
        )
        try:
            wait_ready(url, name)
        except Exception:
            runtime.stop_named([name])
            raise
        pool.urls.append(url)
        pool.names.append(name)
        if self.gpu and pool.measured is None:
            for index, total, used in runtime.gpu_rows():
                if index == pool.gpu_index and used - pool.used_before >= 128:
                    pool.measured = used - pool.used_before
                    pool.total_mib = total
                    log.info("embed server uses %s MiB of video memory", pool.measured)

    def _choose_limits(self, url: str) -> None:
        slots = self.shape[0]
        if not self.gpu or slots <= 1:
            self.limits = [0] * len(BANDS)
            return
        if not self._identity:
            install = self.pool.install
            self._identity = "|".join(
                (_image_id(install.ollama_image), runtime.embed_model_path(install), _gpu_name(self.pool.gpu_index))
            )
        key = hashlib.sha1(f"{PLAN_VERSION}|{self._identity}|{slots}".encode()).hexdigest()[:16]
        saved = _load_plans().get(key)
        if isinstance(saved, list) and len(saved) == len(BANDS) and all(isinstance(v, int) and v >= 0 for v in saved):
            self.limits = saved
            return
        self.limits = [v if v <= slots else 0 for v in DEFAULT_LIMITS]
        if self.ceiling:
            # The server was just cut back. Measure on a calmer start.
            return
        if self.share is not None:
            self.share.poll()
            self.share.poll()
            if self.share.sharing:
                return
        log.info("measuring how many chunks the embed server should run at once. This happens once.")
        started = time.monotonic()
        try:
            limits = calibrate(lambda texts: embed_wire.post_packed(url, texts, 120), slots, self.stop)
        except Exception as exc:
            log.warning("could not measure the embed server (%s). Using safe defaults.", exc)
            return
        finally:
            embed_wire.drop_connection()
        if self.stop is not None and self.stop.is_set():
            return
        self.limits = limits
        if time.monotonic() - started < CALIBRATE_SECONDS and not (self.share is not None and self.share.sharing):
            _save_plan(key, limits)
        log.info("chunks at once, shortest to longest: %s", ", ".join(str(v or slots) for v in limits))

    def limit_for(self, tokens: int) -> int:
        return self.limits[band_of(tokens // self.per_token)]

    def embed_list(self, url: str, texts: list[str], width: int) -> list:
        """Embed a list under the same limits. Vectors come back in input order."""
        order = sorted((runtime.nomic_token_count(text), i) for i, text in enumerate(texts))
        out: list = [None] * len(texts)
        jobs: list[tuple[int, list[int]]] = []
        for tokens, i in order:
            limit = self.limit_for(tokens)
            size = max(1, min(width, limit // 2 if limit else 512))
            if jobs and jobs[-1][0] == limit and len(jobs[-1][1]) < size:
                jobs[-1][1].append(i)
            else:
                jobs.append((limit, [i]))

        def send(job) -> None:
            _limit, ids = job
            for i, vector in zip(ids, embed_wire.embed_packed(url, [texts[i] for i in ids])):
                out[i] = vector

        try:
            if self.share is not None and self.share.sharing:
                for job in jobs:
                    started = time.monotonic()
                    send(job)
                    time.sleep(gpu_share.rest_after(time.monotonic() - started))
                return out
            start = 0
            while start < len(jobs):
                end = start
                while end < len(jobs) and jobs[end][0] == jobs[start][0]:
                    end += 1
                depth = split_for(jobs[start][0])[1]

                def run(part) -> None:
                    try:
                        for job in part:
                            send(job)
                    finally:
                        embed_wire.drop_connection()

                with ThreadPoolExecutor(max_workers=depth) as workers:
                    list(workers.map(run, [jobs[start + k : end : depth] for k in range(depth)]))
                start = end
            return out
        finally:
            embed_wire.drop_connection()

    def _restart(self, pool, shape_ceiling) -> None:
        if self.share is not None:
            self.share.detach()
        pool.stop_all()
        self.ceiling = shape_ceiling
        self.resized_at = time.monotonic()
        self.tuner.interrupt()

    def recover(self, pool, stop, exc) -> None:
        """Bring back a failed server in a smaller shape."""
        self._restart(pool, smaller_shape(self.shape) if self.gpu else None)
        last: Exception | None = None
        for attempt in range(4):
            if stop.wait(2 + attempt * 5):
                return
            try:
                self.start_server(pool)
                return
            except Exception as err:
                last = err
                log.warning("the embed server is not back yet: %s", err)
        raise last or exc

    def wants_resize(self) -> str:
        """"shrink" when the card is nearly full, "grow" when room has come back."""
        share = self.share
        if share is None or share.free_mib is None:
            return ""
        age = time.monotonic() - self.resized_at
        if self.shape[0] > 1 and share.tight() and age > RESIZE_GAP:
            return "shrink"
        if tuple(self.shape) < SHAPES[0][1:] and age > REGROW_GAP and not share.sharing:
            room = share.free_mib + share.own_mib
            # Ask for twice the usual room so the server does not flap.
            if choose_shape(True, room // 2) > tuple(self.shape):
                return "grow"
        return ""

    def resize(self, pool) -> None:
        if self.wants_resize() == "grow":
            log.info("video memory is free again. Restarting the embed server in a larger shape.")
            self._restart(pool, None)
        else:
            log.info("video memory is nearly full. Restarting the embed server in a smaller shape.")
            self._restart(pool, smaller_shape(self.shape))
        pool._restore_embedder()

    # ----- pacing -----

    def width(self, pool, session, install, engine) -> int:
        count = engine._next_call_chunks(pool, session, install)
        ask = getattr(session, "tune_auto", None) if session is not None else None
        auto = bool(ask()) if callable(ask) else bool(getattr(install, "tune_auto", False))
        self.tuner.follow(count, auto)
        return self.tuner.width() if auto else count

    def note(self, size, chunks, tokens, seconds, kind, page) -> None:
        free = self.share.free_mib if self.share is not None else None
        self.tuner.note(size, chunks, tokens, seconds, kind, page, may_climb=free is None or free >= 768)

    def failed(self) -> None:
        self.tuner.failed()

    def interrupt(self) -> None:
        self.tuner.interrupt()

    def close(self) -> None:
        global ACTIVE
        if self.share is not None:
            self.share.close()
        if ACTIVE is self:
            ACTIVE = None


def enable(pool, start_chunks: int, stop=None, auto: bool = False) -> Control:
    global ACTIVE
    control = Control(pool, start_chunks, stop, auto)
    pool.steady = control
    ACTIVE = control
    return control
