"""Steady embed pipeline: read ahead, keep the server fed, store in large slices.

Three stages run at the same time.

* A reader prepares articles ahead of the embed server and checks a group
  of chunks for duplicates in one lookup.
* A few sender threads keep a shallow queue on the embed server. Newer
  servers slow down sharply when thousands of chunks wait in their queue,
  so only a few short requests are ever outstanding.
* One store thread merges finished articles into larger writes. There is
  still one Qdrant write at a time, hashes are committed after that write,
  and the checkpoint is written last. Articles are stored in reading order.

The calling thread owns the bookkeeping. Buffers are bounded in chunks, so
memory does not grow with the file.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import deque
from pathlib import Path

from nomad_turbo import embed_wire, gpu_share
from nomad_turbo.chunking import DOCUMENT_PREFIX, halve_text, mean_tokens
from nomad_turbo.runtime import ChunkRejected, ChunkTimedOut, nomic_token_count

log = logging.getLogger("nomad_turbo")

# Requests outstanding on the server. One runs while the next is on its way.
DEPTH = 3
# Largest request, whatever was typed. Deeper queues only cost time.
MAX_REQUEST = 1024
# Tokens in one request, so a request of long chunks still returns promptly.
MAX_REQUEST_TOKENS = 65536
CPU_REQUEST_TOKENS = 8192
# While another program uses the GPU, requests stay short so a burst ends on time.
SHARED_REQUEST = 64
SHARED_TOKENS = 8192

# Prepared chunks kept ahead of the server.
AHEAD_CHUNKS = 4096
AHEAD_ARTICLES = 8192
# Chunks sorted together by length.
WINDOW_CHUNKS = 2048
# Articles prepared before one shared duplicate lookup.
GROUP_CHUNKS = 256
GROUP_ARTICLES = 256

# Embedded chunks that may wait for storage. Packed vectors keep this small.
BACKLOG_CHUNKS = 16384
# A slice is written at this size, or after this long.
STORE_CHUNKS = 1024
STORE_SECONDS = 1.0
STORE_MAX = 4096

# Consecutive server failures recovered by restarting it.
RECOVERIES = 3


def backlog_limit(available_mib: int | None) -> int:
    """Embedded chunks allowed to wait. About a twentieth of free RAM at most."""
    if not available_mib:
        return BACKLOG_CHUNKS // 2
    # Roughly 8 KiB per waiting chunk with its text.
    return max(1024, min(BACKLOG_CHUNKS, int(available_mib) * 1024 // 20 // 8))


class _Item:
    __slots__ = ("prepared", "slots", "left", "size")

    def __init__(self, prepared, counts) -> None:
        self.prepared = prepared
        self.size = len(prepared.inputs)
        self.left = self.size
        self.slots = []
        if self.size:
            positions: dict[int, int] = {}
            for text, owner, count in zip(prepared.inputs, prepared.section_for_input, counts):
                pos = positions.get(owner, 0)
                positions[owner] = pos + 1
                self.slots.append(_Slot(self, text, prepared.sections[owner].payloads[pos], owner, count))


class _Slot:
    __slots__ = ("item", "text", "payload", "owner", "tokens", "vector")

    def __init__(self, item, text, payload, owner, tokens) -> None:
        self.item = item
        self.text = text
        self.payload = payload
        self.owner = owner
        self.tokens = tokens
        self.vector = None


class _Request:
    __slots__ = ("slots", "size", "limit", "tokens", "url", "epoch", "vectors", "error", "started", "ended", "full", "mixed")

    def __init__(self, slots, size, limit, url, epoch, full) -> None:
        self.slots = slots
        self.size = size
        self.limit = limit
        self.tokens = sum(slot.tokens for slot in slots)
        self.url = url
        self.epoch = epoch
        self.vectors = None
        self.error = None
        self.started = 0.0
        self.ended = 0.0
        self.full = full
        self.mixed = False


def cut_requests(slots: list, width: int, max_tokens: int) -> list[list]:
    """Cut slots, already in length order, into requests."""
    out: list[list] = []
    current: list = []
    tokens = 0
    for slot in slots:
        if current and (len(current) >= width or tokens + slot.tokens > max_tokens):
            out.append(current)
            current = []
            tokens = 0
        current.append(slot)
        tokens += slot.tokens
    if current:
        out.append(current)
    return out


def _rebuild(item: _Item) -> None:
    """Write split and dropped chunks back onto the prepared article."""
    prepared = item.prepared
    prepared.inputs = [slot.text for slot in item.slots]
    prepared.section_for_input = [slot.owner for slot in item.slots]
    for section in prepared.sections:
        section.payloads = []
    for slot in item.slots:
        prepared.sections[slot.owner].payloads.append(slot.payload)


class _Store:
    """One writer. Finished articles are merged into larger slices."""

    def __init__(self, write, wake) -> None:
        self._write = write
        self._wake = wake
        self._cv = threading.Condition()
        self._waiting: list = []
        self._chunks = 0
        self._since = 0.0
        self._busy = 0
        self._active = False
        self._flush = False
        self._closing = False
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._loop, name="turbo-upsert", daemon=True)
        self.thread.start()

    def backlog(self) -> int:
        return self._chunks + self._busy

    def add(self, pairs: list) -> None:
        with self._cv:
            if self.error is not None:
                raise self.error
            if not self._waiting:
                self._since = time.monotonic()
            self._waiting.extend(pairs)
            self._chunks += sum(len(vectors) for _prepared, vectors in pairs)
            self._cv.notify_all()

    def _take(self) -> list:
        taken, count = 0, 0
        for _prepared, vectors in self._waiting:
            if taken and count + len(vectors) > STORE_MAX:
                break
            taken += 1
            count += len(vectors)
        batch = self._waiting[:taken]
        del self._waiting[:taken]
        self._chunks -= count
        self._since = time.monotonic()
        self._busy = count
        return batch

    def _loop(self) -> None:
        while True:
            with self._cv:
                while True:
                    if self._waiting:
                        age = time.monotonic() - self._since
                        if self._flush or self._closing or self._chunks >= STORE_CHUNKS or age >= STORE_SECONDS:
                            break
                        self._cv.wait(STORE_SECONDS - age)
                        continue
                    if self._closing:
                        return
                    self._cv.wait()
                batch = self._take()
                self._active = True
            try:
                self._write(batch)
            except BaseException as exc:
                with self._cv:
                    self.error = exc
                    self._waiting.clear()
                    self._chunks = 0
                    self._closing = True
            with self._cv:
                self._busy = 0
                self._active = False
                self._cv.notify_all()
            self._wake()

    def drain(self) -> None:
        with self._cv:
            self._flush = True
            self._cv.notify_all()
            while (self._waiting or self._active) and self.error is None:
                self._cv.wait(0.5)
            self._flush = False
            if self.error is not None:
                raise self.error

    def close(self) -> None:
        with self._cv:
            self._closing = True
            self._cv.notify_all()
        self.thread.join()
        if self.error is not None:
            raise self.error


class _Progress:
    """What `_publish_flight` reads from a feed."""

    def __init__(self) -> None:
        self.pair = (0, 0)

    def vector_progress(self):
        return self.pair


class Pipeline:
    def __init__(self, engine, install, pool, work, stop, session, seen, pull, retire, switch_check, on_idle):
        self.e = engine
        self.install = install
        self.pool = pool
        self.work = work
        self.stop = stop
        self.session = session
        self.seen = seen
        self.pull = pull
        self.retire = retire
        self.switch_check = switch_check
        self.on_idle = on_idle
        self.control = pool.steady
        self.embed = getattr(self.control, "embed", None) or embed_wire.embed_packed
        self.kind = engine.content_kind(getattr(work, "source", "") or "")

        self.events: queue.Queue = queue.Queue()
        self.cv = threading.Condition()
        self.ahead: deque = deque()
        self.ahead_chunks = 0
        self.ended = False
        self.saw_done = False
        self.read_error: BaseException | None = None
        self.quit = False
        self.barrier = False
        self.quiet_since = time.monotonic()

        self.open: deque = deque()
        self.group: list = []
        self.halted = False
        self.fresh: list = []
        # Shared with the senders, under `gate`.
        self.gate = threading.Condition()
        self.planned: deque = deque()
        self.planned_chunks = 0
        self.flying: list[_Request] = []
        self.unlanded = 0
        self.open_gate = False
        self.closed = False
        self.url = ""
        self.width = 64
        self.sharing = False
        self.held = 0
        self.blocked = 0
        self.depth = DEPTH if getattr(self.control, "gpu", True) else 2
        self.max_tokens = MAX_REQUEST_TOKENS if getattr(self.control, "gpu", True) else CPU_REQUEST_TOKENS
        self.epoch = 0
        self.descending = False
        self.limit = backlog_limit(getattr(pool, "host_available_mib", None))
        self.progress = _Progress()
        self.done_total = 0
        self.all_total = 0
        self.timeouts = 0
        self.failures = 0
        self.rest_until = 0.0
        self.burst = 0.0
        self.last_end = 0.0
        self.clean = False
        self.starved = True
        self.meter = [0, 0, 0.0, 0]
        self.page = 0.0
        self.shown = 0.0
        self.embedding = False
        self.idle_since = 0.0
        self.phase = None
        self.ocr_texts: list[str] = []

    # ----- reader -----

    def _halt(self):
        return self.e._halt_reason(self.stop, self.retire, self.switch_check)

    def _read(self) -> None:
        try:
            while not self.quit:
                with self.cv:
                    while not self.quit and (self.ahead_chunks >= AHEAD_CHUNKS or len(self.ahead) >= AHEAD_ARTICLES):
                        self.cv.wait(0.5)
                if self.quit or self.halted:
                    return
                group = self.group = []
                item = self.pull(0.5)
                if item is None:
                    continue
                count = 0
                end = None
                while True:
                    if item is self.e._EXTRACT_DONE or item is self.e._EXTRACT_CLOSED:
                        end = item
                        break
                    prepared = self.e._prepare_article(self.install, self.work, item, self.seen, group)
                    count += len(prepared.inputs)
                    if count >= GROUP_CHUNKS or len(group) >= GROUP_ARTICLES or self.quit:
                        break
                    item = self.pull(0.002)
                    if item is None:
                        break
                self._offer(group)
                self.group = []
                if end is not None:
                    with self.cv:
                        self.ended = True
                        self.saw_done = end is self.e._EXTRACT_DONE
                    self._wake()
                    return
        except BaseException as exc:
            with self.cv:
                self.read_error = exc
            self._wake()

    def _offer(self, group: list) -> None:
        if not group:
            return
        self.e._settle_prepared(self.work, group)
        items = [_Item(prepared, [nomic_token_count(text) for text in prepared.inputs]) for prepared in group]
        with self.cv:
            self.ahead.extend(items)
            self.ahead_chunks += sum(item.size for item in items)
            self.quiet_since = time.monotonic()
        self._wake()

    def wait_drained(self) -> bool:
        """Called by the reader before an event that changes the pass.

        False means the file is being left and the event must not apply.
        """
        self._offer(self.group)
        self.group.clear()
        with self.cv:
            self.barrier = True
            self._wake()
            while self.barrier and not self.quit and not self.halted:
                self.cv.wait(0.2)
            return not (self.quit or self.halted)

    def _wake(self) -> None:
        self.events.put(None)

    # ----- senders -----

    def _limit(self, slot) -> int:
        limit_for = getattr(self.control, "limit_for", None)
        return int(limit_for(slot.tokens)) if limit_for is not None else 0

    def _next(self) -> _Request | None:
        """Take the next request if the server has room. Caller holds the gate."""
        if not self.open_gate or self.blocked or not self.planned or not self.url:
            return None
        if self.store.backlog() >= self.limit:
            self.starved = True
            return None
        slots, limit = self.planned[0]
        if len(self.flying) >= self.depth:
            return None
        if self.sharing:
            now = time.monotonic()
            if now < self.rest_until:
                return None
            if self.burst and now - self.burst >= gpu_share.BURST_SECONDS:
                if self.flying:
                    return None
                self.rest_until = now + gpu_share.rest_after(now - self.burst)
                self.burst = 0.0
                return None
            if not self.burst:
                self.burst = now
            width, budget = min(self.width, SHARED_REQUEST), SHARED_TOKENS
        else:
            width, budget = self.width, self.max_tokens
        if limit:
            width = min(width, max(1, limit // 2))
        if self.flying:
            out = sum(len(other.slots) for other in self.flying)
            caps = [cap for cap in [limit] + [other.limit for other in self.flying] if cap]
            if caps and out + min(width, len(slots)) > min(caps):
                return None
        self.planned.popleft()
        take = min(width, len(slots))
        if self.sharing:
            take = len(cut_requests(slots[:take], take, budget)[0])
        if take < len(slots):
            self.planned.appendleft((slots[take:], limit))
            slots = slots[:take]
        self.planned_chunks -= len(slots)
        # Requests held to a length limit say nothing about the batch size.
        full = not self.sharing and not limit and (
            len(slots) >= width or (len(slots) > 1 and sum(s.tokens for s in slots) > budget // 2)
        )
        request = _Request(slots, self.width, limit, self.url, self.epoch, full)
        if self.flying:
            # Time shared with a request of another kind is not a clean sample.
            for other in self.flying:
                if not (other.full and full) or other.size != self.width:
                    other.mixed = request.mixed = True
        else:
            request.mixed = True
        self.flying.append(request)
        self.unlanded += 1
        return request

    def _send(self) -> None:
        try:
            while True:
                with self.gate:
                    while True:
                        if self.closed:
                            return
                        request = self._next()
                        if request is not None:
                            break
                        if self.open_gate and not self.planned and len(self.flying) < 1:
                            self.starved = True
                        wait = 0.5
                        if self.sharing and not self.flying:
                            left = self.rest_until - time.monotonic()
                            if left > 0:
                                wait = min(wait, left)
                        self.gate.wait(wait)
                request.started = time.monotonic()
                try:
                    request.vectors = self.embed(request.url, [slot.text for slot in request.slots])
                    if len(request.vectors) != len(request.slots):
                        raise RuntimeError(
                            f"embedder returned {len(request.vectors)} vectors for {len(request.slots)} chunks"
                        )
                except BaseException as exc:
                    request.error = exc
                request.ended = time.monotonic()
                with self.gate:
                    self.flying.remove(request)
                    if request.error is not None:
                        # Hold further sends until the failure is handled.
                        self.blocked += 1
                    self.gate.notify_all()
                self.events.put(request)
        finally:
            embed_wire.drop_connection()

    # ----- planning -----

    def _take_ahead(self) -> None:
        with self.cv:
            room = WINDOW_CHUNKS - len(self.fresh)
            while self.ahead and room > 0:
                item = self.ahead.popleft()
                self.ahead_chunks -= item.size
                room -= item.size
                self.open.append(item)
                self.fresh.extend(item.slots)
                self.all_total += item.size
                if item.size:
                    self.page = item.size if not self.page else self.page * 0.999 + item.size * 0.001
            self.cv.notify_all()

    def _sharing(self) -> bool:
        share = getattr(self.control, "share", None)
        return bool(share is not None and share.sharing)

    def _width(self) -> int:
        return max(1, min(MAX_REQUEST, int(self.control.width(self.pool, self.session, self.install, self.e))))

    def _cut(self, slots: list, width: int) -> list:
        """Requests that each stay inside one concurrency limit."""
        out: list = []
        run: list = []
        current = 0
        for slot in slots + [None]:
            limit = self._limit(slot) if slot is not None else -1
            if run and limit != current:
                # Kept whole here. Each request is cut when it is sent.
                size = max(width, current) if current else width
                out.extend((piece, current) for piece in cut_requests(run, size, self.max_tokens))
                run = []
            if slot is not None:
                run.append(slot)
                current = limit
        return out

    def _plan(self, width: int) -> None:
        self._take_ahead()
        if not self.fresh:
            return
        slots, self.fresh = self.fresh, []
        self._note_ocr(slots)
        slots.sort(key=lambda slot: (slot.tokens, len(slot.text)))
        if self.descending:
            slots.reverse()
        self.descending = not self.descending
        pieces = self._cut(slots, width)
        with self.gate:
            self.planned.extend(pieces)
            self.planned_chunks += len(slots)

    def _note_ocr(self, slots) -> None:
        from nomad_turbo.ocr_budget import note_zim_embed_call

        self.ocr_texts.extend(slot.text for slot in slots)
        if len(self.ocr_texts) >= 64:
            note_zim_embed_call(getattr(self.work, "kind", ""), mean_tokens(self.ocr_texts))
            self.ocr_texts = []

    def _capped(self) -> bool:
        # Vectors held behind an unfinished article cannot be stored until
        # that article's other chunks are embedded, so they never block alone.
        return self.store.backlog() >= self.limit

    def _dispatch(self) -> None:
        width = self._width()
        if self.planned_chunks < max(WINDOW_CHUNKS // 2, width * DEPTH):
            self._plan(width)
        if not self.planned:
            return
        resize = getattr(self.control, "wants_resize", None)
        if resize is not None and resize():
            with self.gate:
                self.open_gate = False
            if self.unlanded:
                return
            self.epoch += 1
            self.control.resize(self.pool)
            self._recut(width)
        if not self.pool.urls:
            self.e.require_embedder(self.pool)
            self.epoch += 1
        self._mark(True)
        with self.gate:
            self.url = self.pool.urls[0]
            self.width = width
            self.sharing = self._sharing()
            if not self.sharing:
                self.burst = 0.0
            self.open_gate = True
            self.gate.notify_all()

    def _recut(self, width: int) -> None:
        with self.gate:
            slots = [slot for piece, _limit in self.planned for slot in piece]
            self.planned = deque(self._cut(slots, width))

    def _hold_sends(self) -> None:
        with self.gate:
            self.open_gate = False

    def _mark(self, active: bool) -> None:
        if active == self.embedding:
            return
        from nomad_turbo.ocr_budget import note_embed

        self.embedding = active
        note_embed(active)

    # ----- results -----

    def _land(self, request: _Request) -> None:
        self.unlanded -= 1
        if request.error is not None:
            try:
                self._failed(request)
            finally:
                with self.gate:
                    self.blocked -= 1
            return
        self.timeouts = 0
        self.failures = 0
        for slot, vector in zip(request.slots, request.vectors):
            slot.vector = vector
            slot.item.left -= 1
        count = len(request.slots)
        self.held += count
        self.done_total += count
        finished = self._release()
        self.e._record_live(self.work, count, finished)
        self._measure(request, count)

    def _measure(self, request: _Request, count: int) -> None:
        """Feed the tuner about a second of saturated time at once."""
        gap = request.ended - self.last_end if self.last_end else 0.0
        self.last_end = max(self.last_end, request.ended)
        clean, self.clean = self.clean, request.full and not request.mixed
        if self.sharing:
            self.control.interrupt()
            self.meter = [0, 0, 0.0, 0]
            return
        meter = self.meter
        if meter[3] != request.size:
            self.meter = [0, 0, 0.0, request.size]
            return
        if self.starved or gap <= 0 or not (clean and self.clean):
            # Keep what was counted. The next interval starts clean.
            self.starved = False
            return
        meter[0] += count
        meter[1] += request.tokens
        meter[2] += gap
        if meter[2] >= 1.0:
            self.control.note(request.size, meter[0], meter[1], meter[2], self.kind, self.page)
            self.meter = [0, 0, 0.0, request.size]

    def _requeue(self, slots: list) -> None:
        if not slots:
            return
        pieces = self._cut(sorted(slots, key=lambda slot: slot.tokens), self.width)
        with self.gate:
            self.planned.extendleft(reversed(pieces))
            self.planned_chunks += len(slots)

    def _failed(self, request: _Request) -> None:
        exc = request.error
        self.starved = True
        self.meter = [0, 0, 0.0, 0]
        if self.stop.is_set():
            raise RuntimeError("stopped")
        if self.halted:
            # Leaving this file. Its unfinished articles are read again later.
            return
        if request.epoch != self.epoch:
            # This request died with a server that was already replaced.
            self._requeue(request.slots)
            return
        name = Path(self.work.source).name
        if isinstance(exc, ChunkRejected) and 0 <= exc.index < len(request.slots):
            slot = request.slots[exc.index]
            rest = [other for other in request.slots if other is not slot]
            path = str(slot.item.prepared.article.get("path") or "")
            if isinstance(exc, ChunkTimedOut):
                self.control.failed()
                self.timeouts += 1
                last = self._drop(slot)
                if last:
                    log.warning(
                        "leaving one article of %s (%s) unread. The embedder timed out on it. The next article continues.",
                        name, path,
                    )
                else:
                    self.e._note_bad_chunk(self.work, self.session)
                    log.warning(
                        "skipping one chunk of %s (%s). The embedder timed out on it. The rest of that article continues.",
                        name, path,
                    )
                self._requeue(rest)
                self._release()
                if self.e.embed_timeout_hold(self.timeouts):
                    self.store.drain()
                    raise self.e.EmbedderUnresponsive(self.work.source)
                return
            halves = self._split(slot)
            if halves:
                log.info("%s", self.e.chunk_cut_log(name, path, exc.detail))
                rest = halves + rest
            else:
                if self._drop(slot):
                    log.warning("skipping a chunk of %s (%s) the embedder rejected: %s", name, path, exc.detail)
                else:
                    self.e._note_bad_chunk(self.work, self.session)
                    log.warning("skipping one chunk of %s (%s) the embedder rejected: %s", name, path, exc.detail)
            self._requeue(rest)
            self._release()
            return
        self.control.failed()
        recover = getattr(self.control, "recover", None)
        self.failures += 1
        if not callable(recover) or self.failures > RECOVERIES or not isinstance(exc, Exception):
            raise exc
        log.warning("the embed server failed (%s). Starting it again.", exc)
        self.epoch += 1
        self._requeue(request.slots)
        recover(self.pool, self.stop, exc)
        if self.stop.is_set():
            raise RuntimeError("stopped")
        self._recut(self.width)

    def _split(self, slot: _Slot) -> list:
        halves = halve_text(slot.payload)
        if halves is None:
            return []
        if slot.payload and slot.text.endswith(slot.payload):
            prefix = slot.text[: len(slot.text) - len(slot.payload)]
        else:
            prefix = DOCUMENT_PREFIX
        item = slot.item
        made = [_Slot(item, prefix + half, half, slot.owner, nomic_token_count(prefix + half)) for half in halves]
        index = item.slots.index(slot)
        item.slots[index : index + 1] = made
        item.left += 1
        self.all_total += 1
        _rebuild(item)
        return made

    def _drop(self, slot: _Slot) -> bool:
        item = slot.item
        item.slots.remove(slot)
        item.left -= 1
        self.all_total -= 1
        _rebuild(item)
        article = item.prepared.article
        if not item.slots and (article.get("skip") or "").strip() not in ("read", "parse"):
            article["skip"] = "embed"
            return True
        return False

    def _release(self) -> int:
        ready = []
        while self.open and self.open[0].left == 0:
            item = self.open.popleft()
            vectors = [slot.vector for slot in item.slots]
            self.held -= len(vectors)
            ready.append((item.prepared, vectors))
            # Break the cycle so the article is freed without the collector.
            item.slots = []
        if ready:
            self.store.add(ready)
        return len(ready)

    # ----- loop -----

    def _show(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.shown < 0.25:
            return
        self.shown = now
        self.progress.pair = (self.done_total, self.all_total)
        self.e._publish_flight(self.session, self.work, self.progress)
        phase = (len(self.flying), self.store.backlog() // STORE_CHUNKS, "cap" if self._capped() else "")
        if phase != self.phase:
            self.phase = phase
            self.e._note_embed_phase(phase[0], phase[1], max(1, self.limit // STORE_CHUNKS), phase[2])

    def _empty(self) -> bool:
        return not (self.unlanded or self.planned or self.fresh or self.open or self.ahead)

    def _collect(self, wait: float) -> None:
        try:
            event = self.events.get(timeout=wait) if wait > 0 else self.events.get_nowait()
        except queue.Empty:
            return
        while True:
            if event is not None:
                self._land(event)
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                return

    def _loop(self) -> None:
        while self._halt() is None:
            if self.store.error is not None:
                raise self.store.error
            if self.read_error is not None:
                raise self.read_error
            self._dispatch()
            self._release()
            self._show()
            if self.unlanded:
                self.idle_since = 0.0
                self._collect(0.2)
                continue
            if not self.idle_since:
                self.idle_since = time.monotonic()
            elif time.monotonic() - self.idle_since > 1.0:
                self._mark(False)
            ended = self.ended
            if self._empty():
                if ended:
                    return
                if self.barrier:
                    self.store.drain()
                    with self.cv:
                        self.barrier = False
                        self.cv.notify_all()
                    continue
                if self.on_idle is not None and time.monotonic() - self.quiet_since >= self.e._ZIM_QUIET_SECONDS:
                    self.store.drain()
                    self._mark(False)
                    if self._halt():
                        return
                    self.phase = None
                    if self.on_idle(self.seen):
                        self.quiet_since = time.monotonic()
                        continue
            self._collect(0.05 if self._sharing() else 0.2)

    def _leave(self, reason: str) -> None:
        """Finish what was sent. Stop drops the server instead."""
        self.halted = True
        self._hold_sends()
        while self.unlanded:
            if self.stop.is_set():
                self.e._drop_running_embed(self.pool)
                deadline = time.monotonic() + self.e._STOP_EMBED_WAIT
                while self.unlanded and time.monotonic() < deadline:
                    try:
                        event = self.events.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if event is not None:
                        self.unlanded -= 1
                raise RuntimeError("stopped")
            self._collect(0.2)

    def run(self) -> str:
        self.store = _Store(
            lambda batch: self.e._store_ready(self.install, self.work, self.seen, self.session, batch, self.stop),
            self._wake,
        )
        for _ in range(DEPTH):
            threading.Thread(target=self._send, name="turbo-embed-send", daemon=True).start()
        hook = getattr(self.pull, "barrier", None)
        if isinstance(hook, dict):
            hook["wait"] = self.wait_drained
            hook["leave"] = lambda: self.halted or self.quit
        reader = threading.Thread(target=self._read, name="turbo-prepare", daemon=True)
        reader.start()
        error: BaseException | None = None
        try:
            self._loop()
            reason = self._halt()
            if reason:
                self._leave(reason)
        except Exception as exc:
            error = exc
        finally:
            with self.cv:
                self.quit = True
                self.cv.notify_all()
            with self.gate:
                self.closed = True
                self.gate.notify_all()
            # The caller closes the fingerprint store next, so the reader
            # has to be out of it first.
            reader.join(10 if self.stop.is_set() else 60)
            if isinstance(hook, dict) and not reader.is_alive():
                hook["wait"] = None
                hook["leave"] = None
            try:
                self.store.close()
            except Exception as exc:
                if error is None:
                    error = exc
                elif str(exc) != "stopped":
                    log.error("upsert failed after another error: %s", exc)
            self._mark(False)
            self.control.interrupt()
            try:
                (Path("/dev/shm") / f"nomad-turbo-embed-phase-{os.getpid()}").unlink(missing_ok=True)
            except OSError:
                pass
        if error is not None:
            raise error
        reason = self._halt()
        if reason and not (self.saw_done and self._empty()):
            raise RuntimeError(reason)
        return "done" if self.saw_done else "closed"


def consume(engine, install, pool, work, stop, session, seen, pull, retire=None, switch_check=None, on_idle=None) -> str:
    return Pipeline(engine, install, pool, work, stop, session, seen, pull, retire, switch_check, on_idle).run()
