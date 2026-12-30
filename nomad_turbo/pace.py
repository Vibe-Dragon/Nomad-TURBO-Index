"""Live choice of the embed request size.

Auto tries one neighboring size between two stretches at the current size,
on the same publication and the same page length. Only time when the embed
server had work waiting is counted, so a slow reader or a busy disk is not
blamed on the request size. A neighbor is kept only when it beats both
stretches around it. After a search settles, Auto waits before looking
again, and waits longer each time nothing better turns up.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

# Useful request sizes. Below the floor the server runs dry between
# requests. Above the ceiling requests only queue deeper on the server.
LADDER = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512)
CPU_LADDER = (4, 8, 12, 16, 24, 32, 48, 64)

# Saturated seconds in one stretch.
STRETCH_SECONDS = 8.0
# A neighbor must beat both surrounding stretches by this much.
GAIN = 1.06
# Mean chunk length may differ this much inside one comparison.
LENGTH_TOLERANCE = 0.15
# Wait after a search that found nothing, doubling up to the cap.
REST_SECONDS = 180.0
MAX_REST_SECONDS = 1800.0
FAIL_REST_SECONDS = 300.0


def snap(count: int, ladder=LADDER) -> int:
    """Nearest rung."""
    return min(ladder, key=lambda rung: (abs(rung - int(count)), rung))


def page_band(chunks: float) -> int:
    """Coarse band of page length, in chunks per page."""
    band = 1
    while band * 4 <= chunks:
        band *= 4
    return band


@dataclass
class Stretch:
    size: int
    key: tuple
    chunks: int = 0
    tokens: int = 0
    seconds: float = 0.0

    @property
    def pace(self) -> float:
        return self.chunks / self.seconds if self.seconds > 0 else 0.0

    @property
    def length(self) -> float:
        return self.tokens / self.chunks if self.chunks else 0.0


def alike(left: Stretch, right: Stretch) -> bool:
    if left.key != right.key:
        return False
    low, high = sorted((left.length, right.length))
    return low > 0 and high <= low * (1 + LENGTH_TOLERANCE)


@dataclass
class _Search:
    base: int
    candidate: int
    direction: int
    stretches: list = field(default_factory=list)


class PaceTuner:
    def __init__(self, start: int, *, gpu: bool = True, clock=time.monotonic, stretch: float = STRETCH_SECONDS):
        self.ladder = LADDER if gpu else CPU_LADDER
        self.clock = clock
        self.stretch_seconds = stretch
        self._lock = threading.RLock()
        self.size = snap(start, self.ladder)
        self.auto = True
        self.text = "Watching embed speed before trying another batch size."
        self._search: _Search | None = None
        self._current: Stretch | None = None
        self._tried: set[int] = set()
        self._direction = 1
        self._rest = REST_SECONDS
        self._rest_until = 0.0
        self._no_climb_until = 0.0
        self._key: tuple | None = None
        self._manual_seen: dict[tuple, float] = {}
        if int(start) > self.ladder[-1]:
            self.text = "That batch was larger than the embed server can use. Using a smaller one."

    # The size the next request uses.
    def width(self) -> int:
        with self._lock:
            search = self._search
            if search is not None and len(search.stretches) == 1:
                return search.candidate
            return self.size

    def follow(self, count: int, auto: bool) -> None:
        """Take the user's switch. A manual count resets where Auto starts."""
        with self._lock:
            if auto and not self.auto:
                self.size = snap(count, self.ladder)
                self._reset()
                self._rest_until = 0.0
                self._rest = REST_SECONDS
                self.text = "Watching embed speed before trying another batch size."
            if not auto:
                self._search = None
                if self.auto:
                    self._current = None
            self.auto = bool(auto)

    def _reset(self) -> None:
        self._search = None
        self._current = None
        self._tried = set()

    def _neighbor(self, direction: int) -> int | None:
        index = self.ladder.index(self.size) + direction
        if not 0 <= index < len(self.ladder):
            return None
        return self.ladder[index]

    def interrupt(self) -> None:
        """Conditions changed. Drop the comparison in progress."""
        with self._lock:
            if self._search is not None or self._current is not None:
                self._search = None
                self._current = None

    def failed(self) -> None:
        """The server failed or timed out. Step down now and hold off climbing."""
        with self._lock:
            self._reset()
            now = self.clock()
            self._no_climb_until = now + FAIL_REST_SECONDS
            self._rest_until = now + FAIL_REST_SECONDS / 2
            if not self.auto:
                self.text = "The embed server struggled with this call. A smaller batch is safer."
                return
            self.size = snap(max(self.ladder[0], self.size // 2), self.ladder)
            self.text = "The embed server struggled with this call. Trying a smaller one."

    def note(self, size: int, chunks: int, tokens: int, seconds: float, kind: str, page: float, *, may_climb: bool = True) -> None:
        """Record saturated embed time at one request size."""
        if chunks <= 0 or seconds <= 0:
            return
        with self._lock:
            if self.auto and size != self.width():
                return
            key = (kind, page_band(page))
            if self._key is not None and self._key[0] == kind:
                # A page length hovering on a boundary keeps its band.
                held = self._key[1]
                if held * 0.7 <= page < held * 4 * 1.4:
                    key = self._key
            if self._key is not None and key != self._key:
                if self._search is not None:
                    self.text = "The content changed. Staying at this batch size for now."
                self._reset()
            self._key = key
            if self._current is None or self._current.size != size:
                self._current = Stretch(size, key)
            current = self._current
            current.chunks += chunks
            current.tokens += tokens
            current.seconds += seconds
            if current.seconds < self.stretch_seconds:
                return
            self._current = None
            if self.auto:
                self._advance(current, may_climb)
            else:
                self._advise(current)

    def _advise(self, done: Stretch) -> None:
        low, high = self.ladder[0], self.ladder[-1]
        if done.size > high:
            self.text = f"Batches above {high} chunks only queue on the embed server. {high} or fewer is enough."
            return
        if done.size < low:
            self.text = f"A batch under {low} chunks can leave the embed server idle. You can try a higher count."
            return
        self._manual_seen[(done.key, done.size)] = done.pace
        best = max(
            ((pace, size) for (key, size), pace in self._manual_seen.items() if key == done.key),
            default=(done.pace, done.size),
        )
        if best[1] != done.size and best[0] > done.pace * GAIN:
            self.text = f"{best[1]} chunks was faster on this content."
        else:
            self.text = f"Embedding about {done.pace:.0f} chunks per second at this size."

    def _begin(self, done: Stretch, may_climb: bool) -> None:
        now = self.clock()
        if now < self._rest_until:
            return
        for direction in (self._direction, -self._direction):
            if direction in self._tried:
                continue
            candidate = self._neighbor(direction)
            blocked = direction > 0 and (not may_climb or now < self._no_climb_until)
            if candidate is None or blocked:
                self._tried.add(direction)
                continue
            self._search = _Search(self.size, candidate, direction, [done])
            word = "larger" if direction > 0 else "smaller"
            self.text = f"Comparing this batch with a {word} one ({candidate} chunks)."
            return
        self._tried = set()
        self._rest_until = now + self._rest
        self._rest = min(MAX_REST_SECONDS, self._rest * 2)
        self.text = "This batch size is the fastest found for this content. Staying here."

    def _advance(self, done: Stretch, may_climb: bool) -> None:
        search = self._search
        if search is None:
            self._begin(done, may_climb)
            return
        if not alike(search.stretches[0], done):
            self._search = None
            if done.size == self.size:
                self._begin(done, may_climb)
            return
        search.stretches.append(done)
        if len(search.stretches) < 3:
            return
        self._search = None
        before, trial, after = search.stretches
        if trial.pace > max(before.pace, after.pace) * GAIN:
            self.size = search.candidate
            self._direction = search.direction
            # The way back was just measured.
            self._tried = {-search.direction}
            self._rest = REST_SECONDS
            word = "larger" if search.direction > 0 else "smaller"
            self.text = f"A {word} batch was faster on this content. Using {self.size} chunks."
            return
        self._tried.add(search.direction)
        self._begin(after, may_climb)
