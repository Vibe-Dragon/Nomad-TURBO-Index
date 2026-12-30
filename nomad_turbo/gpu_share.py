"""Leave room on the GPU for other programs while Turbo indexes.

Turbo keeps its own video memory small, so a chat model can load beside it.
When another compute program is actually working on the same card, Turbo
works in short bursts and rests between them. A model that
is loaded and idle does not slow indexing. When that program goes quiet,
Turbo takes the full pace back.

Activity comes from `nvidia-smi pmon`. A driver or card without per-process
readings only gets the memory rules.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass

log = logging.getLogger("nomad_turbo")

SAMPLE_SECONDS = 1.0
# Other programs' combined share of the card that counts as working.
BUSY_PERCENT = 5
# Samples in a row before Turbo yields. One stray reading is ignored.
BUSY_SAMPLES = 2
# Quiet time before the full pace returns. Covers the gap between chat turns.
QUIET_SECONDS = 12.0
# Share of the time Turbo keeps the card busy while another program works.
SHARED_DUTY = 0.3
# Length of one burst while sharing. Bursts keep the server efficient.
BURST_SECONDS = 0.25
# Longest single rest, so indexing keeps moving.
MAX_REST_SECONDS = 2.0
# Free video memory under which a wide embed server gives memory back.
TIGHT_MIB = 256
TIGHT_SAMPLES = 5


@dataclass(frozen=True)
class GpuProcess:
    pid: int
    kind: str
    busy: int
    mib: int
    name: str


def _number(text: str) -> int:
    try:
        return int(float(text))
    except ValueError:
        return 0


def parse_pmon(text: str, gpu_index: int) -> list[GpuProcess]:
    """Rows of `nvidia-smi pmon -s um`. Columns are found by their header names."""
    header: list[str] = []
    rows: list[GpuProcess] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "#":
            if "pid" in parts:
                header = parts[1:]
            continue
        if not header or len(parts) < len(header) - 1:
            continue
        row = dict(zip(header, parts))
        if _number(row.get("gpu", "-1")) != gpu_index:
            continue
        pid = _number(row.get("pid", ""))
        if pid <= 0:
            continue
        rows.append(
            GpuProcess(pid, row.get("type", ""), _number(row.get("sm", "")), _number(row.get("fb", "")), row.get("command", ""))
        )
    return rows


def others(rows: list[GpuProcess], own: set[int]) -> list[GpuProcess]:
    """Compute programs that are not Turbo's. Desktop graphics are left out."""
    return [row for row in rows if "C" in row.kind and row.pid not in own]


def rest_after(busy_seconds: float, duty: float = SHARED_DUTY) -> float:
    """Pause after a request so requests fill `duty` of the time."""
    if busy_seconds <= 0 or duty >= 1:
        return 0.0
    duty = max(0.05, duty)
    return min(MAX_REST_SECONDS, busy_seconds * (1.0 - duty) / duty)


def _run(command: list[str], timeout: float = 5.0) -> str:
    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        ).stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def container_pid(name: str) -> int:
    return _number(_run(["docker", "inspect", "-f", "{{.State.Pid}}", name]).strip())


def _same_group(pid: int, leader: int) -> bool:
    if pid == leader:
        return True
    try:
        return os.getpgid(pid) == leader
    except OSError:
        return False


class GpuShare:
    """Watches one card on a background thread."""

    def __init__(self, gpu_index: int, *, sampler=None, clock=time.monotonic) -> None:
        self.gpu_index = int(gpu_index)
        self._sampler = sampler or self._sample
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.own_pid = 0
        self.container = ""
        self.sharing = False
        self.neighbor = ""
        self.free_mib: int | None = None
        self.total_mib = 0
        self.own_mib = 0
        self._busy_run = 0
        self._tight_run = 0
        self._last_busy = 0.0
        self._misses = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="turbo-gpu-share", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()

    def attach(self, container: str, pid: int | None = None) -> None:
        """Name the embed server. Until its pid is known, nothing is judged."""
        found = container_pid(container) if pid is None else pid
        with self._lock:
            self.container = container
            self.own_pid = found
            self._tight_run = 0

    def detach(self) -> None:
        with self._lock:
            self.container = ""
            self.own_pid = 0
            self._tight_run = 0

    def tight(self) -> bool:
        """True when the card has stayed nearly full for several samples."""
        return self._tight_run >= TIGHT_SAMPLES

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll()
            except Exception:
                log.debug("could not read GPU activity", exc_info=True)
            # A card that never answers is asked less often.
            self._stop.wait(SAMPLE_SECONDS if self._misses < 5 else 30.0)

    def _sample(self):
        out = _run(
            [
                "nvidia-smi",
                "-i",
                str(self.gpu_index),
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ]
        )
        parts = [part.strip() for part in out.strip().split(",")]
        if len(parts) != 2 or not _number(parts[0]):
            return None
        rows = parse_pmon(_run(["nvidia-smi", "pmon", "-c", "1", "-s", "um", "-i", str(self.gpu_index)]), self.gpu_index)
        return _number(parts[0]), _number(parts[1]), rows

    def _own(self, rows: list[GpuProcess]) -> set[int]:
        own = {self.own_pid, os.getpid()}
        try:
            from nomad_turbo.ocr_engine import gpu_ocr

            proc = getattr(gpu_ocr, "proc", None)
            if proc is not None:
                own.update(row.pid for row in rows if _same_group(row.pid, proc.pid))
        except Exception:
            pass
        return own

    def poll(self) -> None:
        with self._lock:
            before = self.own_pid
        sample = self._sampler()
        if sample is None:
            self._misses += 1
            if self._misses >= 5:
                self.sharing = False
            return
        self._misses = 0
        total, used, rows = sample
        with self._lock:
            self.total_mib = total
            self.free_mib = max(0, total - used)
            if not before or before != self.own_pid:
                return
            own = self._own(rows)
            mine = [row for row in rows if row.pid == before]
            if mine:
                self.own_mib = mine[0].mib
            self._tight_run = self._tight_run + 1 if self.free_mib < TIGHT_MIB else 0
        if rows and not mine:
            # Our server is not visible under that pid. Judging now could
            # mistake Turbo for another program.
            return
        self.judge(others(rows, own))

    def judge(self, neighbors: list[GpuProcess]) -> None:
        now = self._clock()
        load = sum(row.busy for row in neighbors)
        if load >= BUSY_PERCENT:
            self._busy_run += 1
            self._last_busy = now
            if not self.sharing and self._busy_run >= BUSY_SAMPLES:
                self.neighbor = max(neighbors, key=lambda row: row.busy).name or "another program"
                self.sharing = True
                log.info("%s is using the GPU. Turbo is slowing down to share it.", self.neighbor)
            return
        self._busy_run = 0
        if self.sharing and now - self._last_busy >= QUIET_SECONDS:
            self.sharing = False
            log.info("the GPU is free again. Turbo is back to full speed.")
