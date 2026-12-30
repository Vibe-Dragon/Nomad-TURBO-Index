"""Progress shown while a paused embed queue is put back.

The indexing window opens after this finishes. Closing the progress window
does not stop the recovery. A second desktop click raises this window.
"""

from __future__ import annotations

import logging
import signal
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("nomad_turbo")

HEADING = "Putting NOMAD's embed queue back."
HINT = "The indexing window opens when this finishes. Closing this window does not stop it."
CHECKING = "Checking the saved file records."
RESUME = "Resuming NOMAD embedding."
REPAIR_HOLD = "A repair delete may still be running. Embedding stays paused."
FAILED = "Turbo could not put the embed queue back. The log has the error."

Report = Callable[[dict], None]


def file_name(source: str) -> str:
    name = Path(source or "").name
    return name or (source or "")


def status_text(info: dict | None) -> str:
    """One line for the progress window and the headless log."""
    info = info or {}
    phase = str(info.get("phase") or "checking")
    if phase == "repair_hold":
        return REPAIR_HOLD
    if phase == "resume":
        return RESUME
    if phase == "failed":
        return FAILED
    total = int(info.get("total") or 0)
    if phase == "checking" or total <= 0:
        return CHECKING
    done = max(0, int(info.get("done") or 0))
    text = f"Updating file records, {done} of {total}"
    name = file_name(str(info.get("file") or ""))
    if name:
        text += f". {name}"
    return text


def fraction(info: dict | None) -> float | None:
    """Bar position, or None while the count is not known yet."""
    info = info or {}
    phase = str(info.get("phase") or "")
    if phase in ("repair_hold", "failed"):
        return 1.0 if phase == "repair_hold" else None
    if phase == "resume":
        return 1.0
    total = int(info.get("total") or 0)
    if total <= 0:
        return None
    done = max(0, int(info.get("done") or 0))
    return max(0.0, min(1.0, done / total))


def log_report(info: dict) -> None:
    log.info("%s", status_text(info))


def run_with_progress(work: Callable[[Report], int], *, display: bool) -> int:
    """Run recovery. A display gets the progress window. Otherwise the log gets the lines."""
    if not display:
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        return work(log_report)
    try:
        return _run_window(work)
    except Exception:
        log.exception("could not show the recovery progress window")
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        return work(log_report)


def _run_window(work: Callable[[Report], int]) -> int:
    import threading

    import gi

    gi.require_version("Gtk", "3.0")
    from gi.repository import GLib, Gtk

    if not Gtk.init_check():
        raise RuntimeError("gtk could not open the display")

    GLib.set_prgname("nomad-turbo")
    GLib.set_application_name("Nomad TURBO Index")

    window = Gtk.Window(title="Nomad TURBO Index")
    window.set_default_size(480, 160)
    window.set_position(Gtk.WindowPosition.CENTER)
    window.set_keep_above(True)
    window.set_border_width(12)
    try:
        from nomad_turbo.desktop import icon_dir
        from nomad_turbo.icons import write_icons

        icon = write_icons(icon_dir())["indexing"]
        window.set_icon_from_file(str(icon))
    except Exception:
        log.warning("could not set the recovery window icon")

    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    heading = Gtk.Label(label=HEADING)
    heading.set_xalign(0)
    heading.set_line_wrap(True)
    hint = Gtk.Label(label=HINT)
    hint.set_xalign(0)
    hint.set_line_wrap(True)
    hint.set_max_width_chars(56)
    detail = Gtk.Label(label=CHECKING)
    detail.set_xalign(0)
    detail.set_line_wrap(True)
    detail.set_max_width_chars(56)
    bar = Gtk.ProgressBar()
    bar.set_show_text(False)
    bar.pulse()
    for widget in (heading, hint, detail, bar):
        box.pack_start(widget, False, False, 0)
    window.add(box)

    state = {"raise": False, "pulse": True}

    def present() -> None:
        window.show_all()
        window.deiconify()
        window.present()

    def on_delete(*_args) -> bool:
        # Recovery keeps going. The next click shows this window again.
        window.hide()
        return True

    def on_raise(_signum, _frame) -> None:
        state["raise"] = True

    def tick() -> bool:
        if state["raise"]:
            state["raise"] = False
            present()
        if state["pulse"]:
            bar.pulse()
        return True

    def apply(info: dict) -> bool:
        detail.set_text(status_text(info))
        position = fraction(info)
        if position is None:
            state["pulse"] = True
            bar.pulse()
        else:
            state["pulse"] = False
            bar.set_fraction(position)
        return False

    def report(info: dict) -> None:
        GLib.idle_add(apply, dict(info))

    result = {"code": 1}

    def worker() -> None:
        try:
            result["code"] = int(work(report))
        except Exception:
            log.exception("recover failed")
            GLib.idle_add(apply, {"phase": "failed"})
            result["code"] = 1
        finally:
            GLib.idle_add(Gtk.main_quit)

    window.connect("delete-event", on_delete)
    signal.signal(signal.SIGUSR1, on_raise)
    present()
    GLib.timeout_add(200, tick)
    thread = threading.Thread(target=worker, name="turbo-recover", daemon=True)
    thread.start()
    Gtk.main()
    thread.join(timeout=30)
    window.destroy()
    return int(result["code"])
