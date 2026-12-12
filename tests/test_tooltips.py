"""Plain-English tips, and the switch that shows them without hovering.

The wording checks read the shared table. The window check builds the real
window the way the schedule tests do, with a temporary config and no live
NOMAD or Qdrant service.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
import unittest
from pathlib import Path

from nomad_turbo.discover import Install
from nomad_turbo.session import Session
from nomad_turbo.tips import SURFACE_TIPS, TIPS

ROOT = Path(__file__).resolve().parents[1]

# A specialist word has to be explained in ordinary words in that same tip.
TERM_EXPLANATIONS = (
    ("chunk", "piece of text"),
    ("vector", "list of numbers"),
    ("segment", "part of the index"),
    ("ingest", "stored-file record"),
    ("hnsw", "search map"),
    ("quantization", "smaller copy"),
    ("gguf", "packed weights"),
    ("float32", "4 bytes"),
    ("uint8", "0 to 255"),
)

# The first sentence has to say what the control does, not open as a definition.
NOT_AN_ACTION = {"a", "an", "the", "off", "on", "this", "it", "when", "if", "while", "that"}


def sentences(text: str) -> list[str]:
    """Split on . ? or ! only when the next character is a space or the end.

    A decimal such as 0.2 stays inside the sentence.
    """
    parts: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        if text[index] in ".?!" and (index + 1 == length or text[index + 1].isspace()):
            piece = text[start : index + 1].strip()
            if piece:
                parts.append(piece)
            start = index + 1
        index += 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def words(sentence: str) -> list[str]:
    return [word for word in sentence.split() if word]


def _referenced_keys(path: Path) -> set[str]:
    return set(re.findall(r'TIPS\["([^"]+)"\]', path.read_text(encoding="utf-8")))


class TooltipWordingTest(unittest.TestCase):
    def test_decimals_do_not_split_a_sentence(self):
        parts = sentences("A low number, such as 0.2, stays with the obvious wording. Done.")
        self.assertEqual(
            parts,
            ["A low number, such as 0.2, stays with the obvious wording.", "Done."],
        )
        temperature = sentences(TIPS["models_temperature"])
        self.assertTrue(any("0.2" in sentence for sentence in temperature))
        self.assertFalse(any(sentence.startswith("2") for sentence in temperature))

    def test_every_shared_tip_is_short_plain_english(self):
        self.assertGreater(len(TIPS), 50)
        for key, tip in TIPS.items():
            self.assertTrue(tip.strip(), key)
            parts = sentences(tip)
            self.assertTrue(parts, key)
            first = words(parts[0])
            self.assertGreaterEqual(len(first), 3, key)
            self.assertNotIn(first[0].strip(".,;:").lower(), NOT_AN_ACTION, key)
            for sentence in parts:
                self.assertLessEqual(len(words(sentence)), 32, f"{key}: {sentence}")
            lowered = tip.lower()
            for term, phrase in TERM_EXPLANATIONS:
                if re.search(rf"\b{term}s?\b", lowered):
                    self.assertIn(phrase, lowered, f"{key} uses {term}")
            for banned in ("this machine", "5060", "softmax", "nucleus"):
                self.assertNotIn(banned, lowered, key)

    def test_the_facts_are_still_in_the_shared_tips(self):
        delete = TIPS["delete"]
        self.assertIn("DELETE", delete)
        self.assertIn("does not start", delete.lower())
        self.assertIn("ZIM", delete)
        self.assertIn("upload", delete.lower())
        rescan = TIPS["rescan"].lower()
        self.assertIn("does not pause nomad", rescan)
        self.assertIn("start indexing", rescan)
        stop = TIPS["stop"]
        self.assertIn("does not delete the index", stop.lower())
        self.assertIn("Manual", stop)
        self.assertIn("not handed back", stop.lower())
        self.assertIn("stock NOMAD", stop)
        slider = TIPS["slider"]
        self.assertIn("next embed call", slider)
        self.assertIn("chunk", slider.lower())
        self.assertIn("not a percent", slider.lower())
        self.assertNotIn("overclock", slider.lower())
        self.assertNotIn("150%", slider)
        self.assertNotIn("10%", slider)
        recommend = TIPS["recommend"]
        self.assertIn("safe call", recommend.lower())
        self.assertIn("start", recommend.lower())
        self.assertIn("not a maximum", recommend.lower())
        self.assertNotIn("overclock", recommend.lower())
        self.assertIn("chunk count", TIPS["usage"].lower())
        auto = TIPS["tune_auto"].lower()
        self.assertIn("article", auto)
        self.assertIn("old top", auto)
        self.assertNotIn("overclock", auto)
        keep = TIPS["keep"]
        self.assertIn("found at Start", keep)
        self.assertIn("Manual", keep)
        self.assertIn("does not start embedding", keep.lower())
        self.assertNotIn("NOMAD embeds again", keep)
        self.assertIn("Experimental", TIPS["parallel_ocr"])
        self.assertIn("pages", TIPS["zim_documents"].lower())
        self.assertIn("already has text", TIPS["ocr_every_pdf"].lower())
        self.assertIn("two threads", TIPS["ocr_worker_max"].lower())
        self.assertIn("next page", TIPS["ocr_worker_max"].lower())
        statistics = TIPS["statistics"].lower()
        self.assertIn("knowledge-base collection", statistics)
        self.assertIn("does not start indexing", statistics)
        self.assertIn("keep indexing", TIPS["then_index"].lower())
        self.assertIn("priority", TIPS["queue"].lower())
        self.assertIn("Chat decides", TIPS["models_think"])
        self.assertIn("assistant", TIPS["models_think_follow"].lower())
        self.assertNotEqual(TIPS["models_think_follow"], TIPS["models_think_on"])
        self.assertNotEqual(TIPS["models_think_on"], TIPS["models_think_off"])
        self.assertNotEqual(TIPS["models_think_follow"], TIPS["models_think_off"])
        for key in ("models_temperature", "models_top_p", "models_top_k", "models_min_p"):
            self.assertIn("empty box", TIPS[key].lower(), key)
        self.assertIn("does not mean 0", TIPS["models_min_p"].lower())
        self.assertIn("picture", TIPS["models_projector"].lower())
        self.assertIn("weights", TIPS["models_gguf"].lower())
        storage = TIPS["qdrant_storage"]
        self.assertIn("DELETE", storage)
        self.assertIn("768", storage)
        self.assertIn("uint8", storage)
        self.assertIn("without hovering", TIPS["show_explanations"].lower())

    def test_every_referenced_tip_is_in_the_table_and_on_a_surface(self):
        used = {key for keys in SURFACE_TIPS.values() for key in keys}
        self.assertEqual(used, set(TIPS))
        for relative in (
            "nomad_turbo/window.py",
            "nomad_turbo/model_page.py",
            "nomad_turbo/host_window.py",
        ):
            for key in _referenced_keys(ROOT / relative):
                self.assertTrue(TIPS[key].strip(), key)
                self.assertIn(key, used, key)
        window = (ROOT / "nomad_turbo" / "window.py").read_text(encoding="utf-8")
        host = (ROOT / "nomad_turbo" / "host_window.py").read_text(encoding="utf-8")
        self.assertIn('label="Show explanations"', window)
        self.assertIn('TIPS["show_explanations"]', window)
        self.assertIn("show_explanations", (ROOT / "nomad_turbo" / "discover.py").read_text(encoding="utf-8"))
        self.assertIn("turbo-explanation", window)
        self.assertIn("turbo-explanation", host)
        self.assertIn("SURFACE_TIPS", window)
        self.assertIn("SURFACE_TIPS", host)


def _install(storage: str) -> Install:
    return Install(
        admin_container="nomad_admin",
        admin_image="project-nomad:test",
        network="nomad",
        redis_host="redis",
        redis_port=6379,
        redis_container="nomad_redis",
        mysql_container="nomad_mysql",
        qdrant_url="http://127.0.0.1:9",
        ollama_image="ollama/ollama:test",
        ollama_container="nomad_ollama",
        models_dir=str(Path(storage) / "models"),
        storage_host=storage,
    )


def _pump(gtk) -> None:
    while gtk.events_pending():
        gtk.main_iteration_do(False)


def _explanation_texts(gtk, widget) -> list[str]:
    """Tip text that is flagged visible down to the window, with no hover."""
    found: list[str] = []

    def walk(current) -> None:
        name = ""
        try:
            name = current.get_name()
        except Exception:
            name = ""
        if name == "turbo-explanation":
            visible = True
            node = current
            while node is not None:
                if not node.get_visible():
                    visible = False
                    break
                parent = node.get_parent()
                if parent is None or parent.get_parent() is None:
                    break
                node = parent
            if visible:
                found.append(current.get_text())
        children = []
        if hasattr(current, "get_children"):
            try:
                children = current.get_children()
            except Exception:
                children = []
        for child in children:
            walk(child)

    walk(widget)
    return found


class VisibleExplanationsTest(unittest.TestCase):
    def test_explanations_default_off_and_a_saved_window_shows_the_same_text(self):
        try:
            import gi

            gi.require_version("Gtk", "3.0")
            from gi.repository import GLib, Gtk
        except Exception as exc:
            self.skipTest(f"gtk import failed: {exc}")
        ready = Gtk.init_check()
        if isinstance(ready, tuple):
            ready = ready[0]
        if not ready:
            self.skipTest("Gtk.init_check failed")
        from nomad_turbo.window import _MemoryLog, _Window

        for _run in range(2):
            self._one_window(Gtk, GLib, _Window, _MemoryLog)

    def _one_window(self, gtk, glib, window_cls, memory_cls) -> None:
        previous_state = os.environ.get("NOMAD_TURBO_STATE")
        previous_config = os.environ.get("NOMAD_TURBO_CONFIG")
        state = tempfile.TemporaryDirectory(prefix="nomad-turbo-tips-")
        os.environ["NOMAD_TURBO_STATE"] = str(Path(state.name) / "state")
        os.environ["NOMAD_TURBO_CONFIG"] = str(Path(state.name) / "config.json")
        app = None
        second = None
        try:
            app = window_cls(_install(state.name), Session(55), memory_cls(), Path(state.name) / "session.log", gtk, glib)
            app.window.set_accept_focus(False)
            app.window.show_all()
            _pump(gtk)
            self.assertEqual(app.explain_check.get_label(), "Show explanations")
            self.assertIn("without hovering", app.explain_check.get_tooltip_text().lower())
            self.assertFalse(app.explain_check.get_active())
            self.assertNotIn(TIPS["start"], _explanation_texts(gtk, app.window))
            self.assertFalse(app.explain_scroll.get_visible())

            app.explain_check.set_active(True)
            _pump(gtk)
            self.assertEqual(app.start_button.get_tooltip_text(), TIPS["start"])
            shown = _explanation_texts(gtk, app.window)
            self.assertIn(TIPS["start"], shown)
            self.assertTrue(app.explain_scroll.get_visible())

            app.stack.set_visible_child_name("settings")
            _pump(gtk)
            shown = _explanation_texts(gtk, app.window)
            self.assertIn(TIPS["parallel_ocr"], shown)
            self.assertEqual(app.parallel_ocr.get_tooltip_text(), TIPS["parallel_ocr"])
            self.assertIn(TIPS["ocr_worker_max"], shown)
            self.assertEqual(app.ocr_worker_scale.get_tooltip_text(), TIPS["ocr_worker_max"])

            app.stack.set_visible_child_name("qdrant")
            _pump(gtk)
            shown = _explanation_texts(gtk, app.window)
            self.assertIn(TIPS["qdrant_apply"], shown)
            self.assertEqual(app.qdrant_apply.get_tooltip_text(), TIPS["qdrant_apply"])
            self.assertIn(TIPS["qdrant_storage"], shown)
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and not app._qdrant_view.get("loaded"):
                _pump(gtk)
                time.sleep(0.05)
            _pump(gtk)

            app.stack.set_visible_child_name("index")
            _pump(gtk)
            self._assert_primary_controls(app)
            self.assertIn(TIPS["start"], _explanation_texts(gtk, app.window))

            app.host_button.set_active(True)
            _pump(gtk)
            self.assertIn(TIPS["host_disk"], _explanation_texts(gtk, app.host_panel.widget))
            self.assertEqual(app.host_panel.cpu_label.get_text(), "CPU")
            app.host_button.set_active(False)
            _pump(gtk)

            app.on_statistics()
            _pump(gtk)
            self.assertIsNotNone(app.statistics_window)
            self.assertIn(TIPS["statistics"], _explanation_texts(gtk, app.statistics_window))
            self.assertEqual(app.statistics_refresh.get_tooltip_text(), TIPS["statistics"])
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and app._statistics_collection is None:
                _pump(gtk)
                time.sleep(0.05)
            app.statistics_window.destroy()
            _pump(gtk)

            saved = Install.from_json(Path(os.environ["NOMAD_TURBO_CONFIG"]).read_text(encoding="utf-8"))
            self.assertTrue(saved.show_explanations)
            second = window_cls(saved, Session(55), memory_cls(), Path(state.name) / "again.log", gtk, glib)
            second.window.set_accept_focus(False)
            second.window.show_all()
            _pump(gtk)
            self.assertTrue(second.explain_check.get_active())
            self.assertIn(TIPS["start"], _explanation_texts(gtk, second.window))
            self.assertEqual(second.start_button.get_tooltip_text(), TIPS["start"])

            app.stack.set_visible_child_name("index")
            app.explain_check.set_active(False)
            _pump(gtk)
            self.assertNotIn(TIPS["start"], _explanation_texts(gtk, app.window))
            self.assertFalse(app.explain_scroll.get_visible())
            self.assertEqual(app.start_button.get_tooltip_text(), TIPS["start"])
            self.assertEqual(app.parallel_ocr.get_tooltip_text(), TIPS["parallel_ocr"])
            self.assertIn("keep indexing", app.then_index_button.get_tooltip_text().lower())
        finally:
            for built in (second, app):
                if built is not None:
                    try:
                        stats = getattr(built, "statistics_window", None)
                        if stats is not None:
                            stats.destroy()
                        built.window.destroy()
                    except Exception:
                        pass
            _pump(gtk)
            if previous_state is None:
                os.environ.pop("NOMAD_TURBO_STATE", None)
            else:
                os.environ["NOMAD_TURBO_STATE"] = previous_state
            if previous_config is None:
                os.environ.pop("NOMAD_TURBO_CONFIG", None)
            else:
                os.environ["NOMAD_TURBO_CONFIG"] = previous_config
            state.cleanup()

    def _assert_primary_controls(self, app) -> None:
        app.rows_ready = True
        app.qdrant_ready = True
        app._buttons("stopped")
        self.assertEqual(
            [child.get_label() for child in app.run_group.get_children()],
            ["Start indexing", "Stop", "Rescan", "Stay on"],
        )
        self.assertEqual(app.measure_button.get_label(), "Measure")
        self.assertEqual(app.then_index_button.get_label(), "Then index")
        self.assertEqual(app.delete_button.get_label(), "Delete index")
        self.assertEqual(app.chunk_entry.get_tooltip_text(), TIPS["slider"])
        self.assertTrue(app.chunk_entry.get_sensitive())
        self.assertTrue(app.start_button.get_sensitive())
        self.assertTrue(app.rescan_button.get_sensitive())
        self.assertEqual(
            [child.get_label() for child in app.repair_actions.get_children()],
            ["Scan", "Start repair", "Stop"],
        )
        self.assertIn(app.parallel_ocr, app.settings_toggles.get_children())
        self.assertIsNotNone(app.ocr_worker_scale)
        self.assertIsNotNone(app.index_combo)
        self.assertIsNotNone(app.ocr_combo)
        self.assertEqual(app.qdrant_apply.get_label(), "Apply")
        self.assertIsNotNone(app.qdrant_storage)
        self.assertEqual(app.model_page.save_button.get_label(), "Save")
        self.assertEqual(app.model_page.install_button.get_label(), "Install")
        self.assertIsNotNone(app.model_page.model_combo)
        self.assertEqual(
            [app.stack.child_get_property(child, "title") for child in app.stack.get_children()],
            ["Index", "Repair", "Settings", "Qdrant", "Models", "Queue", "About"],
        )


if __name__ == "__main__":
    unittest.main()
