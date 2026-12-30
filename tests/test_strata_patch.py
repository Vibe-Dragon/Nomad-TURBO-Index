"""Compatibility with the older loopback bridge. No Ollama and no live bridge."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from nomad_turbo.strata_patch import (
    EMBED_MODEL,
    add_embed_model,
    bridge_serves,
    flag_path,
    kb_enabled,
    route_for,
    set_patch,
)


class BridgeTest(unittest.TestCase):
    def test_without_the_bridge_nothing_is_claimed(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(bridge_serves("http://127.0.0.1:47831/v1", Path(directory) / "none"))

    def test_only_the_bridge_ports_on_loopback_count(self):
        with tempfile.TemporaryDirectory() as directory:
            unit = Path(directory) / "unit"
            unit.write_text("[Unit]\n", encoding="utf-8")
            self.assertTrue(bridge_serves("http://127.0.0.1:47831/v1", unit))
            self.assertFalse(bridge_serves("http://192.0.2.5:47831", unit))
            self.assertFalse(bridge_serves("http://127.0.0.1:1234", unit))


class FlagTest(unittest.TestCase):
    def test_the_switch_writes_and_removes_the_flag(self):
        calls = []

        def runner(command, text, capture_output):
            calls.append(command)
            return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            note = set_patch(True, folder, "nomad_ollama", runner)
            self.assertIn("local embedder", note)
            self.assertTrue(kb_enabled(flag_path(folder)))
            self.assertEqual(calls[0], ["docker", "start", "nomad_ollama"])
            cleared = set_patch(False, folder, "nomad_ollama", runner)
            self.assertIn("off", cleared)
            self.assertFalse(kb_enabled(flag_path(folder)))

    def test_a_failed_start_leaves_the_flag_off(self):
        def runner(command, text, capture_output):
            return type("Result", (), {"returncode": 1, "stdout": "", "stderr": "no such container"})()

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with self.assertRaises(RuntimeError):
                set_patch(True, folder, "nomad_ollama", runner)
            self.assertFalse(kb_enabled(flag_path(folder)))


class RouteTest(unittest.TestCase):
    def test_embeddings_and_the_model_list_are_the_only_special_paths(self):
        self.assertEqual(route_for("/v1/embeddings"), "embed")
        self.assertEqual(route_for("/v1/models"), "models")
        self.assertEqual(route_for("/v1/chat/completions"), "share")

    def test_the_embedder_is_added_once(self):
        body = json.dumps({"object": "list", "data": [{"id": "qwen", "object": "model"}]}).encode()
        once = json.loads(add_embed_model(body))
        twice = json.loads(add_embed_model(json.dumps(once).encode()))
        ids = [row["id"] for row in twice["data"]]
        self.assertEqual(ids, ["qwen", EMBED_MODEL])
