"""Recovery progress. These tests do not pause NOMAD or open the live window."""

import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from nomad_turbo import cli
from nomad_turbo.discover import Install
from nomad_turbo.engine import FileWork, _finalize, recover_paused
from nomad_turbo.recover_progress import CHECKING, REPAIR_HOLD, fraction, status_text

ROOT = Path(__file__).resolve().parents[1]


def _install() -> Install:
    return Install(
        admin_container="admin",
        admin_image="admin",
        network="net",
        redis_host="redis",
        redis_port=6379,
        redis_container="redis",
        mysql_container="mysql",
        qdrant_url="http://127.0.0.1:9",
        ollama_image="ollama",
        ollama_container="ollama",
        models_dir="/models",
        storage_host="/storage",
    )


class RecoverProgressTextTest(unittest.TestCase):
    def test_the_line_counts_file_records_and_names_the_file(self):
        self.assertEqual(status_text({"phase": "checking"}), CHECKING)
        self.assertEqual(
            status_text(
                {
                    "phase": "records",
                    "done": 120,
                    "total": 7467,
                    "file": "/app/storage/zim/a.zim",
                }
            ),
            "Updating file records, 120 of 7467. a.zim",
        )
        self.assertEqual(status_text({"phase": "repair_hold"}), REPAIR_HOLD)
        self.assertIsNone(fraction({"phase": "checking", "total": 0}))
        self.assertEqual(fraction({"phase": "records", "done": 1, "total": 4}), 0.25)
        self.assertEqual(fraction({"phase": "resume", "done": 4, "total": 4}), 1.0)


class RecoverHandoffProgressTest(unittest.TestCase):
    def test_finalize_reports_each_file_before_and_after_the_record_update(self):
        seen = []

        def progress(info):
            seen.append(dict(info))

        files = [
            FileWork(
                host=Path("done.zim"),
                kind="zim",
                source="/app/storage/zim/done.zim",
                chunks=3,
                done=True,
                touched=True,
            ),
            FileWork(
                host=Path("a.zim"),
                kind="zim",
                source="/app/storage/zim/a.zim",
                articles=1,
                chunks=0,
                done=False,
                touched=True,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"NOMAD_TURBO_STATE": tmp}):
                with mock.patch("nomad_turbo.engine.mark_indexed") as marked, mock.patch(
                    "nomad_turbo.engine.mark_pending"
                ), mock.patch("nomad_turbo.engine.queuectl"), mock.patch(
                    "nomad_turbo.engine.set_policy"
                ), mock.patch(
                    "nomad_turbo.engine.ingest_states", return_value={}
                ):
                    partial = _finalize(_install(), "Manual", files, progress=progress)
        self.assertTrue(partial)
        marked.assert_called_once()
        self.assertEqual(seen[0]["done"], 0)
        self.assertEqual(seen[0]["total"], 2)
        self.assertEqual(seen[0]["file"], "/app/storage/zim/done.zim")
        self.assertEqual(seen[-1]["done"], 2)
        self.assertEqual(seen[-1]["file"], "/app/storage/zim/a.zim")
        self.assertEqual([item["phase"] for item in seen], ["records"] * len(seen))

    def test_a_repair_hold_reports_that_embedding_stays_paused(self):
        seen = []
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / "status.json").write_text(json.dumps({"repair_hold": True, "paused_queue": True}))
            with mock.patch.dict(os.environ, {"NOMAD_TURBO_STATE": tmp}):
                resumed = recover_paused(seen.append)
        self.assertFalse(resumed)
        self.assertEqual(seen[-1]["phase"], "repair_hold")


class RecoverLaunchTest(unittest.TestCase):
    def test_a_second_process_does_not_start_another_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / "status.json").write_text(json.dumps({"phase": "off", "paused_queue": True}))
            lock = state / "recover.lock"
            holder = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import fcntl, os, sys, time\n"
                        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o644)\n"
                        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
                        "print('held', flush=True)\n"
                        "time.sleep(8)\n"
                    ),
                    str(lock),
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertEqual(holder.stdout.readline().strip(), "held")
                with mock.patch.dict(os.environ, {"NOMAD_TURBO_STATE": tmp}):
                    with mock.patch("nomad_turbo.engine.recover_paused") as recover, mock.patch.object(
                        cli, "raise_recover_window"
                    ) as raised, mock.patch.object(cli, "write_shortcut"), mock.patch.object(
                        cli, "_notify"
                    ):
                        code = cli.cmd_recover()
                self.assertEqual(code, cli.RECOVER_BUSY)
                recover.assert_not_called()
                raised.assert_called_once()
            finally:
                holder.kill()
                holder.wait(timeout=5)
                if holder.stdout:
                    holder.stdout.close()

    def test_recover_shows_progress_and_does_not_touch_the_live_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / "status.json").write_text(json.dumps({"phase": "off", "paused_queue": True}))
            seen = []

            def fake_recover(progress=None):
                if progress:
                    progress({"phase": "records", "done": 1, "total": 2, "file": "/app/storage/zim/a.zim"})
                seen.append("ran")
                return True

            with mock.patch.dict(os.environ, {"NOMAD_TURBO_STATE": tmp}):
                with mock.patch("nomad_turbo.engine.recover_paused", side_effect=fake_recover), mock.patch(
                    "nomad_turbo.prompt.display_available", return_value=False
                ), mock.patch.object(cli, "write_shortcut"), mock.patch.object(cli, "_notify") as notify:
                    code = cli.cmd_recover()
                self.assertEqual(code, 0)
                self.assertEqual(seen, ["ran"])
                notify.assert_called_once()
                self.assertFalse((state / "recover.pid").exists())
                # The lock is free again, so a later open can recover if needed.
                fd = os.open(state / "recover.lock", os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)

    def test_toggle_raises_the_progress_window_while_recovery_is_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(8)"])
            try:
                (state / "recover.pid").write_text(str(sleeper.pid))
                with mock.patch.dict(os.environ, {"NOMAD_TURBO_STATE": tmp}):
                    with mock.patch.object(cli, "raise_recover_window") as raised, mock.patch.object(
                        cli, "cmd_start"
                    ) as start:
                        code = cli.cmd_toggle()
                self.assertEqual(code, 0)
                raised.assert_called_once()
                start.assert_not_called()
            finally:
                sleeper.kill()
                sleeper.wait(timeout=5)

    def test_closing_the_progress_window_does_not_cancel_recovery(self):
        source = (ROOT / "nomad_turbo" / "recover_progress.py").read_text(encoding="utf-8")
        delete = source.split("def on_delete", 1)[1].split("def on_raise", 1)[0]
        self.assertIn("window.hide()", delete)
        self.assertIn("return True", delete)
        self.assertNotIn("Gtk.main_quit", delete)


if __name__ == "__main__":
    unittest.main()
