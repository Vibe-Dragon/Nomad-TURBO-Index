"""Cluster-order reads and the resume cursor that keeps unstored articles."""

from __future__ import annotations

import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from nomad_turbo.discover import state_dir
from nomad_turbo.engine import (
    FileWork,
    _arm_cluster_order,
    _commit_article,
    _write_checkpoint,
    cluster_extract_args,
)
from nomad_turbo.runtime import start_extract

ROOT = Path(__file__).resolve().parents[1]


def _image() -> str:
    saved = json.loads(Path.home().joinpath(".config/nomad-turbo/config.json").read_text())
    image = str(saved.get("admin_image") or "")
    if not image:
        raise unittest.SkipTest("admin image is not configured")
    return image


class ZimOrderDecisionTest(unittest.TestCase):
    def test_shipped_cluster_order_matches_a_path_walk(self):
        image = _image()
        module = ROOT / "worker" / "zim-order.mjs"
        check = ROOT / "tests" / "zim_order_check.mjs"
        completed = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--pull",
                "never",
                "--network",
                "none",
                "-v",
                f"{module}:/zim-order.mjs:ro",
                "-v",
                f"{check}:/check.mjs:ro",
                "--entrypoint",
                "node",
                image,
                "/check.mjs",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("zim-order ok", completed.stdout)

    def test_a_cluster_resume_keeps_the_prefix_and_records_new_dirents(self):
        import os

        previous = os.environ.get("NOMAD_TURBO_STATE")
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["NOMAD_TURBO_STATE"] = tmp
            try:
                source = "/app/storage/zim/a.zim"
                work = FileWork(host=Path(tmp) / "a.zim", kind="zim", source=source)
                work.path = "Old.html"
                work.articles = 4
                work.dirent = 80
                work.chunks = 10
                _arm_cluster_order(work)
                self.assertTrue(work.cluster_order)
                self.assertFalse(work.prefix_trusted)
                self.assertEqual(work.prefix_dirent, 80)
                self.assertEqual(cluster_extract_args(work)["prefix_dirent"], None)
                self.assertTrue(cluster_extract_args(work)["dirent_bits"].endswith(".dirents"))
                work.prefix_trusted = True
                work.prefix_dirent = 80
                args = cluster_extract_args(work)
                self.assertEqual(args["prefix_dirent"], 80)
                self.assertTrue(args["prefix_trusted"])
                _commit_article(
                    work,
                    set(),
                    None,
                    {"index": 5, "path": "Next.html", "dirent": 91},
                    2,
                    publish=False,
                )
                self.assertEqual(work.dirent, 80)
                self.assertEqual(work.prefix_dirent, 80)
                self.assertEqual(work.path, "Next.html")
                self.assertEqual(work.pending_dirents, [91])
                _commit_article(
                    work,
                    set(),
                    None,
                    {"index": 6, "path": "Low.html", "dirent": 3},
                    1,
                    publish=False,
                )
                _commit_article(
                    work,
                    set(),
                    None,
                    {"index": 7, "path": "Later.html", "dirent": 100},
                    1,
                    publish=True,
                )
                self.assertEqual(work.dirent, 80)
                self.assertEqual(work.articles, 7)
                self.assertEqual(work.pending_dirents, [])
                saved = json.loads(next(state_dir().joinpath("checkpoints").glob("*.json")).read_text())
                self.assertEqual(saved["order"], "cluster")
                self.assertEqual(saved["prefix_dirent"], 80)
                self.assertEqual(saved["dirent"], 80)
                self.assertEqual(saved["path"], "Later.html")
                self.assertEqual(saved["articles"], 7)
                bits = state_dir().joinpath("checkpoints").glob("*.dirents")
                packed = next(bits).read_bytes()
                self.assertEqual(struct.unpack("<II", packed), (91, 100))
                resumed = FileWork(host=Path(tmp) / "a.zim", kind="zim", source=source)
                resumed.path = saved["path"]
                resumed.articles = saved["articles"]
                resumed.dirent = saved["dirent"]
                _arm_cluster_order(resumed)
                self.assertTrue(resumed.prefix_trusted)
                self.assertEqual(resumed.prefix_dirent, 80)
                self.assertEqual(resumed.dirent, 80)
                counted = FileWork(
                    host=Path(tmp) / "a.zim",
                    kind="zim",
                    source=source,
                    articles=4,
                    path=None,
                )
                _arm_cluster_order(counted)
                self.assertFalse(counted.cluster_order)
                counted.zim_pass = "text"
                counted.path = "book.epub"
                _write_checkpoint(counted)
                later = json.loads(next(state_dir().joinpath("checkpoints").glob("*.json")).read_text())
                self.assertNotIn("dirent", later)
                self.assertNotIn("order", later)
            finally:
                if previous is None:
                    os.environ.pop("NOMAD_TURBO_STATE", None)
                else:
                    os.environ["NOMAD_TURBO_STATE"] = previous

    def test_cluster_order_is_on_the_extract_command(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            storage = Path(tmp)
            zim = storage / "zim" / "wiki.zim"
            zim.parent.mkdir()
            zim.write_bytes(b"zim")
            install = _install(str(storage))
            with mock.patch("nomad_turbo.runtime._remove_ours"), mock.patch(
                "nomad_turbo.runtime.subprocess.Popen",
                return_value=mock.Mock(),
            ) as popen:
                start_extract(
                    install,
                    str(zim),
                    0,
                    "Festival.html",
                    9,
                    after_dirent=80,
                    cluster_order=True,
                    prefix_trusted=True,
                    prefix_dirent=80,
                    dirent_bits="/turbo-state/checkpoints/abc.dirents",
                )
            argv = popen.call_args.args[0]
            self.assertIn("--cluster-order", argv)
            self.assertIn("--prefix-trusted", argv)
            self.assertEqual(argv[argv.index("--prefix-dirent") + 1], "80")
            self.assertEqual(argv[argv.index("--dirent-bits") + 1], "/turbo-state/checkpoints/abc.dirents")
            self.assertTrue(any("/app/zim-order.mjs" in item for item in argv))
            self.assertIn("--after-dirent", argv)


def _install(storage: str):
    from nomad_turbo.discover import Install

    return Install(
        admin_container="admin",
        admin_image="nomad:test",
        network="nomad",
        redis_host="redis",
        redis_port=6379,
        redis_container="redis",
        mysql_container="mysql",
        qdrant_url="http://qdrant:6333",
        ollama_image="ollama:test",
        ollama_container="ollama",
        models_dir="/models",
        storage_host=storage,
    )


if __name__ == "__main__":
    unittest.main()
