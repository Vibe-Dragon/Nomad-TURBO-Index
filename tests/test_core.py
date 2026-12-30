import io
import json
import logging
import os
import struct
import tempfile
import unittest
import urllib.error
import zlib
from pathlib import Path

from nomad_turbo.chunking import (
    DOCUMENT_PREFIX,
    MAX_SAFE_TOKENS,
    SAFE_CONTEXT_TOKENS,
    embed_input,
    estimate_tokens,
    fit_embed_inputs,
    split_chunks,
    token_upper_bound,
)
from nomad_turbo.decisions import (
    choose_resume,
    continuation_keep,
    drop_should_wait,
    file_is_embeddable,
    hold_queue_on_exit,
    offsets_are_safe,
    device_is_stalled,
    device_util,
    knowledge_write_hold,
    parse_io_pressure,
    UTIL_SAMPLE_SECONDS,
    WRITE_DEVICE_STALL,
    delete_replaced_edition,
    edition_offered_only,
    partial_row_state,
    policy_after_stop,
    previous_edition_path,
    record_file_finish,
    qdrant_write_held,
    remembered_policy,
    stock_should_continue,
    write_hold,
)
from nomad_turbo.desktop import desktop_text
from nomad_turbo.icons import icon_bytes, write_icons
from nomad_turbo.prompt import ask_gpu_share
from nomad_turbo.store import active_from_cell, collection_action
from nomad_turbo.discover import Install
from nomad_turbo.packing import ArticleFeed, PreparedArticle, embedding_context, prepare_article
from nomad_turbo.runtime import (
    ChunkRejected,
    RuntimeError_,
    collect_embeddings,
    model_blob_from_manifest,
    vectors_from_openai,
    visual_text,
)
from nomad_turbo.slots import (
    SequencePace,
    dedicate_percent,
    embed_call_budget,
    embed_sequences,
    embed_server_shape,
    gpu_overhead_mib,
    host_floor_mib,
    host_slot_limit,
    pick_gpu,
    plan_slots,
    reserve_ratio_from_percent,
    slots_after_measure,
)
from nomad_turbo import store


class DecisionsTest(unittest.TestCase):
    def test_offsets_wait_for_an_idle_queue(self):
        self.assertFalse(offsets_are_safe(4))
        self.assertFalse(offsets_are_safe(1))
        self.assertTrue(offsets_are_safe(0))

    def test_a_startup_failure_does_not_release_the_next_batches(self):
        self.assertTrue(hold_queue_on_exit(False, True))
        self.assertFalse(hold_queue_on_exit(False, False))
        self.assertFalse(hold_queue_on_exit(True, True))

    def test_stop_restores_the_policy_turbo_found(self):
        self.assertEqual(policy_after_stop("Manual", False), "Manual")
        self.assertEqual(policy_after_stop("Manual", True), "Manual")
        self.assertEqual(policy_after_stop("Always", False), "Always")
        self.assertEqual(policy_after_stop("Always", True), "Manual")
        self.assertEqual(policy_after_stop(None, False), "Manual")
        self.assertEqual(policy_after_stop(None, True), "Manual")
        self.assertEqual(policy_after_stop("sometimes", False), "Manual")
        self.assertEqual(remembered_policy("Always"), "Always")
        self.assertEqual(remembered_policy(" Manual "), "Manual")
        self.assertEqual(remembered_policy(""), "Manual")
        self.assertEqual(remembered_policy(None), "Manual")
        self.assertTrue(stock_should_continue("Always"))
        self.assertFalse(stock_should_continue("Manual"))
        self.assertFalse(stock_should_continue(None))

    def test_a_qdrant_write_timeout_holds_the_current_file(self):
        self.assertTrue(qdrant_write_held("qdrant unreachable: timed out"))
        self.assertTrue(qdrant_write_held("qdrant unreachable: The read operation timed out"))
        self.assertFalse(qdrant_write_held("embedder call failed (timed out)"))
        self.assertFalse(qdrant_write_held("extractor exited 1"))
        self.assertFalse(qdrant_write_held("qdrant 400: bad request"))
        self.assertFalse(qdrant_write_held(""))

    def test_a_download_holds_knowledge_base_writes(self):
        self.assertEqual(
            write_hold(
                downloads_pending=True,
                seconds_since_download=0,
                io_some_avg10=0,
                io_full_avg10=0,
            ),
            "download",
        )
        self.assertEqual(
            write_hold(
                downloads_pending=False,
                seconds_since_download=30,
                io_some_avg10=0,
                io_full_avg10=0,
            ),
            "settle",
        )
        self.assertEqual(
            write_hold(
                downloads_pending=False,
                seconds_since_download=120,
                io_some_avg10=0,
                io_full_avg10=0,
            ),
            "",
        )
        self.assertEqual(
            write_hold(
                downloads_pending=False,
                seconds_since_download=None,
                io_some_avg10=10,
                io_full_avg10=50,
            ),
            "",
        )
        self.assertEqual(
            write_hold(
                downloads_pending=True,
                seconds_since_download=0,
                io_some_avg10=90,
                io_full_avg10=90,
            ),
            "download",
        )
        self.assertTrue(drop_should_wait("download", 5000))
        self.assertTrue(drop_should_wait("disk", 10))
        self.assertFalse(drop_should_wait("disk", 600))
        self.assertFalse(drop_should_wait("", 0))
        some, full = parse_io_pressure("some avg10=1.5 avg60=0.0 avg300=0.0 total=1\nfull avg10=9.0 avg60=0.0 avg300=0.0 total=2\n")
        self.assertEqual((some, full), (1.5, 9.0))

    def test_a_write_device_stall_holds_and_library_reads_do_not(self):
        from nomad_turbo.segment_guard import SegmentFacts, segment_upsert_hold

        stalled = write_hold(
            downloads_pending=False,
            seconds_since_download=None,
            io_some_avg10=0,
            io_full_avg10=0,
            write_device_util=WRITE_DEVICE_STALL,
            library_read_busy=False,
        )
        self.assertEqual(stalled, "disk")
        self.assertEqual(
            write_hold(
                downloads_pending=False,
                seconds_since_download=None,
                io_some_avg10=99,
                io_full_avg10=99,
                write_device_util=WRITE_DEVICE_STALL - 0.1,
                library_read_busy=True,
            ),
            "",
        )
        self.assertEqual(
            write_hold(
                downloads_pending=True,
                seconds_since_download=0,
                io_some_avg10=0,
                io_full_avg10=0,
                write_device_util=100,
                library_read_busy=True,
            ),
            "download",
        )
        self.assertEqual(
            write_hold(
                downloads_pending=False,
                seconds_since_download=10,
                io_some_avg10=0,
                io_full_avg10=0,
                write_device_util=100,
            ),
            "settle",
        )
        self.assertIsNone(device_util(None, 1000, 1))
        self.assertIsNone(device_util(0, 1000, UTIL_SAMPLE_SECONDS - 0.01))
        self.assertAlmostEqual(device_util(0, 900, 1), 90.0)
        self.assertFalse(device_is_stalled(None))
        self.assertFalse(device_is_stalled(WRITE_DEVICE_STALL - 0.1))
        self.assertTrue(device_is_stalled(WRITE_DEVICE_STALL))
        cap = 4 * 1024 * 1024 * 1024
        segment = segment_upsert_hold(SegmentFacts(
            largest_plain_vector_bytes=cap + 1,
            largest_plain_disk_bytes=100,
            free_bytes=10**15,
        )).reason
        space = segment_upsert_hold(SegmentFacts(
            largest_plain_vector_bytes=100,
            largest_plain_disk_bytes=4000,
            free_bytes=4000,
        )).reason
        self.assertEqual(segment, "segment")
        self.assertEqual(space, "space")
        self.assertEqual(knowledge_write_hold(segment, "disk"), "segment")
        self.assertEqual(knowledge_write_hold(space, ""), "space")
        self.assertEqual(knowledge_write_hold("", "disk"), "disk")
        self.assertEqual(knowledge_write_hold("", ""), "")

    def test_partial_row_blocks_backfill_without_pretending_it_is_done(self):
        self.assertEqual(partial_row_state(None), "pending_decision")
        self.assertIsNone(partial_row_state("indexed"))

    def test_a_finished_file_is_indexed_and_a_replacement_deletes_only_the_old_path(self):
        class StandIn:
            def __init__(self):
                self.rows = {}
                self.deleted = []

            def mark_indexed(self, path, chunks):
                self.rows[path] = ("indexed", chunks)

            def mark_pending(self, path, chunks):
                self.rows[path] = ("pending_decision", chunks)

            def delete_source_points(self, path):
                self.deleted.append(path)

        new = "/app/storage/zim/based.cooking_en_all_2026-11.zim"
        old = "/app/storage/zim/based.cooking_en_all_2026-08.zim"
        installed = "/app/storage/zim/wiktionary_en_all_nopic_2026-08.zim"
        store = StandIn()
        state = record_file_finish(store, new, done=False, chunks=12, existing_state=None)
        self.assertEqual(state, "pending_decision")
        self.assertEqual(store.rows[new], ("pending_decision", 12))
        state = record_file_finish(
            store, new, done=False, chunks=20, existing_state=store.rows[new][0]
        )
        self.assertEqual(store.rows[new], ("pending_decision", 20))
        state = record_file_finish(store, new, done=True, chunks=40, existing_state="pending_decision")
        self.assertEqual(state, "indexed")
        self.assertEqual(store.rows[new], ("indexed", 40))
        self.assertIsNone(
            record_file_finish(store, new, done=False, chunks=41, existing_state="indexed")
        )
        self.assertEqual(store.rows[new], ("indexed", 40))

        self.assertEqual(previous_edition_path(new, [new, old, installed]), old)
        pending = StandIn()
        pending.rows[old] = ("pending_decision", 5)
        target = delete_replaced_edition(
            pending,
            new_path=new,
            previous_path=old,
            previous_on_disk=False,
            previous_state="pending_decision",
            upsert_in_flight=False,
            offered_only=False,
        )
        self.assertEqual(target, old)
        self.assertEqual(pending.deleted, [old])
        self.assertNotIn(new, pending.deleted)

        missing = StandIn()
        target = delete_replaced_edition(
            missing,
            new_path=new,
            previous_path=old,
            previous_on_disk=False,
            previous_state=None,
            upsert_in_flight=False,
            offered_only=False,
        )
        self.assertEqual(target, old)
        self.assertEqual(missing.deleted, [old])

        busy = StandIn()
        busy.rows[old] = ("pending_decision", 5)
        self.assertIsNone(
            delete_replaced_edition(
                busy,
                new_path=new,
                previous_path=old,
                previous_on_disk=False,
                previous_state="pending_decision",
                upsert_in_flight=True,
                offered_only=False,
            )
        )
        self.assertEqual(busy.deleted, [])

        self.assertTrue(edition_offered_only(installed, "2026-11", False))
        offered = StandIn()
        offered.rows[installed] = ("pending_decision", 76826)
        self.assertIsNone(
            delete_replaced_edition(
                offered,
                new_path=installed,
                previous_path=installed,
                previous_on_disk=True,
                previous_state="pending_decision",
                upsert_in_flight=False,
                offered_only=True,
            )
        )
        self.assertEqual(offered.deleted, [])
        self.assertEqual(offered.rows[installed][0], "pending_decision")

    def test_a_queued_zim_and_a_bundled_sibling_are_indexed_when_they_finish(self):
        import threading
        from types import SimpleNamespace

        import nomad_turbo.engine as engine
        import nomad_turbo.store as store
        from nomad_turbo.discover import Install

        statements: list[str] = []

        def capture_sql(_install, statement):
            statements.append(statement)
            return ""

        install = Install(
            admin_container="nomad-turbo-test",
            admin_image="none",
            network="none",
            redis_host="127.0.0.1",
            redis_port=1,
            redis_container="none",
            mysql_container="none",
            qdrant_url="http://127.0.0.1:9",
            ollama_image="none",
            ollama_container="none",
            models_dir="/tmp",
            storage_host="/tmp",
            dimension=768,
        )
        originals = {
            "sql": store._sql,
            "embed": engine.embed,
            "upsert": engine.upsert,
            "count": engine.count_source,
            "wait": engine._wait_to_write,
            "status": engine._status,
        }
        checkpoints: list[Path] = []
        store._sql = capture_sql
        try:
            store.mark_pending(install, "/app/storage/zim/partial.zim", 4)
            update = statements[-1].split("ON DUPLICATE KEY UPDATE", 1)[1]
            self.assertIn("state='pending_decision'", update)
            statements.clear()
            state = record_file_finish(
                engine._LiveIngest(install),
                "/app/storage/zim/partial.zim",
                done=False,
                chunks=9,
                existing_state="backfill_indexed",
            )
            self.assertEqual(state, "pending_decision")
            update = statements[-1].split("ON DUPLICATE KEY UPDATE", 1)[1]
            self.assertIn("state='pending_decision'", update)
            self.assertNotIn("'indexed'", statements[-1])

            class Lane:
                def owner_busy(self, _owner):
                    return False

            queued_source = "/app/storage/zim/nomad_turbo_finish_probe_2026-11.zim"
            queued = engine.FileWork(
                host=Path("/tmp/nomad-turbo-finish-probe.zim"),
                kind="zim",
                source=queued_source,
                chunks=17,
                zim_pass="queued",
            )
            checkpoints.append(engine._checkpoint_file(queued_source))
            finished: set[str] = set()
            statements.clear()
            engine._finish_queued_zim(install, queued, Lane(), None, finished)
            self.assertTrue(queued.done)
            self.assertIn(queued_source, finished)
            indexed = [
                item
                for item in statements
                if "INSERT INTO kb_ingest_state" in item and "'indexed'" in item and queued_source in item
            ]
            self.assertEqual(len(indexed), 1)
            self.assertIn(", 17,", indexed[0])

            waiting = engine.FileWork(
                host=Path("/tmp/nomad-turbo-finish-waiting.zim"),
                kind="zim",
                source="/app/storage/zim/nomad_turbo_finish_waiting_2026-11.zim",
                chunks=3,
                zim_pass="queued",
                ocr_pending=["A/book.pdf"],
            )
            statements.clear()
            still: set[str] = set()
            engine._finish_queued_zim(install, waiting, Lane(), None, still)
            self.assertFalse(waiting.done)
            self.assertEqual(still, set())
            self.assertFalse(any("'indexed'" in item for item in statements))

            folder = tempfile.TemporaryDirectory(prefix="nomad-turbo-bundle-")
            try:
                root = Path(folder.name)
                primary_host = root / "a.txt"
                sibling_host = root / "b.txt"
                primary_host.write_text("Alpha note about mitochondria and ATP.\n", encoding="utf-8")
                sibling_host.write_text("Beta note about the same cell.\n", encoding="utf-8")
                primary_source = "/app/storage/kb_uploads/nomad-turbo-bundle-a.txt"
                sibling_source = "/app/storage/kb_uploads/nomad-turbo-bundle-b.txt"
                primary = engine.FileWork(host=primary_host, kind="text", source=primary_source)
                sibling = engine.FileWork(host=sibling_host, kind="text", source=sibling_source)
                checkpoints.append(engine._checkpoint_file(primary_source))
                checkpoints.append(engine._checkpoint_file(sibling_source))
                engine.embed = lambda _url, _model, texts: [[0.01] * 768 for _text in texts]
                engine.upsert = lambda _install, _points: None
                engine.count_source = lambda _install, _source: None
                engine._wait_to_write = lambda *_args, **_kwargs: True
                bundled: set[str] = set()
                statements.clear()
                stored = engine._index_text_bundle(
                    install,
                    SimpleNamespace(urls=["http://127.0.0.1:9"], use_gpu=False),
                    primary,
                    threading.Event(),
                    None,
                    None,
                    None,
                    [primary, sibling],
                    bundled,
                    [],
                )
                self.assertTrue(stored)
                self.assertTrue(sibling.done)
                self.assertIn(sibling_source, bundled)
                sibling_rows = [
                    item
                    for item in statements
                    if "INSERT INTO kb_ingest_state" in item and "'indexed'" in item and sibling_source in item
                ]
                self.assertEqual(len(sibling_rows), 1)
                self.assertIn(f", {int(sibling.chunks)},", sibling_rows[0])
                self.assertGreater(int(sibling.chunks), 0)
            finally:
                folder.cleanup()

            rejected = tempfile.TemporaryDirectory(prefix="nomad-turbo-bundle-reject-")
            try:
                root = Path(rejected.name)
                primary_host = root / "c.txt"
                sibling_host = root / "d.txt"
                primary_host.write_text("Gamma note about mitochondria and ATP.\n", encoding="utf-8")
                sibling_host.write_text("Delta note about the same cell.\n", encoding="utf-8")
                primary_source = "/app/storage/kb_uploads/nomad-turbo-bundle-c.txt"
                sibling_source = "/app/storage/kb_uploads/nomad-turbo-bundle-d.txt"
                primary = engine.FileWork(host=primary_host, kind="text", source=primary_source)
                sibling = engine.FileWork(host=sibling_host, kind="text", source=sibling_source)
                checkpoints.append(engine._checkpoint_file(primary_source))
                checkpoints.append(engine._checkpoint_file(sibling_source))
                calls = {"n": 0}

                def rejecting(_url, _model, texts):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise ChunkRejected(0, "bundle did not fit")
                    return [[0.01] * 768 for _text in texts]

                engine.embed = rejecting
                engine._status = lambda **_fields: None
                rejected_done: set[str] = set()
                statements.clear()
                stored = engine._index_text_bundle(
                    install,
                    SimpleNamespace(urls=["http://127.0.0.1:9"], use_gpu=False),
                    primary,
                    threading.Event(),
                    None,
                    None,
                    None,
                    [primary, sibling],
                    rejected_done,
                    [],
                )
                self.assertTrue(stored)
                self.assertGreater(calls["n"], 1)
                self.assertTrue(sibling.done)
                self.assertIn(sibling_source, rejected_done)
                sibling_rows = [
                    item
                    for item in statements
                    if "INSERT INTO kb_ingest_state" in item and "'indexed'" in item and sibling_source in item
                ]
                self.assertEqual(len(sibling_rows), 1)
                self.assertIn(f", {int(sibling.chunks)},", sibling_rows[0])
                self.assertGreater(int(sibling.chunks), 0)
            finally:
                rejected.cleanup()
        finally:
            store._sql = originals["sql"]
            engine.embed = originals["embed"]
            engine.upsert = originals["upsert"]
            engine.count_source = originals["count"]
            engine._wait_to_write = originals["wait"]
            engine._status = originals["status"]
            for path in checkpoints:
                path.unlink(missing_ok=True)

    def test_resume_uses_the_later_offset(self):
        self.assertEqual(choose_resume([500, 1000], 750), 1000)
        self.assertEqual(choose_resume([500], 900), 900)
        self.assertEqual(choose_resume([], None), 0)

    def test_one_continuation_keeps_the_highest_offset(self):
        keep, remove = continuation_keep([("a", 10), ("b", 40), ("c", 40)])
        self.assertEqual(keep, "c")
        self.assertEqual(remove, ["a", "b"])

    def test_stock_file_types_ignore_downloads(self):
        self.assertEqual(file_is_embeddable("wikipedia.zim"), "zim")
        self.assertEqual(file_is_embeddable("notes.md"), "text")
        self.assertIsNone(file_is_embeddable("wikipedia.zim.tmp"))
        self.assertIsNone(file_is_embeddable("table.csv"))


class SlotsTest(unittest.TestCase):
    def test_a_second_sequence_keeps_a_full_context(self):
        self.assertEqual(embed_server_shape(1), (1, 2048))
        self.assertEqual(embed_server_shape(2), (2, 4096))
        self.assertEqual(embed_server_shape(0), (1, 2048))
        self.assertEqual(embed_sequences(False, 16000), 1)
        self.assertEqual(embed_sequences(True, 255), 1)
        self.assertEqual(embed_sequences(True, 256), 2)
        self.assertEqual(embed_sequences(True, 16000), 2)

    def test_long_calls_send_the_server_back_to_one_sequence(self):
        pace = SequencePace()
        for _ in range(6):
            pace.note(1, 40, 8, 0.1)
        self.assertEqual(pace.decision(1, True), (2, "up"))
        self.assertEqual(pace.decision(1, False), (1, ""))
        paced = SequencePace()
        for _ in range(3):
            paced.note(1, 400, 8, 1.0)
            paced.note(2, 400, 8, 2.0)
        self.assertEqual(paced.decision(2, True), (1, "slower"))
        self.assertEqual(paced.decision(2, True), (1, ""))
        missing = SequencePace()
        missing.note(2, 400, 8, 1.0)
        self.assertEqual(missing.decision(2, True), (2, ""))
        once = SequencePace()
        for _ in range(6):
            once.note(1, 40, 8, 0.1)
        self.assertEqual(once.decision(1, True), (2, "up"))
        self.assertEqual(once.decision(1, True), (1, ""))

    def test_three_long_calls_take_one_baseline_then_keep_the_faster_width(self):
        self.assertEqual(embed_server_shape(1), (1, 2048))
        self.assertEqual(embed_server_shape(2), (2, 4096))
        baseline = SequencePace()
        for _ in range(3):
            baseline.note(2, 400, 8, 1.0)
        self.assertEqual(baseline.decision(2, True), (1, "baseline"))
        self.assertEqual(baseline.decision(2, True), (2, ""))
        baseline.mark_resized()
        for _ in range(3):
            baseline.note(1, 400, 8, 2.0)
        self.assertEqual(baseline.decision(1, True), (2, "up"))
        self.assertEqual(baseline.decision(1, True), (1, ""))
        baseline.mark_resized()
        for _ in range(3):
            baseline.note(2, 400, 8, 5.0)
        self.assertEqual(baseline.decision(2, True), (2, ""))
        slower = SequencePace()
        for _ in range(3):
            slower.note(2, 400, 8, 2.0)
        self.assertEqual(slower.decision(2, True), (1, "baseline"))
        slower.mark_resized()
        for _ in range(3):
            slower.note(1, 400, 8, 1.0)
        self.assertEqual(slower.decision(1, True), (1, ""))
        self.assertEqual(slower.decision(1, True), (1, ""))
        for _ in range(3):
            slower.note(1, 40, 8, 1.0)
            slower.note(2, 40, 8, 0.5)
        self.assertEqual(slower.decision(1, True), (1, ""))
        slower.begin_file("appropedia.zim")
        self.assertEqual(slower.decision(1, True), (1, ""))
        slower.begin_file("appropedia.zim")
        self.assertEqual(slower.decision(1, True), (1, ""))
        slower.begin_file("next.zim")
        self.assertEqual(slower.decision(1, True), (1, ""))
        for _ in range(6):
            slower.note(1, 40, 8, 0.1)
        # The width that already won stays. A new file must not reload the server.
        self.assertEqual(slower.decision(1, True), (1, ""))
        self.assertEqual(slower.decision(1, True), (1, ""))

    def test_a_file_change_during_the_baseline_does_not_reload_the_server(self):
        pace = SequencePace()
        pace.begin_file("a.pdf")
        for _ in range(3):
            pace.note(2, 400, 8, 2.0)
        self.assertEqual(pace.decision(2, True), (1, "baseline"))
        pace.mark_resized()
        pace.begin_file("b.pdf")
        self.assertEqual(pace.decision(1, True), (1, ""))
        for _ in range(6):
            pace.note(1, 40, 8, 0.1)
        self.assertEqual(pace.decision(1, True), (1, ""))
        for _ in range(3):
            pace.note(1, 400, 8, 1.0)
        self.assertEqual(pace.decision(1, True), (1, ""))

    def test_a_failed_sequence_restart_restores_the_embedder(self):
        from nomad_turbo.pool import EmbedPool, require_embedder

        pool = EmbedPool.__new__(EmbedPool)
        pool.sequences = 2
        pool.urls = ["http://old"]
        pool.names = ["old"]
        pool._restore_pause = 0
        seen = []

        def stop_all():
            pool.urls.clear()
            pool.names.clear()

        def start_one():
            seen.append(pool.sequences)
            if len(seen) < 3:
                raise RuntimeError("not up yet")
            pool.urls.append("http://back")
            pool.names.append("nomad-turbo-embed")

        pool.stop_all = stop_all
        pool._start_one = start_one
        with self.assertRaises(RuntimeError):
            pool.restart_sequences(1)
        self.assertEqual(seen, [1, 2, 2])
        self.assertEqual(pool.sequences, 2)
        self.assertEqual(pool.urls, ["http://back"])

        empty = EmbedPool.__new__(EmbedPool)
        empty.urls = []

        def bring_back():
            empty.urls.append("http://back")

        empty._start_one = bring_back
        require_embedder(empty)
        self.assertEqual(empty.urls, ["http://back"])
        still = type("Down", (), {"urls": [], "_start_one": lambda self: (_ for _ in ()).throw(RuntimeError("down"))})()
        with self.assertRaises(RuntimeError):
            require_embedder(still)

    def test_the_embed_server_polls_the_card_instead_of_sleeping_between_forwards(self):
        from unittest import mock

        from nomad_turbo.discover import Install
        from nomad_turbo import runtime

        install = Install.__new__(Install)
        install.network = "nomad"
        install.models_dir = "/models"
        install.ollama_image = "ollama/ollama:test"
        install.embed_model = "nomic-embed-text:v1.5"
        commands = []

        def run(cmd, check, capture_output, text):
            commands.append(list(cmd))
            return mock.Mock(returncode=0)

        def check_output(cmd, text):
            self.assertEqual(cmd[:3], ["docker", "port", "nomad-turbo-embed"])
            return "127.0.0.1:32991\n"

        with (
            mock.patch.object(runtime, "embed_model_path", return_value="/models/blob"),
            mock.patch.object(runtime, "_remove_ours"),
            mock.patch.object(runtime.subprocess, "run", side_effect=run),
            mock.patch.object(runtime.subprocess, "check_output", side_effect=check_output),
        ):
            url, name = runtime.start_embedder(install, 0, True, 0, sequences=1)
        self.assertEqual((url, name), ("http://127.0.0.1:32991", "nomad-turbo-embed"))
        self.assertEqual(len(commands), 1)
        cmd = commands[0]
        self.assertEqual(cmd[cmd.index("-np") + 1], "1")
        self.assertEqual(cmd[cmd.index("-b") + 1], "8192")
        self.assertEqual(cmd[cmd.index("-ub") + 1], "8192")
        self.assertEqual(cmd[cmd.index("-c") + 1], "2048")
        self.assertEqual(cmd[cmd.index("--poll") + 1], "100")
        self.assertEqual(cmd[cmd.index("-t") + 1], "1")
        self.assertEqual(cmd[cmd.index("-tb") + 1], "1")
        self.assertIn("--embedding", cmd)
        self.assertNotIn("-lv", cmd)
        self.assertNotIn("--log-opt", cmd)
        self.assertNotIn("GGML_CUDA_DISABLE_GRAPHS=1", cmd)
        self.assertNotIn("GGML_CUDA_GRAPH_OPT=1", cmd)

        commands.clear()
        with (
            mock.patch.object(runtime, "embed_model_path", return_value="/models/blob"),
            mock.patch.object(runtime, "_remove_ours"),
            mock.patch.object(runtime.subprocess, "run", side_effect=run),
            mock.patch.object(runtime.subprocess, "check_output", side_effect=check_output),
        ):
            runtime.start_embedder(install, 0, False, None, sequences=1)
        cpu = commands[0]
        self.assertNotIn("-t", cpu)
        self.assertNotIn("-tb", cpu)
        self.assertEqual(cpu[cpu.index("-ngl") + 1], "0")

    def test_an_older_session_still_records_the_embed_call(self):
        from nomad_turbo.engine import _note_embed_call

        class Older:
            def note_embed_call(self, size, chunks, seconds, ok, kind="", article_size=0):
                self.got = (size, chunks, seconds, ok, kind, article_size)

        older = Older()
        _note_embed_call(older, 61, 61, 0.2, True, "zim", 1000, 400)
        self.assertEqual(older.got, (61, 61, 0.2, True, "zim", 1000))

        class Current:
            def note_embed_call(self, size, chunks, seconds, ok, kind="", article_size=0, tokens=0):
                self.tokens = tokens

        current = Current()
        _note_embed_call(current, 61, 61, 0.2, True, "zim", 1000, 400)
        self.assertEqual(current.tokens, 400)

    def test_reserve_scales_with_whatever_card_is_installed(self):
        small = plan_slots(
            total_mib=8192,
            used_mib=500,
            reserve_ratio=0.45,
            per_slot_mib=1000,
            cpu_count=8,
            max_slots=8,
        )
        large = plan_slots(
            total_mib=24576,
            used_mib=500,
            reserve_ratio=0.45,
            per_slot_mib=1000,
            cpu_count=16,
            max_slots=8,
        )
        self.assertGreater(large.slots, small.slots)
        self.assertLessEqual(large.slots, 8)
        self.assertTrue(small.use_gpu)

    def test_full_card_falls_back_to_cpu(self):
        plan = plan_slots(
            total_mib=8192,
            used_mib=8000,
            reserve_ratio=0.45,
            per_slot_mib=1000,
            cpu_count=8,
            max_slots=8,
        )
        self.assertFalse(plan.use_gpu)
        self.assertGreaterEqual(plan.slots, 1)

    def test_no_gpu(self):
        plan = plan_slots(
            total_mib=0,
            used_mib=0,
            reserve_ratio=0.45,
            per_slot_mib=1000,
            cpu_count=4,
            max_slots=8,
            has_gpu=False,
        )
        self.assertFalse(plan.use_gpu)
        self.assertEqual(plan.slots, 2)

    def test_pick_the_freer_gpu(self):
        chosen = pick_gpu([(0, 8000, 7000), (1, 16000, 1000)])
        self.assertEqual(chosen[0], 1)

    def test_hundred_percent_keeps_overhead_and_uses_the_rest(self):
        total, used, per = 16384, 400, 1000
        full = plan_slots(
            total_mib=total,
            used_mib=used,
            reserve_ratio=0.0,
            per_slot_mib=per,
            cpu_count=2,
            max_slots=64,
        )
        half = plan_slots(
            total_mib=total,
            used_mib=used,
            reserve_ratio=0.45,
            per_slot_mib=per,
            cpu_count=2,
            max_slots=64,
        )
        overhead = gpu_overhead_mib(total)
        budget = total - used - overhead
        self.assertGreater(overhead, 0)
        self.assertEqual(full.slots, min(64, budget // per))
        self.assertGreater(full.slots, half.slots)
        self.assertTrue(full.use_gpu)
        self.assertLessEqual(full.slots * per, budget)
        self.assertIn("100%", full.reason)

    def test_share_percent_round_trip(self):
        self.assertEqual(dedicate_percent(0.45), 55)
        self.assertEqual(reserve_ratio_from_percent(55), 0.45)
        self.assertEqual(reserve_ratio_from_percent(100), 0.0)
        self.assertEqual(dedicate_percent(0.0), 100)
        self.assertEqual(reserve_ratio_from_percent(10), 0.9)

    def test_measure_counts_the_first_process_once(self):
        # overhead for 10000 MiB is 512. Budget is 10000 - 1000 - 512.
        count = slots_after_measure(
            planned=4,
            total_mib=10000,
            used_before_mib=1000,
            used_after_mib=2000,
            reserve_ratio=0.0,
            max_slots=64,
        )
        self.assertEqual(count, 8)

    def test_system_ram_caps_a_wide_gpu_plan(self):
        # A measured GPU copy of 503 MiB would ask for many processes.
        # System RAM still has to hold a 1024 MiB copy of each one.
        plan = plan_slots(
            total_mib=16384,
            used_mib=2000,
            reserve_ratio=0.2,
            per_slot_mib=503,
            cpu_count=12,
            max_slots=64,
            host_total_mib=31239,
            host_available_mib=18000,
            host_per_slot_mib=1024,
        )
        self.assertEqual(host_floor_mib(31239), 7809)
        self.assertEqual(host_slot_limit(31239, 18000, 1024), 9)
        self.assertEqual(plan.slots, 9)
        self.assertIn("system RAM", plan.reason)
        self.assertTrue(plan.use_gpu)

    def test_plenty_of_ram_leaves_the_gpu_plan_alone(self):
        plan = plan_slots(
            total_mib=8192,
            used_mib=0,
            reserve_ratio=0.0,
            per_slot_mib=1000,
            cpu_count=4,
            max_slots=8,
            host_total_mib=128000,
            host_available_mib=100000,
        )
        self.assertGreater(plan.slots, 1)
        self.assertNotIn("system RAM", plan.reason)

    def test_a_full_host_still_keeps_one_process(self):
        plan = plan_slots(
            total_mib=16384,
            used_mib=0,
            reserve_ratio=0.0,
            per_slot_mib=1000,
            cpu_count=8,
            max_slots=64,
            host_total_mib=32000,
            host_available_mib=3000,
        )
        self.assertEqual(plan.slots, 1)
        self.assertIn("system RAM", plan.reason)

    def test_a_forced_count_still_has_to_fit_in_ram(self):
        plan = plan_slots(
            total_mib=16384,
            used_mib=0,
            reserve_ratio=0.0,
            per_slot_mib=1000,
            cpu_count=8,
            max_slots=64,
            forced=40,
            host_total_mib=32000,
            host_available_mib=10000,
        )
        self.assertEqual(plan.slots, 2)
        self.assertIn("config slots", plan.reason)
        self.assertIn("system RAM", plan.reason)

    def test_a_bad_measurement_keeps_the_plan(self):
        self.assertEqual(
            slots_after_measure(
                planned=4,
                total_mib=10000,
                used_before_mib=1000,
                used_after_mib=1000,
                reserve_ratio=0.0,
                max_slots=64,
            ),
            4,
        )

    def test_slider_needs_a_display(self):
        saved = os.environ.copy()
        os.environ.pop("DISPLAY", None)
        os.environ.pop("WAYLAND_DISPLAY", None)
        try:
            status, value = ask_gpu_share(55, lambda _percent: "preview")
        finally:
            os.environ.clear()
            os.environ.update(saved)
        self.assertEqual(status, "unavailable")
        self.assertIsNone(value)


class ChunkTest(unittest.TestCase):
    def test_prefix_is_on_the_vector_input_only(self):
        prefixed, payload = embed_input("Alpha team cache")
        self.assertTrue(prefixed.startswith(DOCUMENT_PREFIX))
        self.assertNotIn(DOCUMENT_PREFIX.strip(), payload)
        self.assertEqual(payload, "Alpha team cache")

    def test_long_text_splits_with_overlap(self):
        text = " ".join(f"word{i}" for i in range(4000))
        parts = split_chunks(text)
        self.assertGreater(len(parts), 1)
        self.assertLessEqual(len(parts[0]), 3000)

    def test_ordinary_english_stays_one_embed_input(self):
        text = ("The quick brown fox jumps over the lazy dog. " * 60).strip()
        pairs = fit_embed_inputs(text)
        self.assertEqual(len(pairs), 1)
        prefixed, payload = pairs[0]
        self.assertTrue(prefixed.startswith(DOCUMENT_PREFIX))
        self.assertNotIn(DOCUMENT_PREFIX.strip(), payload)
        self.assertLessEqual(token_upper_bound(prefixed), SAFE_CONTEXT_TOKENS)

    def test_dense_text_is_split_under_the_context_bound(self):
        text = "α" * 3000
        pairs = fit_embed_inputs(text)
        self.assertGreater(len(pairs), 1)
        payloads = []
        for prefixed, payload in pairs:
            self.assertTrue(prefixed.startswith(DOCUMENT_PREFIX))
            self.assertFalse(payload.startswith(DOCUMENT_PREFIX))
            self.assertLessEqual(token_upper_bound(prefixed), SAFE_CONTEXT_TOKENS)
            payloads.append(payload)
        self.assertEqual("".join(payloads), text)

    def test_a_long_prefix_splits_instead_of_dropping_the_tail(self):
        text = " ".join(f"w{i}" for i in range(800))
        prefix = DOCUMENT_PREFIX + ("Long title " * 20) + "\n"
        pairs = fit_embed_inputs(text, prefix)
        self.assertGreater(len(pairs), 1)
        covered = 0
        for prefixed, payload in pairs:
            self.assertTrue(prefixed.startswith(prefix))
            self.assertTrue(prefixed.endswith(payload))
            self.assertLessEqual(estimate_tokens(prefixed), MAX_SAFE_TOKENS)
            found = text.find(payload, max(0, covered - 400))
            self.assertGreaterEqual(found, 0)
            covered = found + len(payload)
        self.assertEqual(covered, len(text))

    def test_the_heading_line_names_the_section_once(self):
        self.assertEqual(embedding_context("Couscous", "Ingredients"), "Couscous > Ingredients\n")
        self.assertEqual(embedding_context("notes.txt", ""), "notes.txt\n")
        self.assertEqual(embedding_context("notes.txt", "notes.txt"), "notes.txt\n")
        self.assertEqual(embedding_context("  Couscous\n", " Ingredients "), "Couscous > Ingredients\n")
        self.assertEqual(embedding_context("", ""), "")
        long = embedding_context("word " * 200, "Ingredients")
        self.assertLessEqual(len(long.strip()), 400)
        self.assertTrue(long.endswith("\n"))

    def test_a_picture_and_a_note_use_the_file_name_once(self):
        note = prepare_article(
            {"title": "notes.txt", "path": "notes.txt", "sections": [{"heading": "", "text": "rice 4 bags", "level": 2}]},
            "/app/storage/kb_uploads/notes.txt",
            {},
            "doc",
        )
        self.assertEqual(note.inputs, ["search_document: notes.txt\nrice 4 bags"])
        self.assertEqual(note.sections[0].payloads, ["rice 4 bags"])
        picture = prepare_article(
            {"title": "diagram.png", "path": "diagram.png", "kind": "image", "sections": [{"heading": "", "text": "mitosis spindle", "level": 2}]},
            "/app/storage/kb_uploads/diagram.png",
            {},
            "doc",
        )
        self.assertEqual(picture.inputs, ["search_document: diagram.png\nmitosis spindle"])
        self.assertEqual(picture.sections[0].payloads, ["mitosis spindle"])

    def test_a_rejected_chunk_keeps_its_heading(self):
        prepared = prepare_article(
            {
                "title": "Couscous",
                "path": "A",
                "sections": [{"heading": "Ingredients", "text": "lamb " * 80, "level": 2}],
            },
            "/app/storage/zim/a.zim",
            {},
            "doc",
        )
        feed = ArticleFeed()
        feed.add(prepared)
        feed.next_inputs(8)
        kind, path = feed.split_rejected(0)
        self.assertEqual((kind, path), ("split", "A"))
        self.assertGreaterEqual(len(prepared.inputs), 2)
        for model_input in prepared.inputs:
            self.assertTrue(model_input.startswith("search_document: Couscous > Ingredients\n"))
        for payload in prepared.sections[0].payloads:
            self.assertNotIn("Couscous", payload)
            self.assertNotIn("search_document:", payload)

    def test_a_timed_out_article_is_left_unread(self):
        from nomad_turbo.engine import embed_timeout_hold

        prepared = prepare_article(
            {
                "title": "Novel",
                "path": "A/book",
                "index": 1,
                "sections": [{"heading": "", "text": "Once upon a time.", "level": 2}],
            },
            "/app/storage/zim/a.zim",
            {},
            "doc",
        )
        feed = ArticleFeed()
        feed.add(prepared)
        self.assertEqual(len(feed.next_inputs(4)), 1)
        kind, path = feed.drop_claimed(0)
        self.assertEqual((kind, path), ("dropped-last", "A/book"))
        self.assertEqual(prepared.article.get("skip"), "embed")
        self.assertEqual(prepared.inputs, [])
        ready = feed.drain_ready()
        self.assertEqual(len(ready), 1)
        self.assertEqual(ready[0][1], [])
        self.assertFalse(embed_timeout_hold(1))
        self.assertFalse(embed_timeout_hold(2))
        self.assertTrue(embed_timeout_hold(3))


class CollectionTest(unittest.TestCase):
    def test_a_timeout_on_a_live_qdrant_keeps_the_collection(self):
        self.assertEqual(
            collection_action("qdrant unreachable: timed out", None, "nomad_knowledge_base", True),
            "ready",
        )

    def test_a_missing_collection_is_created(self):
        self.assertEqual(collection_action("qdrant 404: not found", None, "nomad_knowledge_base", True), "create")

    def test_a_dead_qdrant_is_not_treated_as_ready(self):
        self.assertEqual(
            collection_action("qdrant unreachable: timed out", None, "nomad_knowledge_base", False),
            "raise",
        )


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def rgba_icon_stats(data: bytes) -> dict:
    """Color type, corner alpha, transparent fraction, and how far the glyph reaches."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AssertionError("not a png")
    pos = 8
    width = height = color = depth = interlace = None
    idat = []
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, depth, color, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk)
        elif kind == b"IDAT":
            idat.append(chunk)
        elif kind == b"IEND":
            break
    if color != 6 or depth != 8 or interlace or not width or not height:
        return {"color": color, "corner": 255, "clear": 0.0, "fill": 0.0}
    raw = zlib.decompress(b"".join(idat))
    stride = width * 4
    prev = bytearray(stride)
    minx, miny, maxx, maxy = width, height, 0, 0
    clear = 0
    corner = 255
    offset = 0
    for y in range(height):
        filt = raw[offset]
        row = bytearray(raw[offset + 1 : offset + 1 + stride])
        offset += stride + 1
        if filt == 1:
            for i in range(stride):
                left = row[i - 4] if i >= 4 else 0
                row[i] = (row[i] + left) & 255
        elif filt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 255
        elif filt == 3:
            for i in range(stride):
                left = row[i - 4] if i >= 4 else 0
                row[i] = (row[i] + ((left + prev[i]) // 2)) & 255
        elif filt == 4:
            for i in range(stride):
                a = row[i - 4] if i >= 4 else 0
                b = prev[i]
                c = prev[i - 4] if i >= 4 else 0
                row[i] = (row[i] + _paeth(a, b, c)) & 255
        elif filt != 0:
            raise AssertionError(f"unknown png filter {filt}")
        if y == 0:
            corner = row[3]
        for x in range(width):
            if row[x * 4 + 3] == 0:
                clear += 1
                continue
            if x < minx:
                minx = x
            if x > maxx:
                maxx = x
            if y < miny:
                miny = y
            if y > maxy:
                maxy = y
        prev = row
    fill = 0.0
    if maxx >= minx:
        fill = max((maxx - minx + 1) / width, (maxy - miny + 1) / height)
    return {"color": color, "corner": corner, "clear": clear / (width * height), "fill": fill}


class IconTest(unittest.TestCase):
    def test_icons_are_png_and_differ(self):
        idle = icon_bytes("idle")
        indexing = icon_bytes("indexing")
        repair = icon_bytes("repair")
        for data in (idle, indexing, repair):
            self.assertTrue(data.startswith(b"\x89PNG"))
        self.assertNotEqual(idle, indexing)
        self.assertNotEqual(indexing, repair)
        self.assertNotEqual(idle, repair)

    def test_legacy_names_keep_the_app_icon(self):
        with tempfile.TemporaryDirectory() as folder:
            written = write_icons(Path(folder))
            fire = icon_bytes("indexing")
            self.assertEqual((Path(folder) / "turbo-on.png").read_bytes(), fire)
            self.assertEqual((Path(folder) / "turbo-off.png").read_bytes(), fire)
            self.assertEqual(written["repair"].read_bytes(), icon_bytes("repair"))

    def test_icons_are_transparent_and_fill_the_tile(self):
        for kind in ("idle", "indexing", "repair"):
            stats = rgba_icon_stats(icon_bytes(kind))
            self.assertEqual(stats["color"], 6, kind)
            self.assertEqual(stats["corner"], 0, kind)
            self.assertGreater(stats["clear"], 0.15, kind)
            self.assertGreaterEqual(stats["fill"], 0.75, kind)

    def test_launcher_names_the_window_class(self):
        text = desktop_text(Path("/tmp/turbo-index.png"), "/usr/local/bin/nomad-turbo toggle")
        self.assertIn("StartupWMClass=nomad-turbo", text)
        self.assertIn("Icon=/tmp/turbo-index.png", text)
        self.assertIn("Exec=/usr/local/bin/nomad-turbo toggle", text)


class VisualReadTest(unittest.TestCase):
    def test_a_failed_ocr_is_not_stored_as_an_empty_document(self):
        self.assertEqual(visual_text(0, "page one"), "page one")
        self.assertEqual(visual_text(0, ""), "")
        self.assertIsNone(visual_text(1, ""))
        self.assertIsNone(visual_text(1, "partial"))


class SpeedTest(unittest.TestCase):
    def test_slider_only_changes_the_call_width(self):
        hardware = dict(gpu_total_mib=8192, host_total_mib=16384, cpu_count=8)
        low = embed_call_budget(10, **hardware)
        high = embed_call_budget(100, **hardware)
        over = embed_call_budget(150, **hardware)
        self.assertLessEqual(low, high)
        self.assertGreater(over, high)
        self.assertGreater(over, embed_call_budget(110, **hardware))
        widths = [embed_call_budget(percent, **hardware) for percent in range(10, 101)]
        self.assertEqual(widths, sorted(widths))

    def test_manifest_names_the_model_blob(self):
        path = model_blob_from_manifest(
            {
                "layers": [
                    {"mediaType": "application/vnd.ollama.image.params", "digest": "sha256:abc"},
                    {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:deadbeef"},
                ]
            }
        )
        self.assertEqual(path, "/root/.ollama/models/blobs/sha256-deadbeef")

    def test_openai_vectors_come_back_in_input_order(self):
        body = {"data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]}
        self.assertEqual(vectors_from_openai(body, 2), [[1.0], [2.0]])
        with self.assertRaises(RuntimeError_):
            vectors_from_openai({"data": [{"index": 0, "embedding": []}]}, 1)
        with self.assertRaises(RuntimeError_):
            vectors_from_openai({"data": [{"index": 0, "embedding": [1.0]}]}, 2)

    def test_prefix_stays_off_the_stored_text(self):
        prepared = prepare_article(
            {
                "title": "Title",
                "path": "A",
                "sections": [
                    {"heading": "H", "text": "body", "level": 2},
                    {"heading": "", "text": "", "level": 2},
                    {"heading": "I", "text": "more", "level": 3},
                ],
            },
            "/app/storage/zim/a.zim",
            {"title": "Wiki"},
            "doc-1",
        )
        self.assertEqual(prepared.section_for_input, [0, 1])
        self.assertEqual(
            prepared.inputs,
            [
                "search_document: Title > H\nbody",
                "search_document: Title > I\nmore",
            ],
        )
        self.assertEqual(prepared.sections[0].payloads, ["body"])
        self.assertEqual(prepared.sections[1].payloads, ["more"])
        self.assertNotIn("search_document:", prepared.sections[0].payloads[0])
        self.assertEqual(prepared.sections[0].meta["source"], "/app/storage/zim/a.zim")
        self.assertEqual(prepared.sections[0].meta["section_title"], "H")
        self.assertEqual(prepared.sections[1].meta["section_level"], 3)
        self.assertIs(prepared.sections[0].meta["active"], True)

    def test_a_stored_point_always_has_the_active_flag(self):
        """NOMAD rewrites every point that is missing this field."""
        self.assertTrue(active_from_cell(None))
        self.assertTrue(active_from_cell(""))
        self.assertTrue(active_from_cell("1"))
        self.assertFalse(active_from_cell("0"))
        self.assertFalse(active_from_cell("1\n0"))
        from nomad_turbo.engine import FileWork, _points_for, _prepare_article

        install = Install(
            admin_container="admin",
            admin_image="admin",
            network="net",
            redis_host="redis",
            redis_port=6379,
            redis_container="redis",
            mysql_container="mysql",
            qdrant_url="http://127.0.0.1:6333",
            ollama_image="ollama",
            ollama_container="ollama",
            models_dir="/models",
            storage_host="/storage",
        )
        work = FileWork(
            host=Path("a.zim"),
            kind="zim",
            source="/app/storage/zim/a.zim",
            point_active=False,
        )
        prepared = _prepare_article(
            install,
            work,
            {"title": "Title", "path": "A", "sections": [{"heading": "", "text": "body", "level": 2}]},
            set(),
        )
        self.assertIs(prepared.sections[0].meta["active"], False)
        off = _points_for(install, [[0.0] * 768], ["body"], prepared.sections[0].meta, 0)
        self.assertIs(off[0]["payload"]["active"], False)
        on_meta = dict(prepared.sections[0].meta)
        on_meta["active"] = True
        on = _points_for(install, [[0.0] * 768], ["body"], on_meta, 0)
        self.assertIs(on[0]["payload"]["active"], True)
        bare = dict(on_meta)
        del bare["active"]
        defaulted = _points_for(install, [[0.0] * 768], ["body"], bare, 0)
        self.assertIs(defaulted[0]["payload"]["active"], True)
        from nomad_turbo.chunking import chunk_text_hash

        self.assertEqual(defaulted[0]["payload"]["text_hash"], chunk_text_hash("body"))
        self.assertEqual(chunk_text_hash("  Body\n\ttext  "), chunk_text_hash("Body text"))
        self.assertEqual(chunk_text_hash("\ufeffhello"), chunk_text_hash("hello"))
        self.assertEqual(chunk_text_hash("a\ufeffb"), chunk_text_hash("a b"))
        self.assertNotEqual(chunk_text_hash("a\x1cb"), chunk_text_hash("a b"))
        self.assertNotEqual(chunk_text_hash("a\x85b"), chunk_text_hash("a b"))
        self.assertEqual(chunk_text_hash("body"), "02083f4579e08a612425c0c1a17ee47add783b94")

    def test_a_partial_article_is_not_emitted(self):
        feed = ArticleFeed()
        feed.add(
            PreparedArticle(
                article={"index": 1, "path": "a"},
                sections=[],
                inputs=["a1", "a2"],
                section_for_input=[0, 0],
            )
        )
        feed.add(
            PreparedArticle(
                article={"index": 2, "path": "b"},
                sections=[],
                inputs=["b1", "b2"],
                section_for_input=[0, 0],
            )
        )
        self.assertEqual(feed.next_inputs(3), ["a1", "a2", "b1"])
        done = feed.push_vectors([[1.0], [2.0], [3.0]])
        self.assertEqual([item.article["path"] for item, _vectors in done], ["a"])
        self.assertEqual(done[0][1], [[1.0], [2.0]])
        self.assertEqual(feed.pending(), 1)
        self.assertEqual(feed.next_inputs(8), ["b2"])
        self.assertEqual(feed.vector_progress(), (1, 2))
        done = feed.push_vectors([[4.0]])
        self.assertEqual([item.article["path"] for item, _vectors in done], ["b"])
        self.assertEqual(feed.pending(), 0)
        self.assertEqual(feed.vector_progress(), (2, 2))

    def test_chunk_progress_is_published_for_a_pdf_and_a_zim(self):
        from nomad_turbo.engine import _publish_flight

        class _Book:
            def __init__(self) -> None:
                self.notes = []
                self.live = []

            def note_flight(self, source, done, total, now=None) -> None:
                self.notes.append((source, done, total))

            def note_live(self, source, chunks, articles, now=None) -> None:
                self.live.append((source, chunks, articles))

        class _Session:
            def __init__(self, book) -> None:
                self._book = book

            def get_book(self):
                return self._book

        class _Work:
            def __init__(self, kind, source) -> None:
                self.kind = kind
                self.source = source

        feed = ArticleFeed()
        feed.add(
            PreparedArticle(
                article={"index": 1, "path": "a"},
                sections=[],
                inputs=["a1", "a2"],
                section_for_input=[0, 0],
            )
        )
        book = _Book()
        session = _Session(book)
        _publish_flight(session, _Work("zim", "a.zim"), feed)
        self.assertEqual(book.notes, [])
        self.assertEqual(book.live, [("a.zim", 0, 0)])
        _publish_flight(session, _Work("pdf", "a.pdf"), feed)
        self.assertEqual(book.notes, [("a.pdf", 0, 2)])
        self.assertEqual(book.live, [("a.zim", 0, 0)])

    def test_a_wide_embed_is_one_tune_sample_and_a_rejected_slice_keeps_earlier_vectors(self):
        import threading
        from unittest import mock

        from nomad_turbo.chunking import DOCUMENT_PREFIX
        from nomad_turbo.engine import EMBED_SLICE, FileWork, _embed_width
        from nomad_turbo.packing import SectionDraft

        def prepared(index: int) -> PreparedArticle:
            payload = f"chunk {index} has enough words to cut in half"
            return PreparedArticle(
                article={"index": index + 1, "path": f"A/{index}"},
                sections=[SectionDraft(meta={}, payloads=[payload])],
                inputs=[DOCUMENT_PREFIX + payload],
                section_for_input=[0],
            )

        width = EMBED_SLICE * 2 + 2
        feed = ArticleFeed()
        for index in range(width):
            feed.add(prepared(index))
        sizes: list[int] = []

        def fake_embed(_url, _model, texts):
            sizes.append(len(texts))
            return [[0.1] for _text in texts]

        install = mock.Mock()
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        session = mock.Mock()
        session.get_book.return_value = None
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        pipe = mock.Mock()
        with mock.patch("nomad_turbo.engine.embed", fake_embed), mock.patch(
            "nomad_turbo.ocr_budget.note_embed"
        ), mock.patch("nomad_turbo.ocr_budget.note_zim_embed_call") as zim_note:
            _embed_width(
                install,
                pool,
                work,
                session,
                feed,
                pipe,
                set(),
                threading.Event(),
                None,
                None,
                width,
            )
        self.assertEqual(sizes, [EMBED_SLICE, EMBED_SLICE, 2])
        self.assertEqual(work.live_chunks, width)
        self.assertEqual(work.live_articles, width)
        self.assertEqual(zim_note.call_count, 1)
        session.note_embed_call.assert_called_once()
        noted = session.note_embed_call.call_args.args
        self.assertEqual(noted[0], width)
        self.assertEqual(noted[1], width)
        self.assertTrue(noted[3])
        pool.note_sequences.assert_called_once()
        self.assertEqual(pipe.submit.call_count, 3)

        rejected = ArticleFeed()
        for index in range(EMBED_SLICE + 1):
            rejected.add(prepared(index))
        rejected_sizes: list[int] = []

        def reject_embed(_url, _model, texts):
            rejected_sizes.append(len(texts))
            if len(rejected_sizes) == 2:
                raise ChunkRejected(0, "input (2177 tokens) is larger than the max context size (2048 tokens)")
            return [[0.1] for _text in texts]

        rejected_work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        rejected_session = mock.Mock()
        rejected_session.get_book.return_value = None
        rejected_pipe = mock.Mock()
        with mock.patch("nomad_turbo.engine.embed", reject_embed), mock.patch(
            "nomad_turbo.ocr_budget.note_embed"
        ), mock.patch("nomad_turbo.ocr_budget.note_zim_embed_call"):
            _embed_width(
                install,
                pool,
                rejected_work,
                rejected_session,
                rejected,
                rejected_pipe,
                set(),
                threading.Event(),
                None,
                None,
                width,
            )
        self.assertEqual(rejected_sizes, [EMBED_SLICE, 1])
        self.assertEqual(rejected_work.live_chunks, EMBED_SLICE)
        self.assertEqual(rejected_work.live_articles, EMBED_SLICE)
        rejected_session.note_embed_call.assert_not_called()
        self.assertEqual(rejected_pipe.submit.call_count, 1)
        self.assertEqual(rejected.pending(), 2)

    def test_the_next_article_is_read_while_the_request_runs(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from unittest import mock

        from nomad_turbo.chunking import DOCUMENT_PREFIX
        from nomad_turbo.engine import FileWork, _Ahead, _embed_width
        from nomad_turbo.packing import SectionDraft

        feed = ArticleFeed()
        feed.add(
            PreparedArticle(
                article={"index": 1, "path": "A"},
                sections=[SectionDraft(meta={}, payloads=["alpha"])],
                inputs=[DOCUMENT_PREFIX + "alpha"],
                section_for_input=[0],
            )
        )
        entered = threading.Event()
        release = threading.Event()

        def fake_embed(_url, _model, texts):
            entered.set()
            self.assertTrue(release.wait(2))
            return [[0.1] for _text in texts]

        def pull(_timeout):
            release.set()
            return {
                "title": "Next",
                "path": "B",
                "index": 2,
                "sections": [{"heading": "", "text": "beta words", "level": 2}],
            }

        install = mock.Mock()
        install.document_prefix = DOCUMENT_PREFIX
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        executor = ThreadPoolExecutor(max_workers=1)
        ahead = _Ahead(pull, install, work, set(), None, threading.Event(), None, None, executor)
        try:
            with mock.patch("nomad_turbo.engine.embed", fake_embed), mock.patch(
                "nomad_turbo.ocr_budget.note_embed"
            ), mock.patch("nomad_turbo.ocr_budget.note_zim_embed_call"):
                _embed_width(
                    install,
                    pool,
                    work,
                    None,
                    feed,
                    mock.Mock(),
                    set(),
                    threading.Event(),
                    None,
                    None,
                    1,
                    ahead,
                )
        finally:
            executor.shutdown(wait=True, cancel_futures=False)
        self.assertTrue(entered.is_set())
        self.assertEqual(feed.pending(), 1)
        self.assertEqual(ahead.items, [])

    def test_a_too_long_chunk_does_not_stack_the_next_batch(self):
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor
        from unittest import mock

        from nomad_turbo.engine import FileWork, _Ahead, _embed_width
        from nomad_turbo.packing import SectionDraft

        width = 4

        def prepared(index: int) -> PreparedArticle:
            return PreparedArticle(
                article={"index": index, "path": f"A/{index}"},
                sections=[SectionDraft(meta={}, payloads=["alpha"])],
                inputs=[DOCUMENT_PREFIX + "alpha"],
                section_for_input=[0],
            )

        feed = ArticleFeed()
        for index in range(width):
            feed.add(prepared(index))
        nxt = {"n": width}

        def pull(_timeout):
            number = nxt["n"]
            nxt["n"] = number + 1
            if number >= width * 2:
                return None
            return {
                "title": "Next",
                "path": f"N/{number}",
                "index": number,
                "sections": [{"heading": "", "text": "beta words", "level": 2}],
            }

        install = mock.Mock()
        install.document_prefix = DOCUMENT_PREFIX
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        executor = ThreadPoolExecutor(max_workers=1)
        ahead = _Ahead(pull, install, work, set(), None, threading.Event(), None, None, executor)

        def reject_embed(_url, _model, _texts):
            deadline = time.monotonic() + 2
            while ahead.chunks() < width and time.monotonic() < deadline:
                time.sleep(0.01)
            raise ChunkRejected(0, "too long")

        try:
            with mock.patch("nomad_turbo.engine.embed", reject_embed), mock.patch(
                "nomad_turbo.ocr_budget.note_embed"
            ), mock.patch("nomad_turbo.ocr_budget.note_zim_embed_call"):
                _embed_width(
                    install,
                    pool,
                    work,
                    None,
                    feed,
                    mock.Mock(),
                    set(),
                    threading.Event(),
                    None,
                    None,
                    width,
                    ahead,
                )
            self.assertEqual(feed.pending(), width + 1)
            self.assertEqual(ahead.chunks(), width)
            self.assertEqual([item.article["path"] for item in ahead.items], [f"N/{index}" for index in range(width, width * 2)])

            def accept_embed(_url, _model, texts):
                return [[0.1] for _text in texts]

            with mock.patch("nomad_turbo.engine.embed", accept_embed), mock.patch(
                "nomad_turbo.ocr_budget.note_embed"
            ), mock.patch("nomad_turbo.ocr_budget.note_zim_embed_call"):
                _embed_width(
                    install,
                    pool,
                    work,
                    None,
                    feed,
                    mock.Mock(),
                    set(),
                    threading.Event(),
                    None,
                    None,
                    width,
                    ahead,
                )
        finally:
            executor.shutdown(wait=True, cancel_futures=False)
        self.assertLessEqual(feed.pending(), width)
        self.assertLessEqual(ahead.chunks(), width)
        self.assertLessEqual(feed.pending() + ahead.chunks(), width * 2)

    def test_stop_drops_the_embed_already_running(self):
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor
        from unittest import mock

        from nomad_turbo.engine import FileWork, _Ahead, _embed_width
        from nomad_turbo.packing import SectionDraft

        def one_chunk(index: int, path: str) -> PreparedArticle:
            return PreparedArticle(
                article={"index": index, "path": path},
                sections=[SectionDraft(meta={}, payloads=["alpha"])],
                inputs=[DOCUMENT_PREFIX + "alpha"],
                section_for_input=[0],
            )

        feed = ArticleFeed()
        feed.add(one_chunk(1, "A"))
        stop = threading.Event()
        release = threading.Event()
        dropped = []
        gave = {"n": 0}

        def fake_embed(_url, _model, _texts):
            self.assertTrue(release.wait(2), "stop left the embed call running")
            raise ConnectionError("connection reset")

        def pull(_timeout):
            gave["n"] += 1
            if gave["n"] == 1:
                return {
                    "title": "Next",
                    "path": "B",
                    "index": 2,
                    "sections": [{"heading": "", "text": "beta words", "level": 2}],
                }
            stop.set()
            return None

        def stop_all():
            dropped.append(1)
            release.set()

        install = mock.Mock()
        install.document_prefix = DOCUMENT_PREFIX
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        pool.stop_all = stop_all
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        executor = ThreadPoolExecutor(max_workers=1)
        ahead = _Ahead(pull, install, work, set(), None, stop, None, None, executor)
        started = time.monotonic()
        try:
            with mock.patch("nomad_turbo.engine.embed", fake_embed), mock.patch(
                "nomad_turbo.ocr_budget.note_embed"
            ), mock.patch("nomad_turbo.ocr_budget.note_zim_embed_call"):
                with self.assertRaises(RuntimeError) as caught:
                    _embed_width(
                        install,
                        pool,
                        work,
                        None,
                        feed,
                        mock.Mock(),
                        set(),
                        stop,
                        None,
                        None,
                        4,
                        ahead,
                    )
        finally:
            release.set()
            executor.shutdown(wait=True, cancel_futures=True)
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(str(caught.exception), "stopped")
        self.assertEqual(dropped, [1])
        self.assertEqual(feed.pending(), 1)
        self.assertEqual([item.article["path"] for item in ahead.items], ["B"])

    def test_stop_keeps_the_next_batch_off_the_feed(self):
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor
        from unittest import mock

        from nomad_turbo.engine import FileWork, _Ahead, _embed_width
        from nomad_turbo.packing import SectionDraft

        feed = ArticleFeed()
        feed.add(
            PreparedArticle(
                article={"index": 1, "path": "A"},
                sections=[SectionDraft(meta={}, payloads=["alpha"])],
                inputs=[DOCUMENT_PREFIX + "alpha"],
                section_for_input=[0],
            )
        )
        stop = threading.Event()
        release = threading.Event()
        gave = {"n": 0}

        def fake_embed(_url, _model, texts):
            self.assertTrue(release.wait(2), "stop left the embed call running")
            return [[0.1] for _text in texts]

        def pull(_timeout):
            gave["n"] += 1
            if gave["n"] == 1:
                return {
                    "title": "Next",
                    "path": "B",
                    "index": 2,
                    "sections": [{"heading": "", "text": "beta words", "level": 2}],
                }
            stop.set()
            return None

        install = mock.Mock()
        install.document_prefix = DOCUMENT_PREFIX
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        pool.stop_all = release.set
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        executor = ThreadPoolExecutor(max_workers=1)
        ahead = _Ahead(pull, install, work, set(), None, stop, None, None, executor)
        pipe = mock.Mock()
        started = time.monotonic()
        try:
            with mock.patch("nomad_turbo.engine.embed", fake_embed), mock.patch(
                "nomad_turbo.ocr_budget.note_embed"
            ), mock.patch("nomad_turbo.ocr_budget.note_zim_embed_call"):
                _embed_width(
                    install,
                    pool,
                    work,
                    None,
                    feed,
                    pipe,
                    set(),
                    stop,
                    None,
                    None,
                    4,
                    ahead,
                )
        finally:
            release.set()
            executor.shutdown(wait=True, cancel_futures=True)
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(pipe.submit.call_count, 1)
        self.assertEqual(feed.pending(), 0)
        self.assertEqual([item.article["path"] for item in ahead.items], ["B"])

    def test_stop_does_not_wait_for_an_embed_that_keeps_running(self):
        import threading
        import time
        from unittest import mock

        from nomad_turbo.engine import FileWork, _consume_articles

        stop = threading.Event()
        release = threading.Event()
        entered = threading.Event()
        finished = threading.Event()
        dropped = []

        def fake_embed(_url, _model, texts):
            entered.set()
            release.wait(3)
            finished.set()
            return [[0.1] for _text in texts]

        def stop_all():
            dropped.append(1)

        def pull(_timeout):
            if pull.once:
                pull.once = False
                return {
                    "title": "Page",
                    "path": "A",
                    "index": 1,
                    "sections": [{"heading": "", "text": "alpha words", "level": 2}],
                }
            return None

        pull.once = True

        def trip():
            if entered.wait(2):
                stop.set()

        threading.Thread(target=trip, daemon=True).start()
        install = mock.Mock()
        install.document_prefix = DOCUMENT_PREFIX
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        pool.stop_all = stop_all
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        started = time.monotonic()
        try:
            with mock.patch("nomad_turbo.engine._next_call_chunks", return_value=1), mock.patch(
                "nomad_turbo.engine._STOP_EMBED_WAIT", 0.05
            ), mock.patch("nomad_turbo.engine.embed", fake_embed), mock.patch(
                "nomad_turbo.ocr_budget.note_embed"
            ), mock.patch("nomad_turbo.ocr_budget.note_zim_embed_call"):
                with self.assertRaises(RuntimeError) as caught:
                    _consume_articles(install, pool, work, stop, None, set(), pull)
        finally:
            release.set()
            finished.wait(2)
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertEqual(str(caught.exception), "stopped")
        self.assertEqual(dropped, [1])

    def _two_chunks(self):
        from nomad_turbo.chunking import DOCUMENT_PREFIX
        from nomad_turbo.packing import SectionDraft

        return ArticleFeed(), PreparedArticle(
            article={"index": 1, "path": "A"},
            sections=[SectionDraft(meta={}, payloads=["alpha", "beta"])],
            inputs=[DOCUMENT_PREFIX + "alpha", DOCUMENT_PREFIX + "beta"],
            section_for_input=[0, 0],
        )

    def _embed_one_failure(self, exc):
        import threading
        from unittest import mock

        from nomad_turbo.chunking import DOCUMENT_PREFIX
        from nomad_turbo.engine import FileWork, _embed_width

        feed, prepared = self._two_chunks()
        feed.add(prepared)
        dropped = []
        released = []
        install = mock.Mock()
        install.document_prefix = DOCUMENT_PREFIX
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        pool.stop_all = lambda: dropped.append(1)
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")

        def fake_embed(_url, _model, _texts):
            raise exc

        with mock.patch("nomad_turbo.engine.embed", fake_embed), mock.patch(
            "nomad_turbo.engine._release_stuck_embed", side_effect=lambda: released.append(1)
        ), mock.patch("nomad_turbo.ocr_budget.note_embed"), mock.patch(
            "nomad_turbo.ocr_budget.note_zim_embed_call"
        ):
            stalled = _embed_width(
                install,
                pool,
                work,
                None,
                feed,
                mock.Mock(),
                set(),
                threading.Event(),
                None,
                None,
                4,
            )
        return stalled, dropped, released, feed, work

    def test_a_child_timeout_skips_one_chunk_and_leaves_the_embedder(self):
        from nomad_turbo.runtime import ChunkTimedOut

        stalled, dropped, released, feed, work = self._embed_one_failure(ChunkTimedOut(0, "embedder timed out"))
        self.assertTrue(stalled)
        self.assertEqual(dropped, [])
        self.assertEqual(released, [])
        self.assertEqual(feed.pending(), 1)
        self.assertEqual(work.bad, 1)

    def test_a_parent_stall_replaces_the_embedder_and_skips_one_chunk(self):
        from nomad_turbo.runtime import WorkloadEmbedStalled

        stalled, dropped, released, feed, work = self._embed_one_failure(
            WorkloadEmbedStalled(0, "embedder did not answer")
        )
        self.assertTrue(stalled)
        self.assertEqual(dropped, [1])
        self.assertEqual(released, [1])
        self.assertEqual(feed.pending(), 1)
        self.assertEqual(work.bad, 1)

    def test_three_parent_stalls_leave_the_file_unfinished(self):
        import threading
        from unittest import mock

        from nomad_turbo.chunking import DOCUMENT_PREFIX
        from nomad_turbo.engine import EmbedderUnresponsive, FileWork, _EXTRACT_DONE, _consume_articles
        from nomad_turbo.runtime import WorkloadEmbedStalled

        dropped = []
        released = []

        def fake_embed(_url, _model, _texts):
            raise WorkloadEmbedStalled(0, "embedder did not answer")

        def pull(_timeout):
            pull.n += 1
            if pull.n == 1:
                return {
                    "title": "Page",
                    "path": "A",
                    "index": 1,
                    "sections": [
                        {"heading": "One", "text": "alpha words here", "level": 2},
                        {"heading": "Two", "text": "beta words here", "level": 2},
                        {"heading": "Three", "text": "gamma words here", "level": 2},
                    ],
                }
            return _EXTRACT_DONE

        pull.n = 0
        install = mock.Mock()
        install.document_prefix = DOCUMENT_PREFIX
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        pool.stop_all = lambda: dropped.append(1)
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        with mock.patch("nomad_turbo.engine._next_call_chunks", return_value=4), mock.patch(
            "nomad_turbo.engine.embed", fake_embed
        ), mock.patch(
            "nomad_turbo.engine._release_stuck_embed", side_effect=lambda: released.append(1)
        ), mock.patch("nomad_turbo.ocr_budget.note_embed"), mock.patch(
            "nomad_turbo.ocr_budget.note_zim_embed_call"
        ):
            with self.assertRaises(EmbedderUnresponsive):
                _consume_articles(install, pool, work, threading.Event(), None, set(), pull)
        self.assertEqual(dropped, [1, 1, 1])
        self.assertEqual(released, [1, 1, 1])
        self.assertFalse(work.done)

    def _bundle_embed_error(self, exc):
        import threading
        from unittest import mock

        from nomad_turbo.chunking import DOCUMENT_PREFIX
        from nomad_turbo.engine import FileWork, _index_text_bundle

        root = Path(self._bundle_dir.name)
        files = []
        for name, text in (("one.txt", "alpha words here"), ("two.txt", "beta words here")):
            path = root / name
            path.write_text(text + "\n", encoding="utf-8")
            files.append(FileWork(host=path, kind="text", source=str(path)))
        dropped = []
        released = []
        indexed = []
        install = mock.Mock()
        install.document_prefix = DOCUMENT_PREFIX
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        pool.stop_all = lambda: dropped.append(1)
        session = mock.Mock()
        session.measuring.return_value = False
        session.index_now.return_value = False

        def fake_embed(_url, _model, _texts):
            raise exc

        def alone(_install, _pool, item, _stop, _session, _retire, _switch):
            indexed.append(item.source)

        with mock.patch("nomad_turbo.engine._next_call_chunks", return_value=8), mock.patch(
            "nomad_turbo.engine._skip_stored_plain", return_value=False
        ), mock.patch("nomad_turbo.engine._begin_plain_embed"), mock.patch(
            "nomad_turbo.engine._index_plain", side_effect=alone
        ), mock.patch("nomad_turbo.engine.embed", fake_embed), mock.patch(
            "nomad_turbo.engine._release_stuck_embed", side_effect=lambda: released.append(1)
        ), mock.patch("nomad_turbo.ocr_budget.note_embed"):
            bundled = _index_text_bundle(
                install,
                pool,
                files[0],
                threading.Event(),
                session,
                None,
                None,
                files,
                set(),
                [],
            )
        return bundled, dropped, released, indexed, [item.source for item in files]

    def test_a_rejected_bundle_does_not_restart_the_embedder(self):
        import tempfile

        from nomad_turbo.runtime import ChunkRejected

        self._bundle_dir = tempfile.TemporaryDirectory(prefix="nomad-turbo-bundle-")
        self.addCleanup(self._bundle_dir.cleanup)
        bundled, dropped, released, indexed, sources = self._bundle_embed_error(ChunkRejected(0, "too long"))
        self.assertTrue(bundled)
        self.assertEqual(dropped, [])
        self.assertEqual(released, [])
        self.assertEqual(indexed, sources)

    def test_a_stalled_bundle_restarts_then_indexes_files_alone(self):
        import tempfile

        from nomad_turbo.runtime import WorkloadEmbedStalled

        self._bundle_dir = tempfile.TemporaryDirectory(prefix="nomad-turbo-bundle-")
        self.addCleanup(self._bundle_dir.cleanup)
        bundled, dropped, released, indexed, sources = self._bundle_embed_error(
            WorkloadEmbedStalled(0, "embedder did not answer")
        )
        self.assertTrue(bundled)
        self.assertEqual(dropped, [1])
        self.assertEqual(released, [1])
        self.assertEqual(indexed, sources)

    def test_stop_leaves_the_rest_of_a_slice_unwritten(self):
        import threading
        from unittest import mock

        from nomad_turbo.engine import FileWork, _store_ready
        from nomad_turbo.packing import SectionDraft

        stop = threading.Event()
        calls = []

        def fake_request(url, payload=None, timeout=60, method=None):
            self.assertIn("/points?wait=true", url)
            calls.append(payload["points"])
            stop.set()
            return {}

        payloads = [f"chunk {index} words" for index in range(129)]
        prepared = PreparedArticle(
            article={"index": 1, "path": "A/1", "title": "T"},
            sections=[
                SectionDraft(
                    meta={
                        "source": "/app/storage/zim/a.zim",
                        "article_path": "A/1",
                        "section_title": "body",
                        "full_title": "T",
                        "article_title": "T",
                        "active": True,
                    },
                    payloads=list(payloads),
                )
            ],
            inputs=[DOCUMENT_PREFIX + text for text in payloads],
            section_for_input=[0] * len(payloads),
        )
        install = mock.Mock()
        install.dimension = 1
        install.embed_model = "nomic"
        install.qdrant_url = "http://127.0.0.1:9"
        install.collection = "nomad_knowledge_base"
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        checkpoints = []
        original = store._request
        store._request = fake_request
        try:
            with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
                os.environ, {"NOMAD_TURBO_STATE": tmp}
            ), mock.patch("nomad_turbo.engine._wait_to_write", return_value=True), mock.patch(
                "nomad_turbo.engine._write_checkpoint",
                side_effect=lambda work: checkpoints.append(work.articles),
            ):
                with self.assertRaises(RuntimeError) as caught:
                    _store_ready(
                        install,
                        work,
                        set(),
                        None,
                        [(prepared, [[0.1] for _text in payloads])],
                        stop,
                    )
        finally:
            store._request = original
        self.assertEqual(str(caught.exception), "stopped")
        self.assertEqual([len(batch) for batch in calls], [128])
        self.assertEqual(checkpoints, [])

    def test_upsert_sends_128_points_at_a_time(self):
        install = Install(
            admin_container="admin",
            admin_image="admin",
            network="net",
            redis_host="redis",
            redis_port=6379,
            redis_container="redis",
            mysql_container="mysql",
            qdrant_url="http://127.0.0.1:6333",
            ollama_image="ollama",
            ollama_container="ollama",
            models_dir="/models",
            storage_host="/storage",
        )
        calls = []

        def fake_request(url, payload=None, timeout=60, method=None):
            self.assertIn("/points?wait=true", url)
            self.assertEqual(method, "PUT")
            calls.append(payload["points"])
            return {}

        original = store._request
        store._request = fake_request
        try:
            store.upsert(install, [{"id": index} for index in range(129)])
        finally:
            store._request = original
        self.assertEqual([len(batch) for batch in calls], [128, 1])

    def test_a_timed_out_qdrant_write_is_tried_again(self):
        self.assertTrue(store.store_write_again("qdrant unreachable: timed out", 0))
        self.assertTrue(store.store_write_again("qdrant unreachable: timed out", 1))
        self.assertFalse(store.store_write_again("qdrant unreachable: timed out", 2))
        self.assertFalse(store.store_write_again("qdrant 400: bad request", 0))

    def test_a_failed_point_count_is_written_to_the_log(self):
        install = Install(
            admin_container="admin",
            admin_image="admin",
            network="net",
            redis_host="redis",
            redis_port=6379,
            redis_container="redis",
            mysql_container="mysql",
            qdrant_url="http://127.0.0.1:6333",
            ollama_image="ollama",
            ollama_container="ollama",
            models_dir="/models",
            storage_host="/storage",
        )
        original = store._request

        def explode(*_args, **_kwargs):
            raise store.StoreError("qdrant unreachable: timed out")

        store._request = explode
        try:
            with self.assertLogs("nomad_turbo", level="WARNING") as caught:
                self.assertIsNone(store.count_source(install, "library/file.zim"))
        finally:
            store._request = original
        self.assertIn("Qdrant problem while indexing:", "\n".join(caught.output))
        self.assertIn("could not count points", "\n".join(caught.output))
        self.assertIn("timed out", "\n".join(caught.output))

    def test_a_point_count_is_exact(self):
        install = Install(
            admin_container="admin",
            admin_image="admin",
            network="net",
            redis_host="redis",
            redis_port=6379,
            redis_container="redis",
            mysql_container="mysql",
            qdrant_url="http://127.0.0.1:6333",
            ollama_image="ollama",
            ollama_container="ollama",
            models_dir="/models",
            storage_host="/storage",
            collection="nomad_knowledge_base",
        )
        seen = {}

        def fake_request(url, payload=None, timeout=60, method=None):
            seen["url"] = url
            seen["payload"] = payload
            seen["timeout"] = timeout
            return {"result": {"count": 0}}

        original = store._request
        store._request = fake_request
        try:
            self.assertEqual(store.count_source(install, "/app/storage/kb_uploads/a.md"), 0)
        finally:
            store._request = original
        self.assertIn("/points/count", seen["url"])
        self.assertTrue(seen["payload"]["exact"])
        self.assertEqual(seen["payload"]["filter"]["must"][0]["match"]["value"], "/app/storage/kb_uploads/a.md")

    def test_an_existing_collection_still_gets_keyword_indexes(self):
        install = Install(
            admin_container="admin",
            admin_image="admin",
            network="net",
            redis_host="redis",
            redis_port=6379,
            redis_container="redis",
            mysql_container="mysql",
            qdrant_url="http://127.0.0.1:6333",
            ollama_image="ollama",
            ollama_container="ollama",
            models_dir="/models",
            storage_host="/storage",
            collection="nomad_knowledge_base",
        )
        calls = []

        def fake_request(url, payload=None, timeout=60, method=None):
            calls.append((method, url, payload))
            if url.endswith("/index"):
                if payload["field_name"] == "source":
                    raise store.StoreError("qdrant 400: Field source already has an index")
                return {"result": True}
            return {"result": {"config": {"optimizer_config": {"max_segment_size": 4 * 1024 * 1024}}}}

        original = store._request
        store._request = fake_request
        try:
            with self.assertLogs("nomad_turbo", level="WARNING") as caught:
                store.collection_ready(install)
                logging.getLogger("nomad_turbo").warning("sentinel so assertLogs has a line")
        finally:
            store._request = original
        index_calls = [item for item in calls if item[1].endswith("/index")]
        self.assertEqual([item[0] for item in index_calls], ["PUT", "PUT", "PUT", "PUT", "PUT"])
        self.assertEqual(
            [item[2]["field_name"] for item in index_calls],
            ["source", "content_type", "collection", "text_hash", "active"],
        )
        self.assertEqual(
            [item[2]["field_schema"] for item in index_calls],
            ["keyword", "keyword", "keyword", "keyword", "bool"],
        )
        self.assertNotIn("could not index payload field", "\n".join(caught.output))
        self.assertFalse(any(item[2] and item[2].get("vectors") for item in calls))

    def test_a_failed_payload_index_is_logged(self):
        self.assertTrue(store.index_already_exists("qdrant 400: Field source already has an index"))
        self.assertFalse(store.index_already_exists("qdrant 404: "))
        install = Install(
            admin_container="admin",
            admin_image="admin",
            network="net",
            redis_host="redis",
            redis_port=6379,
            redis_container="redis",
            mysql_container="mysql",
            qdrant_url="http://127.0.0.1:6333",
            ollama_image="ollama",
            ollama_container="ollama",
            models_dir="/models",
            storage_host="/storage",
            collection="nomad_knowledge_base",
        )

        def fake_request(url, payload=None, timeout=60, method=None):
            if str(url).endswith("/index"):
                raise store.StoreError("qdrant 404: ")
            return {"result": {"config": {"optimizer_config": {"max_segment_size": 4 * 1024 * 1024}}}}

        original = store._request
        store._request = fake_request
        try:
            with self.assertLogs("nomad_turbo", level="WARNING") as caught:
                store.collection_ready(install)
        finally:
            store._request = original
        text = "\n".join(caught.output)
        self.assertIn("could not index payload field source", text)
        self.assertIn("404", text)

    def test_a_missing_segment_cap_is_four_gigabytes(self):
        cap = 4 * 1024 * 1024
        update = store.segment_cap_update(None)
        self.assertEqual(update["optimizers_config"]["max_segment_size"], cap)
        self.assertIsNotNone(store.segment_cap_update(True))
        self.assertIsNotNone(store.segment_cap_update(cap + 1))
        self.assertIsNone(store.segment_cap_update(cap))
        self.assertIsNone(store.segment_cap_update(1024))

    def test_the_same_chunk_keeps_the_same_point_id(self):
        first = store.point_id("/zim/a.zim", "Alpha", "0:Title", 3, "body")
        second = store.point_id("/zim/a.zim", "Alpha", "0:Title", 3, "body")
        self.assertEqual(first, second)
        self.assertNotEqual(first, store.point_id("/zim/a.zim", "Alpha", "0:Title", 4, "body"))
        self.assertEqual(len(first), 36)

    def test_the_next_slice_is_posted_without_waiting_for_the_rest_of_the_width(self):
        """A slice already in hand must be posted while the width is still short.

        Filling the whole width first leaves the embed server with nothing
        to run. The card then reads 0% until that fill finishes.
        """
        import threading
        from unittest import mock

        from nomad_turbo.engine import EMBED_SLICE, FileWork, _EXTRACT_DONE, _consume_articles

        self.assertGreater(EMBED_SLICE, 2)
        started = threading.Event()
        long_waits = []
        ready = [
            {
                "title": "Page",
                "path": "A",
                "index": 1,
                "sections": [{"heading": "", "text": "alpha words", "level": 2}],
            },
            {
                "title": "Page",
                "path": "B",
                "index": 2,
                "sections": [{"heading": "", "text": "beta words", "level": 2}],
            },
        ]

        def pull(timeout):
            if ready:
                return ready.pop(0)
            if not started.is_set():
                if timeout >= 0.4:
                    long_waits.append(timeout)
                return None
            return _EXTRACT_DONE

        def fake_embed(_url, _model, texts):
            started.set()
            return [[0.1] for _text in texts]

        install = mock.Mock()
        install.document_prefix = DOCUMENT_PREFIX
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        with mock.patch("nomad_turbo.engine.EMBED_SLICE", 2), mock.patch(
            "nomad_turbo.engine._next_call_chunks", return_value=8
        ), mock.patch("nomad_turbo.engine.embed", fake_embed), mock.patch(
            "nomad_turbo.engine._store_ready", return_value=None
        ), mock.patch("nomad_turbo.ocr_budget.note_embed"), mock.patch(
            "nomad_turbo.ocr_budget.note_zim_embed_call"
        ):
            _consume_articles(install, pool, work, threading.Event(), None, set(), pull)
        self.assertTrue(started.is_set())
        self.assertEqual(long_waits, [])

    def test_the_next_width_is_posted_while_the_previous_one_is_still_running(self):
        """A full width already in flight must not block the next slice.

        Waiting for that width to finish leaves the embed server with
        nothing queued, and the card reads 0% at the boundary.
        """
        import threading
        import time
        from unittest import mock

        from nomad_turbo.engine import FileWork, _EXTRACT_DONE, _consume_articles

        accepted = []
        release = threading.Event()
        first = [
            {
                "title": "Page",
                "path": name,
                "index": index,
                "sections": [{"heading": "", "text": f"page {name} words", "level": 2}],
            }
            for index, name in enumerate("ABCD", start=1)
        ]
        extra = [
            {
                "title": "Page",
                "path": name,
                "index": index,
                "sections": [{"heading": "", "text": f"page {name} words", "level": 2}],
            }
            for index, name in enumerate("EF", start=5)
        ]

        def pull(_timeout):
            if first:
                return first.pop(0)
            if accepted and extra:
                return extra.pop(0)
            if len(accepted) >= 3 and not extra:
                return _EXTRACT_DONE
            return None

        def fake_embed(_url, _model, texts):
            accepted.append(len(texts))
            if len(accepted) < 3:
                release.wait(2)
            else:
                release.set()
            return [[0.1] for _text in texts]

        install = mock.Mock()
        install.document_prefix = DOCUMENT_PREFIX
        install.embed_model = "nomic"
        pool = mock.Mock()
        pool.urls = ["http://embed"]
        work = FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        started = time.monotonic()
        with mock.patch("nomad_turbo.engine.EMBED_SLICE", 2), mock.patch(
            "nomad_turbo.engine._next_call_chunks", return_value=4
        ), mock.patch("nomad_turbo.engine.embed", fake_embed), mock.patch(
            "nomad_turbo.engine._store_ready", return_value=None
        ), mock.patch("nomad_turbo.ocr_budget.note_embed"), mock.patch(
            "nomad_turbo.ocr_budget.note_zim_embed_call"
        ):
            _consume_articles(install, pool, work, threading.Event(), None, set(), pull)
        self.assertGreaterEqual(len(accepted), 3)
        self.assertLess(time.monotonic() - started, 2)


class EmbedWarmTest(unittest.TestCase):
    def tearDown(self):
        import nomad_turbo.runtime as runtime

        runtime._embed_last_token = None
        runtime._embed_next_descending = False

    def _fake_post(self, reject_count: int | None = None):
        import nomad_turbo.runtime as runtime
        from nomad_turbo.runtime import embed_shape_text

        seen: list[list[str]] = []

        def fake(base_url, texts, timeout):
            self.assertEqual(base_url, "http://embed")
            self.assertGreater(timeout, 0)
            seen.append(list(texts))
            if reject_count is not None and embed_shape_text(reject_count) in texts:
                body = json.dumps({"error": {"message": "too long"}}).encode()
                raise urllib.error.HTTPError("http://embed", 400, "Bad Request", None, io.BytesIO(body))
            return {"data": [{"index": index, "embedding": [0.25]} for index in range(len(texts))]}

        return runtime, seen, fake

    def test_the_server_warms_every_token_count_before_the_first_stored_slice(self):
        from unittest import mock

        from nomad_turbo.runtime import embed_shape_text, nomic_token_count, wait_embedder

        runtime, seen, fake = self._fake_post()
        with mock.patch.object(runtime, "_post_embeddings", fake):
            wait_embedder("http://embed", "nomic", timeout=5, warm_through=40)
        self.assertEqual(seen[0], ["search_document: ready"])
        warmed = [text for batch in seen[1:] for text in batch]
        self.assertEqual(warmed, [embed_shape_text(count) for count in range(1, 41)])
        self.assertEqual(len(seen[1]), runtime._WARM_BATCH)
        self.assertEqual(runtime._embed_last_token[0], 40)
        for count in (1, 7, 16, 270, 2048):
            self.assertEqual(nomic_token_count(embed_shape_text(count)), count)

    def test_a_shape_the_context_refuses_does_not_stop_the_warm(self):
        from unittest import mock

        from nomad_turbo.runtime import embed_shape_text, wait_embedder

        runtime, seen, fake = self._fake_post(reject_count=3)
        with mock.patch.object(runtime, "_post_embeddings", fake):
            wait_embedder("http://embed", "nomic", timeout=5, warm_through=4)
        refused = embed_shape_text(3)
        accepted = [text for batch in seen[1:] if refused not in batch for text in batch]
        self.assertEqual(
            accepted,
            [embed_shape_text(1), embed_shape_text(2), embed_shape_text(4)],
        )
        self.assertIn(refused, [text for batch in seen[1:] for text in batch])
        self.assertEqual(runtime._embed_last_token[0], 4)


class EmbedRetryTest(unittest.TestCase):
    def _reject(self, message: str):
        body = json.dumps({"error": {"message": message}}).encode()
        return urllib.error.HTTPError("http://embed", 400, "Bad Request", None, io.BytesIO(body))

    def test_similar_lengths_are_sent_together_and_vectors_stay_in_order(self):
        import nomad_turbo.runtime as runtime
        from nomad_turbo.runtime import embed_in_length_order

        runtime._embed_next_descending = False
        runtime._embed_last_token = None
        runtime._embed_token_count = len
        seen = []

        def raw(texts):
            seen.append(list(texts))
            return [[float(len(text))] for text in texts]

        try:
            texts = ["bbbb", "a", "ccc", "dd"]
            self.assertEqual(embed_in_length_order(raw, texts), [[4.0], [1.0], [3.0], [2.0]])
            self.assertEqual(seen, [["a", "dd", "ccc", "bbbb"]])
            seen.clear()
            # The first request ended on the longest text. The next one starts there.
            self.assertEqual(embed_in_length_order(raw, ["a", "bb", "ccc"]), [[1.0], [2.0], [3.0]])
            self.assertEqual(seen, [["ccc", "bb", "a"]])
            self.assertEqual(embed_in_length_order(raw, ["only"]), [[4.0]])
        finally:
            runtime._embed_token_count = None
            runtime._embed_last_token = None

    def test_token_count_order_beats_character_length(self):
        import nomad_turbo.runtime as runtime
        from nomad_turbo.runtime import embed_in_length_order

        runtime._embed_next_descending = False
        runtime._embed_last_token = None
        # "aa" is long in tokens and short in characters. "bbbb" is the reverse.
        runtime._embed_token_count = {"aa": 9, "bbbb": 1, "ccc": 3, "d": 2}.__getitem__
        seen = []

        def raw(texts):
            seen.append(list(texts))
            return [[float(len(text))] for text in texts]

        try:
            self.assertEqual(
                embed_in_length_order(raw, ["aa", "bbbb", "ccc", "d"]),
                [[2.0], [4.0], [3.0], [1.0]],
            )
            self.assertEqual(seen, [["bbbb", "d", "ccc", "aa"]])
        finally:
            runtime._embed_token_count = None
            runtime._embed_last_token = None

    def test_slices_of_one_run_stay_in_one_token_walk(self):
        """Short chunks are visited once per run, not once per slice."""
        import nomad_turbo.runtime as runtime
        from nomad_turbo.packing import ArticleFeed, PreparedArticle, SectionDraft
        from nomad_turbo.runtime import embed_in_length_order

        counts = {"b": 1, "d": 2, "f": 3, "c": 4, "a": 5, "e": 6}
        runtime._embed_next_descending = False
        runtime._embed_last_token = None
        runtime._embed_token_count = counts.__getitem__
        feed = ArticleFeed()
        for index, name in enumerate("abcdef"):
            feed.add(
                PreparedArticle(
                    article={"index": index, "path": name},
                    sections=[SectionDraft(meta={}, payloads=[name])],
                    inputs=[name],
                    section_for_input=[0],
                )
            )
        groups = feed.claim_token_run(6, 2, runtime.nomic_token_count, None)
        self.assertEqual(groups, [["b", "d"], ["f", "c"], ["a", "e"]])
        sent = []

        def raw(texts):
            sent.append(list(texts))
            return [[1.0] for _text in texts]

        try:
            for group in groups:
                embed_in_length_order(raw, group)
        finally:
            runtime._embed_token_count = None
            runtime._embed_last_token = None
        self.assertEqual(sent, [["b", "d"], ["f", "c"], ["a", "e"]])
        self.assertEqual([counts[text] for group in sent for text in group], [1, 2, 3, 4, 5, 6])

    def test_nomic_token_counts_follow_the_embedder_pieces(self):
        from nomad_turbo.runtime import nomic_token_count

        self.assertEqual(nomic_token_count("tokenization"), 2)
        self.assertEqual(nomic_token_count("Hello world."), 3)
        self.assertEqual(nomic_token_count("don't"), 3)
        self.assertEqual(nomic_token_count("search_document: Hello"), 5)
        self.assertEqual(nomic_token_count("naïve"), 1)

    def test_length_order_keeps_a_rejected_chunk_at_its_original_index(self):
        from nomad_turbo.runtime import embed_in_length_order

        def raw(texts):
            if "bad" in texts:
                raise self._reject("input (2177 tokens) is larger than the max context size (2048 tokens)")
            return [[float(len(text))] for text in texts]

        def post(texts):
            return embed_in_length_order(raw, texts)

        with self.assertRaises(ChunkRejected) as caught:
            collect_embeddings(post, ["bbbb", "a", "bad", "dd"], pause=lambda _seconds: None)
        self.assertEqual(caught.exception.index, 2)

        self.assertEqual(
            collect_embeddings(post, ["bbbb", "a", "ccc", "dd"], pause=lambda _seconds: None),
            [[4.0], [1.0], [3.0], [2.0]],
        )

    def test_a_400_points_at_the_one_bad_input(self):
        def post(texts):
            if "bad" in texts:
                raise self._reject("input (2177 tokens) is larger than the max context size (2048 tokens)")
            return [[1.0] for _text in texts]

        with self.assertRaises(ChunkRejected) as caught:
            collect_embeddings(post, ["a", "b", "bad", "c"], pause=lambda _seconds: None)
        self.assertEqual(caught.exception.index, 2)
        self.assertIn("2048", caught.exception.detail)
        from nomad_turbo.engine import chunk_cut_log

        line = chunk_cut_log("a.zim", "Guide/page", caught.exception.detail)
        self.assertEqual(
            line,
            "cutting one chunk of a.zim (Guide/page) in half so it fits the embedder. "
            "It was 2177 tokens and the limit is 2048.",
        )
        self.assertNotIn("skipping", line)
        self.assertEqual(
            chunk_cut_log("a.zim", "Guide/page", "too long"),
            "cutting one chunk of a.zim (Guide/page) in half so it fits the embedder.",
        )

    def test_one_bad_input_is_not_retried(self):
        calls = []

        def post(_texts):
            calls.append(1)
            raise self._reject("too long")

        with self.assertRaises(ChunkRejected):
            collect_embeddings(post, ["only"], pause=lambda _seconds: None)
        self.assertEqual(calls, [1])

    def test_a_timeout_is_tried_again(self):
        calls = []

        def post(_texts):
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError("timed out")
            return [[0.5]]

        self.assertEqual(collect_embeddings(post, ["ok"], pause=lambda _seconds: None), [[0.5]])
        self.assertEqual(len(calls), 2)

    def test_a_timeout_in_a_batch_points_at_the_one_chunk(self):
        from nomad_turbo.runtime import ChunkTimedOut

        calls = []

        def post(texts):
            calls.append(list(texts))
            if "bad" in texts:
                raise TimeoutError("timed out")
            return [[0.5] for _text in texts]

        with self.assertRaises(ChunkTimedOut) as caught:
            collect_embeddings(post, ["a", "bad", "c"], pause=lambda _seconds: None)
        self.assertEqual(caught.exception.index, 1)
        self.assertIn("timed out", caught.exception.detail)
        self.assertEqual(sum(1 for batch in calls if batch == ["bad"]), 3)
        self.assertTrue(any("a" in batch and "bad" not in batch for batch in calls))

    def test_a_wide_timeout_keeps_the_halves_that_answer(self):
        def post(texts):
            if len(texts) > 2:
                raise TimeoutError("timed out")
            return [[float(len(text))] for text in texts]

        self.assertEqual(
            collect_embeddings(post, ["aa", "bb", "cc", "dd"], pause=lambda _seconds: None),
            [[2.0], [2.0], [2.0], [2.0]],
        )

    def test_a_timeout_split_keeps_a_later_rejection_index(self):
        from nomad_turbo.runtime import ChunkTimedOut

        def post(texts):
            if len(texts) > 2:
                raise TimeoutError("timed out")
            if "bad" in texts:
                raise self._reject("input (2177 tokens) is larger than the max context size (2048 tokens)")
            return [[0.5] for _text in texts]

        with self.assertRaises(ChunkRejected) as caught:
            collect_embeddings(post, ["a", "b", "bad", "c"], pause=lambda _seconds: None)
        self.assertNotIsInstance(caught.exception, ChunkTimedOut)
        self.assertEqual(caught.exception.index, 2)
        self.assertIn("2048", caught.exception.detail)

    def test_a_dropped_server_is_not_split_into_more_calls(self):
        calls = []

        def post(texts):
            calls.append(list(texts))
            raise RuntimeError_("embedder [Errno 111] Connection refused")

        with self.assertRaises(RuntimeError_) as caught:
            collect_embeddings(post, ["a", "b", "c", "d"], pause=lambda _seconds: None)
        self.assertIn("connection refused", str(caught.exception).lower())
        self.assertEqual(len(calls), 1)

        calls.clear()

        def one(_texts):
            calls.append(1)
            raise RuntimeError_("embedder [Errno 111] Connection refused")

        with self.assertRaises(RuntimeError_):
            collect_embeddings(one, ["only"], pause=lambda _seconds: None)
        self.assertEqual(calls, [1])

    def test_a_parent_deadline_is_one_unanswered_chunk(self):
        from unittest import mock

        from nomad_turbo.live import Workload, WorkloadTimedOut
        from nomad_turbo.runtime import EMBED_PARENT_WAIT, ChunkTimedOut, WorkloadEmbedStalled, embed

        seen = {}

        class Host:
            def call(self, qualname, args=(), timeout=None):
                seen["timeout"] = timeout
                seen["qualname"] = qualname
                raise WorkloadTimedOut("workload timed out")

        with mock.patch.object(Workload, "current", return_value=Host()), mock.patch.object(
            Workload, "inside", return_value=False
        ):
            with self.assertRaises(WorkloadEmbedStalled) as caught:
                embed("http://embed", "nomic", ["hello"])
        self.assertEqual(seen["timeout"], EMBED_PARENT_WAIT)
        self.assertEqual(seen["qualname"], "nomad_turbo.runtime:embed")
        self.assertEqual(caught.exception.index, 0)
        self.assertIn("did not answer", caught.exception.detail)
        self.assertNotIsInstance(caught.exception, ChunkTimedOut)

        class Child:
            def call(self, qualname, args=(), timeout=None):
                raise ChunkTimedOut(2, "embedder timed out")

        with mock.patch.object(Workload, "current", return_value=Child()), mock.patch.object(
            Workload, "inside", return_value=False
        ):
            with self.assertRaises(ChunkTimedOut) as child:
                embed("http://embed", "nomic", ["hello"])
        self.assertIs(type(child.exception), ChunkTimedOut)
        self.assertEqual(child.exception.index, 2)

        class Other:
            def call(self, qualname, args=(), timeout=None):
                raise TimeoutError("timed out")

        with mock.patch.object(Workload, "current", return_value=Other()), mock.patch.object(
            Workload, "inside", return_value=False
        ):
            with self.assertRaises(TimeoutError) as plain:
                embed("http://embed", "nomic", ["hello"])
        self.assertIs(type(plain.exception), TimeoutError)


class _Node:
    def __init__(self, key: str):
        self.key = key


class _ChildStore:
    """The TreeStore moves this test needs. Rows stay the same objects."""

    def __init__(self, keys: list[str]):
        self.rows = [_Node(key) for key in keys]

    def iter_children(self, _parent):
        return self.rows[0] if self.rows else None

    def iter_next(self, iterator):
        index = self.rows.index(iterator) + 1
        if index >= len(self.rows):
            return None
        return self.rows[index]

    def get_value(self, iterator, _column):
        return iterator.key

    def move_before(self, iterator, position):
        self.rows.remove(iterator)
        if position is None:
            self.rows.append(iterator)
            return
        self.rows.insert(self.rows.index(position), iterator)

    def keys(self) -> list[str]:
        return [row.key for row in self.rows]


class TreeReorderTest(unittest.TestCase):
    def test_move_before_matches_the_wanted_order(self):
        from nomad_turbo.window import reorder_children

        for current in (["c", "a", "b"], ["b", "c", "a"], ["a", "c", "b"], ["a", "b", "c"]):
            store = _ChildStore(current)
            reorder_children(store, None, ["a", "b", "c"], 0)
            self.assertEqual(store.keys(), ["a", "b", "c"], current)


if __name__ == "__main__":
    unittest.main()
