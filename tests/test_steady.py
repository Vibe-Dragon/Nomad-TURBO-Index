"""The steady pipeline, its server plan, GPU sharing, and the live tuner."""

import base64
import json
import random
import re
import struct
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from nomad_turbo import embed_wire, engine, gpu_share, pace, packing, passes, runtime, server_plan, steady, store, tune
from nomad_turbo.chunking import DOCUMENT_PREFIX


def article(index, *texts):
    return {
        "title": f"Page {index}",
        "path": f"p{index}",
        "index": index,
        "sections": [{"heading": f"H{n}", "text": text, "level": 2} for n, text in enumerate(texts)],
    }


def long_text(index):
    return f"procedure {index:04d} " + ("catheter detail " * 30)


class Harness:
    def __init__(self, articles, embed=None, width=4, end=None):
        self.items = list(articles)
        self.end = engine._EXTRACT_DONE if end is None else end
        self.install = SimpleNamespace(document_prefix=DOCUMENT_PREFIX, embed_model="m", dimension=2, tune_auto=False)
        self.pool = SimpleNamespace(
            urls=["http://one"], names=["n"], use_gpu=False, gpu_index=None, host_available_mib=8000,
            call_width=lambda n: width, install=self.install,
        )
        self.pool.stop_all = self._drop
        self.dropped = threading.Event()
        self.control = server_plan.enable(self.pool, width)
        self.control.embed = embed or self.embed
        self.recovered = []
        self.control.recover = self._recover
        self.work = engine.FileWork(host=Path("a.zim"), kind="zim", source="/app/storage/zim/a.zim")
        self.stop = threading.Event()
        self.stored = []
        self.calls = []
        self.store_error = None

    def embed(self, url, texts):
        self.calls.append(list(texts))
        return [text for text in texts]

    def _drop(self):
        self.dropped.set()
        self.pool.urls.clear()

    def _recover(self, pool, stop, exc):
        self.recovered.append(exc)
        pool.urls[:] = ["http://two"]

    def pull(self, _timeout):
        return self.items.pop(0) if self.items else self.end

    def _store(self, install, work, seen, session, batch, stop):
        if self.store_error:
            raise self.store_error
        self.stored.extend(batch)

    def run(self, **kwargs):
        with mock.patch.object(engine, "_store_ready", self._store), mock.patch.object(
            engine, "_next_call_chunks", lambda *a: self.pool.call_width(0)
        ), mock.patch.object(runtime, "_embed_token_count", len):
            return engine._consume_articles(
                self.install, self.pool, self.work, self.stop, None, set(), kwargs.pop("pull", self.pull), **kwargs
            )


class PipelineTests(unittest.TestCase):
    def tearDown(self):
        if server_plan.ACTIVE is not None:
            server_plan.ACTIVE.close()

    def test_articles_are_stored_in_order_with_their_own_vectors(self):
        rng = random.Random(1)

        def embed(url, texts):
            time.sleep(rng.random() / 500)
            return list(texts)

        pages = [article(i, "word " * rng.randint(2, 30), "other " * rng.randint(2, 30)) for i in range(1, 200)]
        pages.insert(5, article(1000))
        h = Harness(pages, embed)
        h.control.limits = [0, 4, 2, 1, 1]
        self.assertEqual(h.run(), "done")
        self.assertEqual([p.article["path"] for p, _ in h.stored], [a["path"] for a in pages])
        for prepared, vectors in h.stored:
            self.assertEqual(prepared.inputs, vectors)

    def test_closed_extractor(self):
        h = Harness([article(1, "alpha words here")], end=engine._EXTRACT_CLOSED)
        self.assertEqual(h.run(), "closed")
        self.assertEqual(len(h.stored), 1)

    def test_length_limit_bounds_outstanding_chunks(self):
        lock = threading.Lock()
        state = {"out": 0, "peak": 0}

        def embed(url, texts):
            with lock:
                state["out"] += len(texts)
                state["peak"] = max(state["peak"], state["out"])
            time.sleep(0.002)
            with lock:
                state["out"] -= len(texts)
            return list(texts)

        h = Harness([article(i, "alpha words here") for i in range(40)], embed, width=16)
        h.control.limits = [2] * 5
        h.run()
        self.assertLessEqual(state["peak"], 2)
        self.assertEqual(len(h.stored), 40)

    def test_rejected_chunk_is_cut_and_kept(self):
        def embed(url, texts):
            for i, text in enumerate(texts):
                if len(text) > 120:
                    raise runtime.ChunkRejected(i, "too long")
            return list(texts)

        h = Harness([article(1, "short words", "alpha beta gamma delta " * 12, "tail words")], embed)
        h.run()
        prepared, vectors = h.stored[0]
        self.assertEqual(prepared.inputs, vectors)
        self.assertGreater(len(vectors), 3)
        self.assertEqual(len(packing.prepared_payloads(prepared)), len(vectors))
        self.assertIn("tail", vectors[-1])

    def test_unsplittable_chunk_marks_the_article(self):
        def embed(url, texts):
            raise runtime.ChunkRejected(0, "no")

        h = Harness([article(1, "alpha words here")], embed)
        with mock.patch.object(steady, "halve_text", lambda t: None):
            h.run()
        prepared, vectors = h.stored[0]
        self.assertEqual(vectors, [])
        self.assertEqual(prepared.article["skip"], "embed")

    def test_timeouts_in_a_row_hold_the_file(self):
        def embed(url, texts):
            raise runtime.ChunkTimedOut(0, "timed out")

        h = Harness([article(1, "one words", "two words", "three words", "four words")], embed, width=1)
        with self.assertRaises(engine.EmbedderUnresponsive):
            h.run()

    def test_dead_server_is_replaced_and_work_resent(self):
        def embed(url, texts):
            if url == "http://one":
                raise runtime.RuntimeError_("embedder connection refused")
            return list(texts)

        h = Harness([article(i, "alpha words here") for i in range(30)], embed)
        self.assertEqual(h.run(), "done")
        self.assertEqual(len(h.recovered), 1)
        self.assertEqual(len(h.stored), 30)
        for prepared, vectors in h.stored:
            self.assertEqual(prepared.inputs, vectors)

    def test_repeated_failure_gives_up(self):
        def embed(url, texts):
            raise runtime.RuntimeError_("embedder connection refused")

        h = Harness([article(1, "alpha words here")], embed)
        with self.assertRaises(runtime.RuntimeError_):
            h.run()
        self.assertEqual(len(h.recovered), steady.RECOVERIES)

    def test_store_error_is_raised(self):
        h = Harness([article(1, "alpha words here")])
        h.store_error = store.StoreError("qdrant 500")
        with self.assertRaises(store.StoreError):
            h.run()

    def test_reader_error_is_raised(self):
        h = Harness([])

        def pull(_t):
            raise ValueError("bad line")

        with self.assertRaises(ValueError):
            h.run(pull=pull)

    def test_stop_drops_the_server(self):
        def embed(url, texts):
            h.stop.set()
            h.dropped.wait(5)
            raise runtime.RuntimeError_("gone")

        h = Harness([article(1, "alpha words here")], embed)
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            h.run()
        self.assertLess(time.monotonic() - started, 4)
        self.assertTrue(h.dropped.is_set())
        self.assertEqual(h.stored, [])

    def test_switch_keeps_what_was_sent(self):
        flag = []

        def embed(url, texts):
            flag.append(1)
            time.sleep(0.3)
            return list(texts)

        h = Harness([article(i, "alpha words here") for i in range(200)], embed, width=1)
        with self.assertRaisesRegex(RuntimeError, "switch"):
            h.run(switch_check=lambda: "switch" if flag else None)
        self.assertTrue(1 <= len(h.stored) <= steady.DEPTH)
        self.assertFalse(h.dropped.is_set())

    def test_barrier_waits_for_storage(self):
        h = Harness([article(i, "alpha words here") for i in range(10)])
        seen = []

        def pull(_t):
            if h.items:
                return h.items.pop(0)
            if not seen:
                self.assertTrue(pull.barrier["wait"]())
                seen.append(len(h.stored))
            return engine._EXTRACT_DONE

        pull.barrier = {"wait": None}
        self.assertEqual(h.run(pull=pull), "done")
        self.assertEqual(seen, [10])

    def test_idle_hook_runs(self):
        h = Harness([])
        done = []

        def pull(t):
            if done:
                return engine._EXTRACT_DONE
            time.sleep(0.01)

        with mock.patch.object(engine, "_ZIM_QUIET_SECONDS", 0.05):
            self.assertEqual(h.run(pull=pull, on_idle=lambda seen: done.append(1) or True), "done")

    def test_backlog_is_bounded(self):
        self.assertEqual(steady.backlog_limit(100), 1024)
        self.assertEqual(steady.backlog_limit(10**7), steady.BACKLOG_CHUNKS)

    def test_sharing_works_in_bursts(self):
        spans = []

        def embed(url, texts):
            began = time.monotonic()
            time.sleep(0.01)
            spans.append((began, time.monotonic()))
            return list(texts)

        h = Harness([article(i, "alpha words here") for i in range(150)], embed, width=1)
        h.control.share = SimpleNamespace(sharing=True, free_mib=8000, close=lambda: None)
        with mock.patch.object(gpu_share, "BURST_SECONDS", 0.05):
            h.run()
        spans.sort()
        end, gaps = spans[0][1], []
        for began, ended in spans[1:]:
            gaps.append(began - end)
            end = max(end, ended)
        self.assertGreater(max(gaps), 0.08)
        self.assertEqual(len(h.stored), 150)


    def test_real_storage_path_and_session(self):
        from nomad_turbo.progress import ProgressBook
        from nomad_turbo.run_counts import RunCounts
        from nomad_turbo.session import Session

        bad = article(3)
        bad["skip"] = "read"
        h = Harness([article(1, "alpha words here", "beta words here"), article(2), bad, article(4, "gamma words")])
        h.control.embed = lambda url, texts: [embed_wire.pack([0.5, 0.5]) for _ in texts]
        points = []
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {"NOMAD_TURBO_STATE": tmp}):
            book = ProgressBook([])
            counts = RunCounts(Path(tmp) / "counts.json")
            book.bind_run_counts(counts)
            session = Session(16)
            session.bind_book(book)
            session.set_tune_auto(True)
            with mock.patch.object(engine, "upsert", lambda i, p: points.extend(p)), mock.patch.object(
                engine, "_wait_to_write", lambda *a: True
            ):
                out = engine._consume_articles(h.install, h.pool, h.work, h.stop, session, set(), h.pull)
            self.assertEqual(out, "done")
            self.assertEqual(len(points), 3)
            self.assertEqual((h.work.chunks, h.work.articles, h.work.skipped, h.work.bad), (3, 4, 2, 1))
            self.assertEqual((book.skipped, book.bad, counts.skipped, counts.bad), (2, 1, 2, 1))
            self.assertTrue(h.control.tuner.auto)
            self.assertTrue((Path(tmp) / "status.json").exists())

    def test_enable_survives_a_reload(self):
        import importlib

        h = Harness([])
        engine._enable_steady(h.pool, None, h.install, h.stop)
        first = engine._steady_of(h.pool)
        self.assertIsNotNone(first)
        first.close()
        self.assertIsNone(importlib.import_module("nomad_turbo.server_plan").ACTIVE)


class WireTests(unittest.TestCase):
    def serve(self, handler):
        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                code, out = handler(body)
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(embed_wire.drop_connection)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_base64_and_order(self):
        def handler(body):
            rows = [
                {"index": i, "embedding": base64.b64encode(struct.pack("<2f", float(t), 0.5)).decode()}
                for i, t in enumerate(body["input"])
            ]
            return 200, {"data": rows[::-1]}

        url = self.serve(handler)
        for _ in range(2):
            out = embed_wire.embed_packed(url, ["1", "2"])
            self.assertEqual([v.tolist() for v in out], [[1.0, 0.5], [2.0, 0.5]])

    def test_json_fallback_and_rejection(self):
        def handler(body):
            if "encoding_format" in body:
                return 400, {"error": {"message": "unsupported encoding_format"}}
            if "bad" in body["input"]:
                return 400, {"error": {"message": "too long"}}
            return 200, {"data": [{"index": i, "embedding": [0.25]} for i, _ in enumerate(body["input"])]}

        url = self.serve(handler)
        self.assertEqual(embed_wire.embed_packed(url, ["a"])[0].tolist(), [0.25])
        with self.assertRaises(runtime.ChunkRejected) as caught:
            embed_wire.embed_packed(url, ["a", "b", "bad"])
        self.assertEqual(caught.exception.index, 2)

    def test_points_body(self):
        values = [0.0123456789, -1e-7, 0.0]
        body = json.loads(embed_wire.points_body([{"id": "x", "vector": embed_wire.pack(values), "payload": {"t": "é"}}]))
        point = body["points"][0]
        self.assertEqual(point["payload"], {"t": "é"})
        for a, b in zip(values, point["vector"]):
            self.assertAlmostEqual(a, b, places=7)
        with self.assertRaises(runtime.RuntimeError_):
            embed_wire.pack([float("nan")]).json_text()

    def test_upsert_sends_packed_points(self):
        install = SimpleNamespace(qdrant_url="http://q", collection="c")
        with mock.patch.object(store, "_send") as send:
            store.upsert(install, [{"id": "x", "vector": embed_wire.pack([0.5]), "payload": {}}])
        self.assertEqual(json.loads(send.call_args[0][1])["points"][0]["vector"], [0.5])


PMON = """# gpu         pid   type     sm    mem    enc    dec    jpg    ofa     fb   ccpm    command
# Idx           #    C/G      %      %      %      %      %      %     MB     MB    name
    0       1517     G     20      -      -      -      -      -      4      0    Xorg
    0       2000     C     90     14      -      -      -      -    900      0    llama-server
    0       3000     C     40     14      -      -      -      -   9000      0    strata
"""


class ShareTests(unittest.TestCase):
    def test_parse(self):
        rows = gpu_share.parse_pmon(PMON, 0)
        self.assertEqual([r.pid for r in gpu_share.others(rows, {2000})], [3000])
        self.assertEqual(rows[0].busy, 20)
        self.assertEqual(gpu_share.parse_pmon(PMON, 1), [])

    def test_yield_and_return(self):
        now = [0.0]
        text = [PMON]
        share = gpu_share.GpuShare(0, sampler=lambda: (16000, 10000, gpu_share.parse_pmon(text[0], 0)), clock=lambda: now[0])
        share.poll()
        share.poll()
        self.assertFalse(share.sharing)  # own server unknown
        share.attach("c", 2000)
        share.poll()
        self.assertFalse(share.sharing)
        share.poll()
        self.assertTrue(share.sharing)
        self.assertEqual(share.own_mib, 900)
        text[0] = PMON.replace("40", " -")
        now[0] = 5
        share.poll()
        self.assertTrue(share.sharing)
        now[0] = 5 + gpu_share.QUIET_SECONDS
        share.poll()
        self.assertFalse(share.sharing)

    def test_unknown_pid_is_not_judged(self):
        share = gpu_share.GpuShare(0, sampler=lambda: (16000, 15900, gpu_share.parse_pmon(PMON, 0)))
        share.attach("c", 9999)
        for _ in range(6):
            share.poll()
        self.assertFalse(share.sharing)
        self.assertTrue(share.tight())

    def test_rest(self):
        self.assertAlmostEqual(gpu_share.rest_after(0.3, 0.3), 0.7)
        self.assertEqual(gpu_share.rest_after(100), gpu_share.MAX_REST_SECONDS)


class PaceTests(unittest.TestCase):
    def drive(self, tuner, curve, rounds=200, kind="k", length=100):
        moves = []
        for _ in range(rounds):
            size, before = tuner.width(), tuner.size
            chunks = int(curve(size) * 8)
            tuner.note(size, chunks, chunks * length, 8.0, kind, 3)
            if tuner.size != before:
                moves.append(tuner.size)
        return moves

    def test_flat_curve_stays(self):
        self.assertEqual(self.drive(pace.PaceTuner(64), lambda s: 500), [])

    def test_climbs_and_descends(self):
        curve = lambda s: 1000 * 0.8 ** abs(pace.LADDER.index(s) - pace.LADDER.index(128))
        up = pace.PaceTuner(32)
        self.drive(up, curve)
        self.assertEqual(up.size, 128)
        down = pace.PaceTuner(256)
        self.drive(down, curve)
        self.assertEqual(down.size, 128)

    def test_other_content_is_not_compared(self):
        tuner = pace.PaceTuner(64)
        tuner.note(64, 800, 80000, 8, "a", 3)
        trial = tuner.width()
        self.assertNotEqual(trial, 64)
        tuner.note(trial, 8000, 800000, 8, "b", 3)
        self.assertEqual(tuner.size, 64)
        tuner = pace.PaceTuner(64)
        tuner.note(64, 800, 80000, 8, "a", 3)
        tuner.note(tuner.width(), 8000, 80000, 8, "a", 3)
        tuner.note(64, 800, 80000, 8, "a", 3)
        self.assertEqual(tuner.size, 64)

    def test_failure_and_low_memory(self):
        tuner = pace.PaceTuner(128)
        tuner.failed()
        self.assertEqual(tuner.size, 64)
        tuner = pace.PaceTuner(64)
        tuner.note(64, 800, 80000, 8, "a", 3, may_climb=False)
        self.assertLess(tuner.width(), 64)

    def test_advice_is_relayed(self):
        h = Harness([], width=64)
        self.addCleanup(h.control.close)
        h.control.tuner.follow(64, True)
        h.control.tuner.failed()
        advice = tune.tune_advice([], 64, auto=True, running=True, optimizing=False, gpu_free_mib=8000)
        self.assertTrue(advice.move)
        self.assertEqual(advice.count, 32)


class PlanTests(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(server_plan.choose_shape(True, 15000), (16, 4096))
        self.assertEqual(server_plan.choose_shape(True, 2000), (16, 2048))
        self.assertEqual(server_plan.choose_shape(True, 500), server_plan.SMALL)
        self.assertEqual(server_plan.choose_shape(True, 15000, (4, 2048))[0], 4)
        self.assertEqual(server_plan.smaller_shape((4, 2048)), server_plan.SMALL)

    def test_calibration_prefers_the_faster_limit(self):
        def fake(post, texts, limit, seconds=0.0):
            long = len(texts[0]) > 2500
            return (100 if limit == 2 else 50) if long else (100 if limit == 0 else 50)

        with mock.patch.object(server_plan, "measure", fake):
            limits = server_plan.calibrate(None, 16)
        self.assertEqual(limits[0], 0)
        self.assertEqual(limits[-1], 2)

    def control(self):
        pool = SimpleNamespace(use_gpu=True, gpu_index=0, total_mib=16000, used_before=0, measured=900,
                               urls=[], names=[], install=SimpleNamespace(ollama_image="img"))
        pool.stop_all = lambda: (pool.urls.clear(), pool.names.clear())
        control = server_plan.Control(pool, 64)
        control.share = gpu_share.GpuShare(0, sampler=lambda: (16000, 1000, []))
        control.share.start = lambda: None
        return pool, control

    def test_failed_start_falls_back(self):
        pool, control = self.control()
        tried = []

        def launch(p, shape):
            tried.append(shape[0])
            if shape[0] > 4:
                raise RuntimeError("out of memory")
            p.urls.append("u")
            p.names.append("n")

        control._launch = launch
        with mock.patch.object(runtime, "gpu_rows", lambda: [(0, 16000, 0)]), mock.patch.object(
            control, "_choose_limits"
        ), mock.patch.object(gpu_share, "container_pid", lambda n: 5):
            control.start_server(pool)
        self.assertEqual(tried, [16, 16, 4])
        self.assertEqual(pool.sequences, 4)

    def test_plan_is_remembered(self):
        pool, control = self.control()
        control.shape = (16, 8192)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {"NOMAD_TURBO_STATE": tmp}), mock.patch.object(
            server_plan, "_image_id", lambda i: i
        ), mock.patch.object(server_plan, "_gpu_name", lambda i: "g"), mock.patch.object(
            runtime, "embed_model_path", lambda i: "m"
        ), mock.patch.object(server_plan, "calibrate", return_value=[0, 0, 8, 4, 2]) as cal:
            control._choose_limits("u")
            control.limits = []
            control._choose_limits("u")
        self.assertEqual(cal.call_count, 1)
        self.assertEqual(control.limits, [0, 0, 8, 4, 2])

    def test_resize_rules(self):
        _pool, control = self.control()
        control.shape = (16, 8192)
        control.resized_at -= 1000
        control.share.free_mib = 100
        control.share._tight_run = gpu_share.TIGHT_SAMPLES
        self.assertEqual(control.wants_resize(), "shrink")
        control.shape = server_plan.SMALL
        control.share.free_mib = 12000
        control.resized_at -= server_plan.REGROW_GAP
        self.assertEqual(control.wants_resize(), "grow")

    def test_embed_list_keeps_order(self):
        _pool, control = self.control()
        texts = ["x" * n for n in (700, 10, 300, 200, 20, 650, 90)]
        with mock.patch.object(runtime, "_embed_token_count", len), mock.patch.object(
            embed_wire, "embed_packed", lambda url, batch: list(batch)
        ):
            self.assertEqual(control.embed_list("u", texts, 8), texts)


class PrepTests(unittest.TestCase):
    def test_fingerprint_matches_bitwise_count(self):
        rng = random.Random(3)
        for n in (0, 1, 2, 7, 300):
            words = [f"w{rng.randint(0, 80)}" for _ in range(n)]
            bits = [0] * 64
            for word in words:
                hashed = passes.fnv64(word)
                for i in range(64):
                    bits[i] += 1 if (hashed >> i) & 1 else -1
            expected = sum(1 << i for i, b in enumerate(bits) if b > 0)
            self.assertEqual(passes.fingerprint(" ".join(words)), (expected, n))

    def test_normalize(self):
        text = "  A\tB\n\u00a0C\x1cD  "
        self.assertEqual(passes.normalize_chunk(text), re.sub(r"\s+", " ", text.lower()).strip())

    def test_grouped_lookup_matches_keep_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = passes.ChunkLedger(Path(tmp) / "l.sqlite")
            ledger.remember_many(long_text(i) for i in range(0, 1000, 2))
            keys = [passes.chunk_key(long_text(i)) for i in range(1000)]
            self.assertEqual(ledger.seen_keys(keys), set(keys[::2]))
            page = article(1, long_text(0), long_text(1), "short words here", long_text(2))
            args = (page, "/s", {}, "id", DOCUMENT_PREFIX)
            old = packing.prepare_article(*args, keep_chunk=lambda t: not ledger.seen(t))
            new = packing.prepare_article(*args)
            packing.drop_payloads(new, [ledger.seen(t) for t in packing.prepared_payloads(new)])
            self.assertEqual(old, new)


if __name__ == "__main__":
    unittest.main()
