"""Library search beside a remote AI server. Fake servers on loopback, no Docker."""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from nomad_turbo import discover, remote_search, search_router
from nomad_turbo.discover import Install
from nomad_turbo.remote_search import LABEL, LABEL_ORIGINAL, ROUTER_NAME, ROUTER_URL, RemoteSearchError
from nomad_turbo.search_router import Router, Server, join_path, reads_images, rewrite_models, rewrite_tags, split_base

MODEL = "nomic-embed-text:v1.5"


class Fake:
    """A tiny HTTP server. routes maps a path to (status, payload) or a callable."""

    def __init__(self, routes: dict) -> None:
        self.routes = routes
        self.seen: list[tuple[str, str, object, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                size = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(size)
                body = json.loads(raw) if raw else None
                outer.seen.append((self.command, self.path, body, dict(self.headers)))
                route = outer.routes.get(self.path, (404, {"error": "missing"}))
                if callable(route):
                    route(self)
                    return
                status, payload = route
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = do_DELETE = do_GET

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def embedder_routes() -> dict:
    return {
        "/v1/embeddings": (200, {"data": [{"embedding": [0.5] * 4}]}),
        "/api/embed": (200, {"embeddings": [[0.5] * 4]}),
        "/api/tags": (200, {"models": [{"name": MODEL, "model": MODEL, "size": 9, "details": {}}]}),
        "/api/show": (200, {"from": "local"}),
    }


class AddressTest(unittest.TestCase):
    def test_layouts(self):
        cases = [
            ("", "/v1/models", "/v1/models"),
            ("/v1", "/v1/models", "/v1/models"),
            ("/v1/", "/api/tags", "/api/tags"),
            ("/llm", "/v1/chat/completions", "/llm/v1/chat/completions"),
            ("/llm/v1", "/v1/chat/completions", "/llm/v1/chat/completions"),
            ("/llm/v1", "/props", "/llm/props"),
        ]
        for base, asked, sent in cases:
            self.assertEqual(join_path(*split_base(base), asked), sent, (base, asked))

    def test_https_and_login(self):
        target = search_router.Target("https://user:pw@example.com/api")
        self.assertEqual((target.scheme, target.port, target.path), ("https", 443, "/api"))
        self.assertTrue(target.auth.startswith("Basic "))
        with self.assertRaises(ValueError):
            search_router.Target("ftp://example.com")

    def test_router_upstream(self):
        self.assertEqual(remote_search.router_upstream("http://192.0.2.4:1234"), "http://192.0.2.4:1234")
        self.assertEqual(remote_search.router_upstream("http://localhost:1234/v1"), "http://host.docker.internal:1234/v1")
        for bad in ("example.com:1234", ROUTER_URL):
            with self.assertRaises(RemoteSearchError):
                remote_search.router_upstream(bad)
        self.assertEqual(remote_search.clean_address("NULL"), "")
        self.assertEqual(remote_search.shown_address("http://u:p@host:1/x?k=1"), "http://host:1/x")


class ImageTest(unittest.TestCase):
    def test_formats_servers_use(self):
        yes = [
            {"architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]}},
            {"architecture": {"modality": "text+image->text"}},
            {"input_modalities": ["text", "image"]},
            {"input": ["text", "image"]},
            {"modalities": {"input": ["text", "image"], "output": ["text"]}},
            {"modalities": {"vision": True}},
            {"capabilities": {"vision": True}},
            {"capabilities": ["completion", "image"]},
            {"supports_vision": True},
            {"type": "vlm"},
        ]
        for entry in yes:
            self.assertIs(reads_images(entry), True, entry)
        self.assertIs(reads_images({"architecture": {"input_modalities": ["text"]}}), False)
        self.assertIs(reads_images({"architecture": {"input_modalities": ["image"], "output_modalities": ["image"]}}), False)
        self.assertIsNone(reads_images({"id": "some-vision-vl-model", "max_model_len": 4096}))
        self.assertIsNone(reads_images({"capabilities": ["tool_use"]}))

    def test_only_vision_is_added(self):
        body = json.dumps({"data": [
            {"id": "a", "capabilities": {"vision": True, "reasoning": True}},
            {"id": "b", "capabilities": ["thinking"], "input_modalities": ["image"]},
            {"id": "c", "input_modalities": ["text"]},
            {"id": "d"},
        ]}).encode()
        rows = {row["id"]: row for row in json.loads(rewrite_models(body, MODEL))["data"]}
        self.assertEqual(rows["a"]["capabilities"], ["vision"])
        self.assertEqual(rows["b"]["capabilities"], ["thinking", "vision"])
        self.assertNotIn("capabilities", rows["c"])
        self.assertNotIn("capabilities", rows["d"])
        self.assertIn(MODEL, rows)

    def test_other_bodies_stay(self):
        self.assertEqual(rewrite_models(b"<html>", MODEL), b"<html>")
        self.assertEqual(rewrite_tags(b'{"data":[]}', MODEL), b'{"data":[]}')

    def test_a_custom_model_keeps_a_name_nomad_finds(self):
        router = Router("http://192.0.2.1", "http://192.0.2.2", "other-embed:1")
        rows = json.loads(rewrite_models(b'{"data":[]}', router.model))["data"]
        self.assertEqual(rows[0]["id"], MODEL)
        kind, sent = router.choose("POST", "/v1/embeddings", json.dumps({"model": MODEL}).encode())
        self.assertEqual((kind, json.loads(sent)["model"]), ("embed", "other-embed:1"))


class RouterTest(unittest.TestCase):
    def start(self, routes: dict, suffix: str = ""):
        self.chat = Fake(routes)
        self.local = Fake(embedder_routes())
        self.addCleanup(self.chat.close)
        self.addCleanup(self.local.close)
        self.router = Router(self.chat.url + suffix, self.local.url, MODEL)
        server = Server(("127.0.0.1", 0), self.router)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port = server.server_address[1]

    def call(self, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(method, path, body=None if body is None else json.dumps(body),
                               headers={"Accept-Encoding": "gzip", "Authorization": "Bearer ollama"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_openai_style(self):
        self.start({
            "/v1/models": (200, {"object": "list", "data": [{"id": "chat-a"}, {"id": "chat-b"}]}),
            "/api/v1/models": (200, {"models": [
                {"key": "chat-a", "capabilities": {"vision": True}, "loaded_instances": []},
                {"key": "chat-b", "capabilities": {"vision": False}},
            ]}),
            "/v1/chat/completions": (200, {"from": "chat"}),
            "/v1/embeddings": (200, {"from": "chat"}),
        }, "/v1")
        self.assertEqual(self.call("GET", "/api/tags")[0], 404)
        rows = self.call("GET", "/v1/models")[1]["data"]
        self.assertEqual([row["id"] for row in rows], ["chat-a", "chat-b", MODEL])
        self.assertEqual(rows[0]["capabilities"], ["vision"])
        self.assertNotIn("capabilities", rows[1])
        self.assertEqual(self.call("POST", "/v1/chat/completions", {"model": "chat-a"})[1], {"from": "chat"})
        self.assertIn("data", self.call("POST", "/v1/embeddings", {"model": MODEL, "input": ["x"]})[1])
        self.assertEqual(self.call("POST", "/v1/embeddings", {"model": "other"})[1], {"from": "chat"})
        self.assertEqual(self.chat.seen[-1][3]["accept-encoding"], "identity")
        result = self.router.check()
        self.assertTrue(result["ok"])
        self.assertFalse(result["native"])

    def test_older_lm_studio_list(self):
        self.start({
            "/v1/models": (200, {"data": [{"id": "chat-a"}]}),
            "/api/v0/models": (200, {"data": [{"id": "chat-a", "type": "vlm"}]}),
        })
        self.assertEqual(self.call("GET", "/v1/models")[1]["data"][0]["capabilities"], ["vision"])

    def test_ollama_style_under_a_path(self):
        self.start({
            "/ai/api/tags": (200, {"models": [{"name": "chat-a"}]}),
            "/ai/v1/models": (200, {"data": [{"id": "chat-a"}]}),
            "/ai/api/chat": (200, {"from": "chat"}),
            "/ai/api/show": (200, {"from": "chat"}),
        }, "/ai")
        rows = self.call("GET", "/api/tags")[1]["models"]
        self.assertEqual([row["name"] for row in rows], ["chat-a", MODEL])
        self.assertEqual(rows[1]["size"], 9)
        self.assertIn("embeddings", self.call("POST", "/api/embed", {"model": MODEL, "input": ["x"]})[1])
        self.assertEqual(self.call("POST", "/api/chat", {"model": "chat-a"})[1], {"from": "chat"})
        self.assertEqual(self.call("POST", "/api/show", {"model": "chat-a"})[1], {"from": "chat"})
        self.assertEqual(self.call("POST", "/api/show", {"model": MODEL})[1], {"from": "local"})
        self.assertEqual(self.call("DELETE", "/api/delete", {"model": MODEL})[0], 403)
        self.assertTrue(self.router.check()["native"])

    def test_a_base_that_is_already_the_api_root(self):
        self.start({
            "/v1beta/openai/models": (200, {"data": [{"id": "chat-a"}]}),
            "/v1beta/openai/chat/completions": (200, {"from": "chat"}),
        }, "/v1beta/openai")
        self.assertEqual(self.call("POST", "/v1/chat/completions", {"model": "chat-a"})[1], {"from": "chat"})

    def test_stream_arrives_before_it_ends(self):
        release = threading.Event()

        def stream(handler):
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            handler.wfile.write(b"5\r\nhello\r\n")
            handler.wfile.flush()
            release.wait(5)
            handler.wfile.write(b"5\r\nworld\r\n0\r\n\r\n")

        self.start({"/v1/chat/completions": stream})
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
        connection.request("POST", "/v1/chat/completions", body=b"{}")
        response = connection.getresponse()
        self.assertEqual(response.read(5), b"hello")
        release.set()
        self.assertEqual(response.read(), b"world")
        connection.close()

    def test_giving_up_closes_the_upstream_call(self):
        closed = threading.Event()
        began = threading.Event()

        def wait(handler):
            began.set()
            handler.connection.settimeout(5)
            if handler.connection.recv(1) == b"":
                closed.set()
            handler.close_connection = True

        self.start({"/v1/chat/completions": wait})
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
        connection.request("POST", "/v1/chat/completions", body=b"{}")
        self.assertTrue(began.wait(4))
        connection.close()
        self.assertTrue(closed.wait(4))

    def test_redirects_are_followed(self):
        def moved(handler):
            handler.send_response(307)
            handler.send_header("Location", "/new")
            handler.send_header("Content-Length", "0")
            handler.end_headers()

        self.start({"/props": moved, "/new": (200, {"ok": 1})})
        self.assertEqual(self.call("GET", "/props"), (200, {"ok": 1}))

    def test_unreachable_server(self):
        self.start({})
        self.chat.close()
        with self.assertRaises((http.client.RemoteDisconnected, ConnectionError)):
            self.call("GET", "/api/tags")
        self.assertEqual(self.call("GET", "/v1/models")[0], 502)
        self.assertEqual(self.router.check()["stage"], "chat")


def _install() -> Install:
    return Install(
        admin_container="admin", admin_image="img", network="net", redis_host="r", redis_port=6379,
        redis_container="r", mysql_container="m", qdrant_url="http://q", ollama_image="ollama/ollama",
        ollama_container="ollama", models_dir="/m", storage_host="/s",
    )


def _box(running=True, labels=None):
    return {
        "State": {"Running": running},
        "Config": {"Image": "img", "Labels": labels or {}},
        "HostConfig": {"RestartPolicy": {"Name": "unless-stopped"}, "ExtraHosts": ["gpu-box:192.0.2.9"]},
        "NetworkSettings": {"Networks": {"net": {}}},
    }


class FakeHost:
    def __init__(self, address="http://192.0.2.4:1234"):
        self.address = address
        self.boxes = {"admin": _box(), "ollama": _box(False)}
        self.calls: list[tuple] = []
        self.models = MODEL
        self.result = {"ok": True, "vector": [0.1] * 768}
        self.connected = True

    def docker(self, *args, timeout=60, check=True):
        self.calls.append(args)
        verb = args[0]
        if verb in ("start", "stop"):
            self.boxes[args[1]]["State"]["Running"] = verb == "start"
        elif verb == "create":
            labels = dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "--label")
            self.boxes[ROUTER_NAME] = _box(False, labels)
        elif verb == "rm":
            del self.boxes[args[-1]]
        elif verb == "exec" and args[2] == "ollama":
            return f"NAME ID SIZE MODIFIED\n{self.models} abc 1 GB now\n"
        elif verb == "exec":
            return json.dumps(self.result)
        return ""

    def inspect(self, name):
        return self.boxes.get(name)

    def read_address(self):
        return self.address

    def write_address(self, url):
        self.address = url

    def fetch(self, url, seconds=10):
        return 200, json.dumps({"connected": self.connected})

    def search(self, vector):
        return 1

    def sleep(self, seconds):
        pass

    def count(self, verb):
        return sum(1 for call in self.calls if call[0] == verb)


class SwitchTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.host = FakeHost()
        self.install = _install()

    def turn(self, on):
        return remote_search.set_enabled(self.install, self.dir, on, host=self.host)

    def status(self):
        return remote_search.read_status(self.install, self.dir, host=self.host)

    def test_on_then_off_restores_the_address(self):
        self.assertFalse(self.status().on)
        self.turn(True)
        self.assertEqual(self.host.address, ROUTER_URL)
        self.assertEqual((self.status().on, self.status().server), (True, "http://192.0.2.4:1234"))
        self.assertTrue(self.host.boxes["ollama"]["State"]["Running"])
        self.turn(False)
        self.assertEqual(self.host.address, "http://192.0.2.4:1234")
        self.assertNotIn(ROUTER_NAME, self.host.boxes)
        self.assertEqual(self.host.count("restart"), 2)

    def test_off_works_after_the_saved_file_is_lost(self):
        self.turn(True)
        (self.dir / remote_search.STATE_NAME).unlink()
        self.turn(False)
        self.assertEqual(self.host.address, "http://192.0.2.4:1234")

    def test_no_remote_server_stays_locked(self):
        self.host.address = ""
        self.assertFalse(self.status().available)
        with self.assertRaises(RemoteSearchError):
            self.turn(True)

    def assert_untouched(self):
        self.assertEqual(self.host.address, "http://192.0.2.4:1234")
        self.assertNotIn(ROUTER_NAME, self.host.boxes)
        self.assertFalse(self.host.boxes["ollama"]["State"]["Running"])

    def test_failures_leave_nomad_as_it_was(self):
        self.host.models = "chat:1b"
        with self.assertRaisesRegex(RemoteSearchError, "ollama pull"):
            self.turn(True)
        self.assert_untouched()
        self.host.models = MODEL
        self.host.result = {"ok": False, "stage": "chat", "status": 401, "detail": "HTTP 401"}
        with self.assertRaisesRegex(RemoteSearchError, "API key"):
            self.turn(True)
        self.assert_untouched()
        self.assertEqual(self.host.count("restart"), 0)
        self.host.result = {"ok": True, "vector": [0.1] * 768}
        self.host.connected = False
        with self.assertRaises(RemoteSearchError):
            self.turn(True)
        self.assert_untouched()

    def test_an_address_changed_in_nomad_is_kept(self):
        self.turn(True)
        self.host.address = "http://192.0.2.8:8000"
        self.assertFalse(self.status().on)
        self.turn(False)
        self.assertEqual(self.host.address, "http://192.0.2.8:8000")

    def test_router_survives_an_indexing_stop_and_a_reboot(self):
        command = remote_search.router_command(self.install, _box(), "http://a", "http://a", MODEL)
        self.assertIn("unless-stopped", command)
        self.assertIn("gpu-box:192.0.2.9", command)
        self.assertIn(f"{LABEL_ORIGINAL}=http://a", command)
        labels = [command[i + 1].split("=")[0] for i, a in enumerate(command) if a == "--label"]
        self.assertIn(LABEL, labels)
        self.assertNotIn("nomad-turbo", labels)


class StoppedOllamaTest(unittest.TestCase):
    def test_a_stopped_ollama_on_the_network_is_found(self):
        box = {"Name": "/nomad_ollama", "Config": {"Image": "ollama/ollama:1"}, "NetworkSettings": {"Networks": {"net": {}}}}
        with mock.patch.object(discover, "_run", side_effect=lambda args: "abc\n" if args[1] == "ps" else json.dumps([box])):
            self.assertEqual(discover._stopped_ollama("net"), box)
            self.assertIsNone(discover._stopped_ollama("other"))


if __name__ == "__main__":
    unittest.main()
