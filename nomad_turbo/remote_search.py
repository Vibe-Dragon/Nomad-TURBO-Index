"""Keep library search working while NOMAD chats through a remote AI server.

NOMAD uses one AI address for chat and for library search. Turning this on
starts a small router container (search_router.py) on NOMAD's network, saves
the address NOMAD had, and points NOMAD at the router. Turning it off puts
the saved address back and removes the router.

The address is written straight to NOMAD's settings table, because NOMAD's
own setup call also stops local Ollama and resets other settings. NOMAD reads
the address once, so its admin container is restarted. No NOMAD file and no
compose file is changed.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from nomad_turbo import strata_patch
from nomad_turbo.search_router import DEFAULT_MODEL, HEALTH_PATH, NOMAD_MODEL_MARK

log = logging.getLogger("nomad_turbo")

KEY = "ai.remoteOllamaUrl"
ROUTER_NAME = "nomad-turbo-search"
ROUTER_PORT = 8080
ROUTER_URL = f"http://{ROUTER_NAME}:{ROUTER_PORT}"
# Its own label. Stopping an indexing run removes containers labeled nomad-turbo.
LABEL = "nomad-turbo-search"
LABEL_ORIGINAL = "nomad-turbo-search.original"
INSIDE = "/nomad-turbo-search.py"
SCRIPT = Path(__file__).resolve().with_name("search_router.py")
STATE_NAME = "remote-search.json"
HOST_ALIAS = "host.docker.internal"

# Runs inside the admin container and prints {"status": n, "body": text}.
_FETCH_JS = (
    "fetch(process.argv[1],{signal:AbortSignal.timeout(+process.argv[2])})"
    ".then(async r=>console.log(JSON.stringify({status:r.status,body:await r.text()})))"
    ".catch(e=>{console.log(JSON.stringify({status:0,body:String(e.cause&&e.cause.code||e.message)}))})"
)


class RemoteSearchError(RuntimeError):
    pass


@dataclass
class Status:
    """What the switch shows. `server` is the user's own AI address."""

    server: str = ""
    on: bool = False
    legacy: bool = False
    problem: str = ""

    @property
    def available(self) -> bool:
        return bool(self.server) or self.on

    def shown(self) -> str:
        return shown_address(self.server)


def shown_address(url: str) -> str:
    """The address without a password or query, for display."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return url
    return f"{parts.scheme}://{host}{port}{parts.path}" if host else url


def clean_address(value: str | None) -> str:
    """A cleared setting comes back from MySQL as the word NULL."""
    text = (value or "").strip()
    return "" if text.upper() == "NULL" else text


def is_router(url: str) -> bool:
    try:
        return urlsplit(url).hostname == ROUTER_NAME
    except ValueError:
        return False


def router_upstream(url: str) -> str:
    """The address the router calls. A loopback address means the Docker host."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname or "", parts.port
    except ValueError as exc:
        raise RemoteSearchError(f"NOMAD's remote AI address could not be read: {url}") from exc
    if parts.scheme not in ("http", "https") or not host:
        raise RemoteSearchError("NOMAD's remote AI address has to start with http:// or https://.")
    if is_router(url):
        raise RemoteSearchError("NOMAD already points at Turbo's router.")
    loopback = host == "localhost"
    try:
        loopback = loopback or ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    if not loopback:
        return url
    login = parts.netloc.rpartition("@")[0]
    netloc = (f"{login}@" if login else "") + HOST_ALIAS + (f":{port}" if port else "")
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))


def pick_model(wanted: str, names: list[str]) -> str:
    """The local model to embed with, or empty when Ollama has none that fits."""
    if wanted in names:
        return wanted
    if f"{wanted}:latest" in names:
        return f"{wanted}:latest"
    if wanted == DEFAULT_MODEL or NOMAD_MODEL_MARK in wanted.lower():
        for name in names:
            if name.lower().startswith(NOMAD_MODEL_MARK):
                return name
    return ""


class Host:
    """Docker and NOMAD's settings. Tests replace this."""

    def __init__(self, install) -> None:
        self.install = install

    def docker(self, *args: str, timeout: float = 60, check: bool = True) -> str:
        try:
            done = subprocess.run(["docker", *args], text=True, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise RemoteSearchError(f"docker {args[0]} took too long.") from exc
        except OSError as exc:
            raise RemoteSearchError(f"Docker could not be run: {exc}") from exc
        if done.returncode != 0:
            if not check:
                return ""
            lines = (done.stderr or done.stdout or "").strip().splitlines()
            raise RemoteSearchError(lines[0] if lines else f"docker {args[0]} failed.")
        return done.stdout

    def inspect(self, name: str) -> dict | None:
        out = self.docker("inspect", "--type", "container", name, check=False)
        try:
            return json.loads(out)[0]
        except (ValueError, IndexError):
            return None

    def read_address(self) -> str:
        from nomad_turbo.store import get_kv

        return clean_address(get_kv(self.install, KEY))

    def write_address(self, url: str) -> None:
        from nomad_turbo.store import set_kv

        set_kv(self.install, KEY, url)
        if self.read_address() != url:
            raise RemoteSearchError("NOMAD did not keep the new AI address.")

    def fetch(self, url: str, seconds: float = 10) -> tuple[int, str]:
        """GET a URL from inside the admin container, the way NOMAD would."""
        out = self.docker(
            "exec", self.install.admin_container, "node", "-e", _FETCH_JS, url, str(int(seconds * 1000)),
            timeout=seconds + 15, check=False,
        )
        try:
            reply = json.loads(out)
            return int(reply["status"]), str(reply["body"])
        except (ValueError, KeyError, TypeError):
            return 0, "the admin container did not answer"

    def search(self, vector: list) -> int | None:
        """Run one library search. None when there is no library yet."""
        base = f"{self.install.qdrant_url.rstrip('/')}/collections/{quote(self.install.collection)}"
        request = urllib.request.Request(
            base + "/points/search",
            data=json.dumps({"vector": vector, "limit": 1, "with_payload": False}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return len(json.load(response).get("result") or [])
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise RemoteSearchError(f"The test search failed (Qdrant HTTP {exc.code}).") from exc
        except (OSError, ValueError) as exc:
            raise RemoteSearchError(f"The test search failed: {exc}") from exc

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def _running(info: dict | None) -> bool:
    return bool(info and (info.get("State") or {}).get("Running"))


def _ours(info: dict | None) -> bool:
    return bool(info and LABEL in ((info.get("Config") or {}).get("Labels") or {}))


def _load(directory: Path) -> dict:
    try:
        data = json.loads((directory / STATE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(directory: Path, data: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=directory, prefix=".remote-search-")
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        json.dump(data, out, indent=2)
    os.replace(temporary, directory / STATE_NAME)


def _original(directory: Path, info: dict | None) -> str:
    """The saved address. The container carries a copy in case the file is lost."""
    saved = str(_load(directory).get("original") or "")
    if saved:
        return saved
    if _ours(info):
        return str(info["Config"]["Labels"].get(LABEL_ORIGINAL) or "")
    return ""


def read_status(install, directory: Path, host: Host | None = None) -> Status:
    host = host or Host(install)
    current = host.read_address()
    if not current:
        return Status()
    if is_router(current):
        info = host.inspect(ROUTER_NAME)
        status = Status(server=_original(directory, info), on=True)
        if not _running(info):
            status.problem = "Turbo's router is not running. Turn this off and on again to repair it."
        elif not _running(host.inspect(install.ollama_container)):
            status.problem = "Local Ollama is stopped. Turn this off and on again to start it."
        return status
    if strata_patch.bridge_serves(current):
        return Status(server=current, on=strata_patch.kb_enabled(strata_patch.flag_path(directory)), legacy=True)
    return Status(server=current)


def set_enabled(install, directory: Path, on: bool, report=None, host: Host | None = None) -> str:
    """Turn the route on or off and return a sentence for the page."""
    host = host or Host(install)
    say = report or (lambda _text: None)
    current = host.read_address()
    if current and strata_patch.bridge_serves(current):
        try:
            return strata_patch.set_patch(on, directory, install.ollama_container)
        except RuntimeError as exc:
            raise RemoteSearchError(str(exc)) from exc
    if on:
        return _enable(install, directory, current, host, say)
    return _disable(install, directory, current, host, say)


def _start_ollama(install, host: Host) -> tuple[str, bool]:
    """Start local Ollama. Returns (model, whether it had been stopped)."""
    name = install.ollama_container
    info = host.inspect(name)
    if info is None:
        raise RemoteSearchError("NOMAD's local Ollama container was not found. Library search needs it.")
    if install.network not in ((info.get("NetworkSettings") or {}).get("Networks") or {}):
        raise RemoteSearchError("Local Ollama is not on the same Docker network as NOMAD.")
    started = not _running(info)
    if started:
        host.docker("start", name)
    try:
        listing = None
        for _ in range(60):
            try:
                listing = host.docker("exec", name, "ollama", "list", timeout=15)
                break
            except RemoteSearchError:
                pass
            host.sleep(0.5)
        if listing is None:
            raise RemoteSearchError("Local Ollama did not answer in time.")
        names = [line.split()[0] for line in listing.splitlines()[1:] if line.split()]
        wanted = getattr(install, "embed_model", "") or DEFAULT_MODEL
        model = pick_model(wanted, names)
        if not model:
            raise RemoteSearchError(
                f"Local Ollama does not have {wanted}. Install it with: docker exec {name} ollama pull {wanted}"
            )
        policy = ((info.get("HostConfig") or {}).get("RestartPolicy") or {}).get("Name") or "no"
        if policy == "no":
            # Without this, library search would stop after the next reboot.
            host.docker("update", "--restart", "unless-stopped", name, check=False)
        return model, started
    except Exception:
        if started:
            host.docker("stop", name, check=False)
        raise


def router_command(install, admin: dict, original: str, upstream: str, model: str) -> list[str]:
    """docker create arguments. The router gets the same host names NOMAD has."""
    config = admin.get("HostConfig") or {}
    command = [
        "create", "--name", ROUTER_NAME,
        "--label", f"{LABEL}=1",
        "--label", f"{LABEL_ORIGINAL}={original}",
        "--network", install.network,
        "--pull", "never",
        "--restart", "unless-stopped",
        "--no-healthcheck",
        "--user", "65534:65534",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--log-opt", "max-size=2m",
        "--log-opt", "max-file=2",
        "-e", f"ROUTER_UPSTREAM={upstream}",
        "-e", f"ROUTER_EMBEDDER=http://{install.ollama_container}:11434",
        "-e", f"ROUTER_MODEL={model}",
        "-e", f"ROUTER_PORT={ROUTER_PORT}",
    ]
    if (config.get("LogConfig") or {}).get("Type") not in (None, "", "json-file"):
        at = command.index("--log-opt")
        del command[at:at + 4]
    hosts = list(config.get("ExtraHosts") or [])
    if not any(item.startswith(HOST_ALIAS) for item in hosts):
        hosts.append(f"{HOST_ALIAS}:host-gateway")
    for item in hosts:
        command += ["--add-host", item]
    for server in config.get("Dns") or []:
        command += ["--dns", server]
    image = (admin.get("Config") or {}).get("Image") or install.admin_image
    return command + ["-w", "/", "--entrypoint", "python3", image, "-I", "-B", INSIDE]


def _remove_router(host: Host) -> None:
    info = host.inspect(ROUTER_NAME)
    if info is None:
        return
    if not _ours(info):
        raise RemoteSearchError(f"Another container is already named {ROUTER_NAME}.")
    host.docker("rm", "-f", ROUTER_NAME)


def _start_router(install, host: Host, original: str, model: str) -> None:
    admin = host.inspect(install.admin_container)
    if not _running(admin):
        raise RemoteSearchError("NOMAD's admin container is not running.")
    _remove_router(host)
    host.docker(*router_command(install, admin, original, router_upstream(original), model))
    # Copied in, so the router keeps working if Turbo is moved or removed.
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "router.py"
        shutil.copyfile(SCRIPT, copy)
        copy.chmod(0o644)
        host.docker("cp", str(copy), f"{ROUTER_NAME}:{INSIDE}")
    host.docker("start", ROUTER_NAME)
    for _ in range(20):
        status, _body = host.fetch(ROUTER_URL + HEALTH_PATH, 3)
        if status == 200:
            return
        host.sleep(0.5)
    raise RemoteSearchError("NOMAD could not reach Turbo's router.")


def _check(install, host: Host, original: str) -> int | None:
    out = host.docker("exec", ROUTER_NAME, "python3", "-I", "-B", INSIDE, "check", timeout=170, check=False)
    try:
        result = json.loads(out)
    except ValueError as exc:
        raise RemoteSearchError("Turbo's router did not answer the test.") from exc
    if not result.get("ok"):
        detail = str(result.get("detail") or "no answer")
        if result.get("stage") == "chat":
            if result.get("status") in (401, 403):
                raise RemoteSearchError(
                    f"{shown_address(original)} asks for an API key ({detail}). NOMAD has no setting for one."
                )
            raise RemoteSearchError(f"The remote AI server at {shown_address(original)} did not answer ({detail}).")
        raise RemoteSearchError(f"Local Ollama could not prepare the test search ({detail}).")
    vector = result.get("vector") or []
    wanted = int(getattr(install, "dimension", 768) or 768)
    if len(vector) != wanted:
        raise RemoteSearchError(f"The search model returned {len(vector)} numbers. The library expects {wanted}.")
    return host.search(vector)


def _admin_base(install, host: Host) -> str:
    """NOMAD's own address inside its container."""
    info = host.inspect(install.admin_container) or {}
    port = "8080"
    for item in (info.get("Config") or {}).get("Env") or []:
        if item.startswith("PORT=") and item[5:].isdigit():
            port = item[5:]
    return f"http://127.0.0.1:{port}"


def _restart_admin(install, host: Host) -> None:
    base = _admin_base(install, host)
    host.docker("restart", install.admin_container, timeout=120)
    for _ in range(90):
        status, _body = host.fetch(base + "/api/health", 3)
        if status == 200:
            return
        host.sleep(1)
    raise RemoteSearchError("NOMAD restarted and has not answered yet.")


def _enable(install, directory: Path, current: str, host: Host, say) -> str:
    if not current:
        raise RemoteSearchError("NOMAD has no remote AI server set up.")
    if is_router(current):
        return "Library search through the remote AI server is already on."
    router_upstream(current)
    say("Starting local Ollama…")
    model, started = _start_ollama(install, host)
    switched = False
    try:
        say("Starting the router…")
        _start_router(install, host, current, model)
        say("Running a test search…")
        _check(install, host, current)
        _save(directory, {"original": current, "router": ROUTER_URL})
        switched = True
        host.write_address(ROUTER_URL)
        say("Restarting NOMAD…")
        _restart_admin(install, host)
        connected = False
        for attempt in range(3):
            if attempt:
                host.sleep(2)
            status, body = host.fetch(_admin_base(install, host) + "/api/ollama/remote-status", 10)
            if status == 404:
                # An older NOMAD without that page. The checks above still ran.
                connected = True
                break
            try:
                connected = status == 200 and bool(json.loads(body).get("connected"))
            except (ValueError, AttributeError):
                connected = False
            if connected:
                break
        if not connected:
            raise RemoteSearchError("NOMAD restarted but could not connect through the router.")
    except Exception as exc:
        if switched:
            try:
                host.write_address(current)
                say("Putting the original address back…")
                _restart_admin(install, host)
            except Exception as undo:
                log.exception("remote search rollback")
                # The router and the saved address stay, so Off can finish this.
                raise RemoteSearchError(f"{exc} Putting the original address back also failed: {undo}") from exc
        (directory / STATE_NAME).unlink(missing_ok=True)
        try:
            _remove_router(host)
        except RemoteSearchError:
            log.exception("remote search cleanup")
        if started:
            host.docker("stop", install.ollama_container, check=False)
        raise
    return f"Library search is on. Chat stays on {shown_address(current)}."


def _disable(install, directory: Path, current: str, host: Host, say) -> str:
    info = host.inspect(ROUTER_NAME)
    if not is_router(current):
        # NOMAD was pointed somewhere else in the meantime. Leave that alone.
        _remove_router(host)
        (directory / STATE_NAME).unlink(missing_ok=True)
        return "Library search through Turbo is off. NOMAD's AI address was left as it is."
    original = _original(directory, info)
    if not original:
        raise RemoteSearchError(
            "The original AI address is missing. Enter your AI server's address again in NOMAD's AI settings."
        )
    _save(directory, {"original": original, "router": ROUTER_URL})
    host.write_address(original)
    say("Restarting NOMAD…")
    try:
        _restart_admin(install, host)
    except RemoteSearchError as exc:
        raise RemoteSearchError(f"The original address is back. {exc}") from exc
    _remove_router(host)
    (directory / STATE_NAME).unlink(missing_ok=True)
    return f"Library search through Turbo is off. NOMAD uses {shown_address(original)} directly again."
