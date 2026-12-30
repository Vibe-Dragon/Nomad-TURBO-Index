"""Make a saved context the one chat uses.

Save on the Models page writes num_ctx onto the model. NOMAD then sizes the
window from the weight file as well, and the smaller number wins. A file that
counts an off-GPU table looks too big, so the window falls to 4096.

The override file on the storage mount lists the models whose saved number
should win. The admin service reads that file on each chat. A NOMAD update
keeps the file and drops the reader. The next Save copies the reader back.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from nomad_turbo.chat_models import CONTEXT_LADDER

MARKER = "CONTEXT_OVERRIDE_V1"
LEGACY_MARKER = "QWEN4_HOST_FIT_V1"
SERVICE_PATH = "/app/app/services/context_window_service.js"
OVERRIDE_NAME = "nomad-turbo/context-overrides.json"

_STOCK = (
    "        const kvBytesPerToken = computeKvBytesPerToken(info.rawModelInfo) ??\n"
    "            estimateKvBytesPerToken(parseParameterBillions(info.parameterSize, model));\n"
    "        const decision = resolveContextWindow({\n"
    "            modelMaxCtx: info.contextLength,\n"
    "            modelfileNumCtx: info.modelfileNumCtx,\n"
    "            kvBytesPerToken,\n"
    "            availableBytes: await this._availableBytes(),\n"
    "            modelBytes: await this._modelBytes(model),\n"
    "            userCap,\n"
    "        });"
)

_STOCK_REMOTE = (
    "        const kvBytesPerToken = computeKvBytesPerToken(info.rawModelInfo) ??\n"
    "            estimateKvBytesPerToken(parseParameterBillions(info.parameterSize, model));\n"
    "        const remote = await this._isRemoteBackend();\n"
    "        const decision = resolveContextWindow({\n"
    "            modelMaxCtx: info.contextLength,\n"
    "            modelfileNumCtx: info.modelfileNumCtx,\n"
    "            kvBytesPerToken,\n"
    "            availableBytes: await this._availableBytes(),\n"
    "            modelBytes: await this._modelBytes(model),\n"
    "            userCap,\n"
    "            unknownMemoryDefault: remote ? UNKNOWN_BACKEND_CONTEXT : undefined,\n"
    "        });"
)

_BUDGET = (
    "        let kvBytesPerToken = computeKvBytesPerToken(info.rawModelInfo) ??\n"
    "            estimateKvBytesPerToken(parseParameterBillions(info.parameterSize, model));\n"
    "        let modelBytes = await this._modelBytes(model);\n"
    "        let availableBytes = await this._availableBytes();\n"
    "        let modelfileNumCtx = info.modelfileNumCtx;\n"
    "        const forced = this._overrides && this._overrides[String(model)];\n"
    "        if (forced) {\n"
    "            kvBytesPerToken = 20 * 1024;\n"
    "            modelBytes = 1024 * 1024;\n"
    "            availableBytes = 64 * 1024 * 1024 * 1024;\n"
    "            modelfileNumCtx = forced;\n"
    "        }\n"
    "        const decision = resolveContextWindow({\n"
    "            modelMaxCtx: info.contextLength,\n"
    "            modelfileNumCtx,\n"
    "            kvBytesPerToken,\n"
    "            availableBytes,\n"
    "            modelBytes,\n"
    "            userCap,\n"
    "        });"
)

_BUDGET_REMOTE = (
    "        let kvBytesPerToken = computeKvBytesPerToken(info.rawModelInfo) ??\n"
    "            estimateKvBytesPerToken(parseParameterBillions(info.parameterSize, model));\n"
    "        let modelBytes = await this._modelBytes(model);\n"
    "        let availableBytes = await this._availableBytes();\n"
    "        let modelfileNumCtx = info.modelfileNumCtx;\n"
    "        const remote = await this._isRemoteBackend();\n"
    "        const forced = this._overrides && this._overrides[String(model)];\n"
    "        if (forced) {\n"
    "            kvBytesPerToken = 20 * 1024;\n"
    "            modelBytes = 1024 * 1024;\n"
    "            availableBytes = 64 * 1024 * 1024 * 1024;\n"
    "            modelfileNumCtx = forced;\n"
    "        }\n"
    "        const decision = resolveContextWindow({\n"
    "            modelMaxCtx: info.contextLength,\n"
    "            modelfileNumCtx,\n"
    "            kvBytesPerToken,\n"
    "            availableBytes,\n"
    "            modelBytes,\n"
    "            userCap,\n"
    "            unknownMemoryDefault: remote ? UNKNOWN_BACKEND_CONTEXT : undefined,\n"
    "        });"
)

_LEGACY = (
    "        // QWEN4_HOST_FIT_V1: Ollama reports the whole GGUF, including the n-gram\n"
    "        // table that stays off the GPU (about 57 GB). Stock math then floors the\n"
    "        // window at 4096, so thinking spends the reply budget before any answer.\n"
    "        // On this 16 GB card the IQ3 weights plus a 65536 window stayed on the GPU\n"
    "        // (about 15.2 GB used, measured 2026-12-19). A saved lower cap still wins.\n"
    "        if (/qwen4/i.test(String(model))) {\n"
    "            kvBytesPerToken = 20 * 1024;\n"
    "            modelBytes = 8 * 1024 * 1024 * 1024;\n"
    "            availableBytes = 48 * 1024 * 1024 * 1024;\n"
    "            modelfileNumCtx = Math.min(modelfileNumCtx || 65536, 65536);\n"
    "        }\n"
)


class ContextPatchError(RuntimeError):
    """The admin service could not be taught to keep a saved context."""


def overrides_path(storage_host: str) -> Path:
    return Path(storage_host) / OVERRIDE_NAME


def container_override_file(container_storage: str) -> str:
    return str(Path(container_storage.rstrip("/")) / OVERRIDE_NAME)


def read_overrides(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    found: dict[str, int] = {}
    for name, value in parsed.items():
        tokens = _rung(value)
        if isinstance(name, str) and name.strip() and tokens is not None:
            found[name] = tokens
    return found


def update_override(path: Path, name: str, tokens: int | None, inherit: dict[str, int] | None = None) -> dict[str, int]:
    """Set one model's saved window, or clear it when tokens is None."""
    if not name or not str(name).strip():
        raise ContextPatchError("A model name is required.")
    data = read_overrides(path)
    for other, value in (inherit or {}).items():
        rung = _rung(value)
        if other and other not in data and rung is not None:
            data[other] = rung
    if tokens is None:
        data.pop(name, None)
    else:
        rung = _rung(tokens)
        if rung is None:
            raise ContextPatchError("Context has to be one of the listed sizes.")
        data[name] = rung
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return data


def patch_service(source: str, override_file: str) -> str:
    """Return the service source with the saved-context reader added."""
    if MARKER in source:
        return source
    if _STOCK_REMOTE in source:
        patched = source.replace(_STOCK_REMOTE, _BUDGET_REMOTE, 1)
    elif _STOCK in source:
        patched = source.replace(_STOCK, _BUDGET, 1)
    elif _LEGACY in source:
        patched = source.replace(_LEGACY, _forced_only(), 1)
    else:
        raise ContextPatchError(
            "This NOMAD build's context service is different. The number stays on the model, and chat still uses the smaller window."
        )
    patched = _insert_reader(patched, override_file)
    if MARKER not in patched or "const forced" not in patched:
        raise ContextPatchError("The context reader was not written.")
    return patched


def service_kind(container: str) -> str:
    """reader, legacy, stock, or unknown. Unknown means the container did not answer."""
    try:
        result = subprocess.run(
            ["docker", "exec", container, "grep", "-E", f"{MARKER}|{LEGACY_MARKER}", SERVICE_PATH],
            text=True,
            capture_output=True,
            check=False,
        )
    except OSError:
        return "unknown"
    if result.returncode not in (0, 1):
        return "unknown"
    text = result.stdout or ""
    if MARKER in text:
        return "reader"
    if LEGACY_MARKER in text:
        return "legacy"
    if result.returncode == 1:
        return "stock"
    return "unknown"


def apply_saved_context(
    install,
    name: str,
    tokens: int | None,
    *,
    restart: bool,
    inherit: dict[str, int] | None = None,
    waiting: bool = False,
) -> str:
    """Record the saved window and make sure the running admin service reads it."""
    update_override(overrides_path(install.storage_host), name, tokens, inherit=inherit)
    container = install.admin_container
    kind = service_kind(container)
    if kind == "reader":
        if tokens is None:
            return f"Chat sizes {name} from the weight file again."
        return f"Chat will use {tokens} tokens for {name}."
    if kind == "unknown":
        return "The number is saved on the model. Chat could not be checked, so it may still use the smaller window."
    if not restart:
        if waiting:
            return "The number is saved. Indexing is running. Save again when it stops so chat uses it."
        return (
            "The number is saved on the model. Chat still uses the smaller window "
            "until you save again and allow chat to restart."
        )
    override_file = container_override_file(install.container_storage)
    _install_reader(container, override_file)
    _restart(container)
    if tokens is None:
        return f"Chat sizes {name} from the weight file again. Chat restarted."
    return f"Chat will use {tokens} tokens for {name}. Chat restarted for a few seconds."


def _rung(value: object) -> int | None:
    try:
        tokens = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if tokens in CONTEXT_LADDER:
        return tokens
    return None


def _forced_only() -> str:
    return (
        "        const forced = this._overrides && this._overrides[String(model)];\n"
        "        if (forced) {\n"
        "            kvBytesPerToken = 20 * 1024;\n"
        "            modelBytes = 1024 * 1024;\n"
        "            availableBytes = 64 * 1024 * 1024 * 1024;\n"
        "            modelfileNumCtx = forced;\n"
        "        }\n"
    )


def _insert_reader(source: str, override_file: str) -> str:
    if "import fs from 'node:fs';" not in source:
        needle = "import os from 'node:os';\n"
        if needle not in source:
            raise ContextPatchError("The context service has no place for the file reader.")
        source = source.replace(needle, needle + "import fs from 'node:fs';\n", 1)
    helper = (
        f'const CONTEXT_OVERRIDE_FILE = "{override_file}";\n'
        "function readContextOverrides(file) {\n"
        "    try {\n"
        "        const parsed = JSON.parse(fs.readFileSync(file, 'utf8'));\n"
        "        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed))\n"
        "            return {};\n"
        "        const out = {};\n"
        "        for (const [name, value] of Object.entries(parsed)) {\n"
        "            const tokens = Number(value);\n"
        "            if (typeof name === 'string' && name && Number.isInteger(tokens) && tokens >= 4096)\n"
        "                out[name] = tokens;\n"
        "        }\n"
        "        return out;\n"
        "    }\n"
        "    catch {\n"
        "        return {};\n"
        "    }\n"
        "}\n"
    )
    marker = "let ContextWindowService = class ContextWindowService {\n"
    if marker not in source:
        raise ContextPatchError("The context service has no place for the file reader.")
    source = source.replace(marker, helper + marker, 1)
    source = source.replace(
        "        this.systemService = systemService;\n",
        "        this.systemService = systemService;\n"
        "        this._overrideStamp = -1;\n"
        "        this._overrides = {};\n",
        1,
    )
    source = source.replace(
        "    async decisionFor(model) {\n        const cached = this.decisions.get(model);\n",
        "    async decisionFor(model) {\n        this._noteOverrides();\n        const cached = this.decisions.get(model);\n",
        1,
    )
    note = (
        "    _noteOverrides() {\n"
        "        // CONTEXT_OVERRIDE_V1: drop the cache when the Models page rewrites the file.\n"
        "        let stamp = 0;\n"
        "        try {\n"
        "            stamp = fs.statSync(CONTEXT_OVERRIDE_FILE).mtimeMs;\n"
        "        }\n"
        "        catch {\n"
        "            stamp = 0;\n"
        "        }\n"
        "        if (this._overrideStamp !== stamp) {\n"
        "            this._overrideStamp = stamp;\n"
        "            this._overrides = readContextOverrides(CONTEXT_OVERRIDE_FILE);\n"
        "            this.decisions.clear();\n"
        "        }\n"
        "    }\n"
    )
    resolve = "    async _resolve(model) {\n"
    if resolve not in source:
        raise ContextPatchError("The context service has no place for the file reader.")
    return source.replace(resolve, note + resolve, 1)


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, check=True, text=True, capture_output=True)


def _install_reader(container: str, override_file: str) -> None:
    local = Path("/tmp") / "nomad-context-service.js"
    try:
        _run(["docker", "cp", f"{container}:{SERVICE_PATH}", str(local)])
        original = local.read_text(encoding="utf-8")
        patched = patch_service(original, override_file)
        if patched == original:
            return
        local.write_text(patched, encoding="utf-8")
        check = "/tmp/nomad-context-service-check.js"
        _run(["docker", "cp", str(local), f"{container}:{check}"])
        try:
            _run(["docker", "exec", container, "node", "--check", check])
        except subprocess.CalledProcessError as exc:
            subprocess.run(["docker", "exec", container, "rm", "-f", check], check=False)
            raise ContextPatchError("The context reader failed a syntax check. Chat was left unchanged.") from exc
        _run(["docker", "cp", str(local), f"{container}:{SERVICE_PATH}"])
        subprocess.run(["docker", "exec", container, "rm", "-f", check], check=False)
    finally:
        local.unlink(missing_ok=True)


def _restart(container: str) -> None:
    import time
    import urllib.request

    try:
        _run(["docker", "restart", container])
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise ContextPatchError(detail or "Chat did not restart.") from exc
    for _ in range(20):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/api/health", timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise ContextPatchError("Chat restarted, and it had not answered yet.")
