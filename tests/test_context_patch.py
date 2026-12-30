"""Saved context overrides. No Docker and no live admin service."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from nomad_turbo.chat_models import context_sentence
from nomad_turbo.context_patch import (
    LEGACY_MARKER,
    MARKER,
    ContextPatchError,
    patch_service,
    read_overrides,
    update_override,
)

STOCK = """
import os from 'node:os';
let ContextWindowService = class ContextWindowService {
    constructor(ollamaService, systemService) {
        this.ollamaService = ollamaService;
        this.systemService = systemService;
    }
    async decisionFor(model) {
        const cached = this.decisions.get(model);
        return cached;
    }
    async _resolve(model) {
        const kvBytesPerToken = computeKvBytesPerToken(info.rawModelInfo) ??
            estimateKvBytesPerToken(parseParameterBillions(info.parameterSize, model));
        const decision = resolveContextWindow({
            modelMaxCtx: info.contextLength,
            modelfileNumCtx: info.modelfileNumCtx,
            kvBytesPerToken,
            availableBytes: await this._availableBytes(),
            modelBytes: await this._modelBytes(model),
            userCap,
        });
        return decision;
    }
};
"""

STOCK_REMOTE = STOCK.replace(
    "        const decision = resolveContextWindow({\n"
    "            modelMaxCtx: info.contextLength,\n"
    "            modelfileNumCtx: info.modelfileNumCtx,\n"
    "            kvBytesPerToken,\n"
    "            availableBytes: await this._availableBytes(),\n"
    "            modelBytes: await this._modelBytes(model),\n"
    "            userCap,\n"
    "        });",
    "        const remote = await this._isRemoteBackend();\n"
    "        const decision = resolveContextWindow({\n"
    "            modelMaxCtx: info.contextLength,\n"
    "            modelfileNumCtx: info.modelfileNumCtx,\n"
    "            kvBytesPerToken,\n"
    "            availableBytes: await this._availableBytes(),\n"
    "            modelBytes: await this._modelBytes(model),\n"
    "            userCap,\n"
    "            unknownMemoryDefault: remote ? UNKNOWN_BACKEND_CONTEXT : undefined,\n"
    "        });",
)

LEGACY = STOCK.replace(
    "        const kvBytesPerToken = computeKvBytesPerToken(info.rawModelInfo) ??\n"
    "            estimateKvBytesPerToken(parseParameterBillions(info.parameterSize, model));\n"
    "        const decision = resolveContextWindow({\n"
    "            modelMaxCtx: info.contextLength,\n"
    "            modelfileNumCtx: info.modelfileNumCtx,\n",
    "        let kvBytesPerToken = computeKvBytesPerToken(info.rawModelInfo) ??\n"
    "            estimateKvBytesPerToken(parseParameterBillions(info.parameterSize, model));\n"
    "        let modelBytes = await this._modelBytes(model);\n"
    "        let availableBytes = await this._availableBytes();\n"
    "        let modelfileNumCtx = info.modelfileNumCtx;\n"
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
    "        const decision = resolveContextWindow({\n"
    "            modelMaxCtx: info.contextLength,\n"
    "            modelfileNumCtx,\n",
)


class OverrideFileTest(unittest.TestCase):
    def test_a_saved_rung_is_kept_and_auto_clears_it(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "nomad-turbo" / "context-overrides.json"
            saved = update_override(path, "qwen4-gsq:35b", 65536, inherit={"qwen4-gsq-abliterated:35b": 65536})
            self.assertEqual(saved["qwen4-gsq:35b"], 65536)
            self.assertEqual(saved["qwen4-gsq-abliterated:35b"], 65536)
            self.assertEqual(read_overrides(path)["qwen4-gsq:35b"], 65536)
            cleared = update_override(path, "qwen4-gsq:35b", None)
            self.assertNotIn("qwen4-gsq:35b", cleared)
            self.assertEqual(cleared["qwen4-gsq-abliterated:35b"], 65536)
            again = update_override(path, "other:7b", 8192, inherit={"qwen4-gsq-abliterated:35b": 4096})
            self.assertEqual(again["qwen4-gsq-abliterated:35b"], 65536)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["other:7b"], 8192)

    def test_a_size_off_the_ladder_is_refused(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "context-overrides.json"
            with self.assertRaises(ContextPatchError):
                update_override(path, "qwen4-gsq:35b", 1000)


class ServicePatchTest(unittest.TestCase):
    def test_stock_and_the_old_qwen_patch_both_grow_the_reader(self):
        override = "/app/storage/nomad-turbo/context-overrides.json"
        patched = patch_service(STOCK, override)
        self.assertIn(MARKER, patched)
        self.assertIn("const forced", patched)
        self.assertIn(override, patched)
        self.assertNotIn("const kvBytesPerToken", patched)
        self.assertEqual(patch_service(patched, override), patched)
        legacy = patch_service(LEGACY, override)
        self.assertIn(MARKER, legacy)
        self.assertNotIn(LEGACY_MARKER, legacy)
        self.assertNotIn("/qwen4/i", legacy)
        self.assertEqual(legacy.count("const forced"), 1)
        remote = patch_service(STOCK_REMOTE, override)
        self.assertIn(MARKER, remote)
        self.assertIn("unknownMemoryDefault: remote ? UNKNOWN_BACKEND_CONTEXT : undefined", remote)
        self.assertIn("const remote = await this._isRemoteBackend();", remote)
        self.assertEqual(remote.count("const forced"), 1)
        self.assertEqual(patch_service(remote, override), remote)
        with self.assertRaises(ContextPatchError):
            patch_service("not the service", override)


class SentenceTest(unittest.TestCase):
    def test_a_saved_number_is_what_the_sentence_says_chat_uses(self):
        advice = {"used": {"context": 4096}, "fit": {"context": 4096}}
        sentence = context_sentence(advice, 1048576, None, 65536)
        self.assertIn("Chat uses the saved 65536.", sentence)
        self.assertIn("saved number is kept", sentence)
        self.assertNotIn("NOMAD will use 4096", sentence)


if __name__ == "__main__":
    unittest.main()
