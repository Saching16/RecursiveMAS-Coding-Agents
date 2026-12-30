"""Scripted models for `run_exp0.py --smoke`.

Each call runs the real path (render, embed, latent injection, `generate`) on tiny random
weights, then replaces the meaningless output with the next scripted reply. The replies use
each checkpoint's own tool-call format: XML for the Qwen3.5 orchestrator, JSON for the
Qwen2.5-Coder worker.
"""

from __future__ import annotations

import json
import zlib
from typing import Any

import torch

from .hf_chat_model import LocalHFChatModel, SyntheticChatTokenizer


class WordTokenizer(SyntheticChatTokenizer):
    """One hashed id per word. Deep Agents prompts are too long for byte tokens on CPU."""

    def _encode_str(self, text: str) -> list[int]:
        span = self.vocab_size - self._offset
        return [self._offset + zlib.crc32(word.encode()) % span for word in text.split()]


class ScriptedChatModel(LocalHFChatModel):
    script: list[str]

    def _decode(self, new_tokens: torch.Tensor) -> str:
        if not self.script:
            raise RuntimeError("smoke script ran out of replies")
        return self.script.pop(0)


def _json_call(name: str, **arguments: Any) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


def _xml_call(name: str, **arguments: str) -> str:
    params = "\n".join(f"<parameter={key}>\n{value}\n</parameter>" for key, value in arguments.items())
    return f"<tool_call>\n<function={name}>\n{params}\n</function>\n</tool_call>"


def golden_scripts() -> dict[str, list[str]]:
    """Replies that solve the golden task over two delegation rounds."""
    return {
        "orchestrator": [
            _xml_call("task", subagent_type="worker", description="Add throughput_mib_s to srcpkg/stats.py."),
            _xml_call("task", subagent_type="worker", description="Report throughput in srcpkg/report.py."),
            _xml_call("run_tests"),
            "Throughput is reported and the tests pass.",
        ],
        "worker": [
            _json_call("read_file", file_path="/srcpkg/stats.py"),
            _json_call(
                "edit_file",
                file_path="/srcpkg/stats.py",
                old_string="    return to_mebibytes(max(samples))\n",
                new_string=(
                    "    return to_mebibytes(max(samples))\n\n\n"
                    "def throughput_mib_s(samples: Sequence[int], seconds: float) -> float:\n"
                    '    """Average throughput in mebibytes per second."""\n'
                    "    if seconds <= 0:\n        return 0.0\n"
                    "    return to_mebibytes(total_bytes(samples)) / seconds\n"
                ),
            ),
            "Added throughput_mib_s, in mebibytes per second.",
            _json_call(
                "edit_file",
                file_path="/srcpkg/report.py",
                old_string="import peak_mib, total_bytes",
                new_string="import peak_mib, throughput_mib_s, total_bytes",
            ),
            _json_call(
                "edit_file",
                file_path="/srcpkg/report.py",
                old_string='MiB",\n    ]',
                new_string='MiB",\n        f"throughput: {throughput_mib_s(samples, seconds):.2f} MiB/s",\n    ]',
            ),
            "summarize() now reports throughput in MiB/s.",
        ],
    }
