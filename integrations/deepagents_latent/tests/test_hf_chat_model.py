"""Unit tests covering PLAN.md §11 transformers 5.x traps and `hf_chat_model.py`.

Run with: .venv/bin/python -m unittest discover -s integrations/deepagents_latent/tests -p 'test_*.py' -v
"""

from __future__ import annotations

import pathlib
import sys
import unittest
from unittest import mock

_INTEGRATIONS_DIR = str(pathlib.Path(__file__).resolve().parents[2])
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from deepagents_latent import hf_chat_model
from deepagents_latent.hf_chat_model import (
    LATENT_SLOT,
    LocalHFChatModel,
    SimpleMessage,
    SyntheticChatTokenizer,
    cache_seq_len,
    crop_cache,
    generate_with_cache,
)
from deepagents_latent.instrumentation import RunMetrics


def _tiny_qwen2(seed: int = 42, hidden_size: int = 32) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    return Qwen2ForCausalLM(cfg).eval()


class _FixedEmitModel:
    """Minimal HF-like model stub that echoes a fixed Hermes `<tool_call>` token sequence."""

    def __init__(self, tokenizer: SyntheticChatTokenizer, reply_text: str) -> None:
        self._tok = tokenizer
        self._reply_ids = tokenizer(reply_text, add_special_tokens=False)["input_ids"]
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self._param])

    def generate(self, *, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        reply = torch.tensor([self._reply_ids], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, reply], dim=1)


class PlanSection11TrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = _tiny_qwen2(seed=42, hidden_size=32)
        cls.tokenizer = SyntheticChatTokenizer(vocab_size=256)

    def test_bind_tools_and_hermes_tool_call_roundtrip(self) -> None:
        def read_file(path: str) -> str:
            """Read a repository file.

            Args:
                path: Relative path to the file.
            """
            return path

        reply = (
            "Checking stats module first.\n"
            '<tool_call>\n{"name": "read_file", "arguments": {"path": "srcpkg/stats.py"}}\n</tool_call>'
        )
        stub_model = _FixedEmitModel(self.tokenizer, reply)
        chat = LocalHFChatModel(model=stub_model, tokenizer=self.tokenizer, max_new_tokens=128)
        bound = chat.bind_tools([read_file])

        prompts: list[str] = []

        def record(*args, **kwargs):
            prompts.append(render(*args, **kwargs))
            return prompts[-1]

        render = hf_chat_model.render_prompt_text
        with mock.patch.object(hf_chat_model, "render_prompt_text", record):
            msg = bound.invoke([{"role": "user", "content": "Inspect srcpkg/stats.py"}])

        self.assertIn("<tools>", prompts[0])
        self.assertIn('"read_file"', prompts[0])
        self.assertEqual(msg.content, "Checking stats module first.")
        self.assertEqual(len(msg.tool_calls), 1)
        self.assertEqual(msg.tool_calls[0]["name"], "read_file")
        self.assertEqual(msg.tool_calls[0]["args"], {"path": "srcpkg/stats.py"})
        self.assertTrue(msg.tool_calls[0]["id"].startswith("call_"))

    def test_cache_seq_len_on_dynamic_cache_and_tuple_fallback(self) -> None:
        self.assertEqual(cache_seq_len(None), 0)

        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)
        with torch.no_grad():
            past = self.model(input_ids=ids, use_cache=True).past_key_values

        # Confirm the PLAN.md §11 trap exists in transformers 5.x (DynamicCache is not subscriptable).
        with self.assertRaises(TypeError):
            _ = past[0][0].shape[-2]  # type: ignore[index]

        self.assertEqual(cache_seq_len(past), 8)

        # Legacy tuple-of-tuples fallback: ((k, v), ...) with shape [B, H, T, D].
        legacy_past = (
            (torch.zeros(1, 4, 6, 8), torch.zeros(1, 4, 6, 8)),
            (torch.zeros(1, 4, 6, 8), torch.zeros(1, 4, 6, 8)),
        )
        self.assertEqual(cache_seq_len(legacy_past), 6)

    def test_crop_cache_asserts_exact_post_crop_length(self) -> None:
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)
        with torch.no_grad():
            past = self.model(input_ids=ids, use_cache=True).past_key_values

        self.assertEqual(cache_seq_len(past), 8)
        crop_cache(past, 3)
        # Positive-index bug would leave 3 tokens; negative-index semantics leaves 8 - 3 = 5.
        self.assertEqual(cache_seq_len(past), 5)

        crop_cache(past, 2)
        self.assertEqual(cache_seq_len(past), 3)

        crop_cache(past, 10)
        self.assertEqual(cache_seq_len(past), 0)

        # Legacy tuple fallback.
        legacy = ((torch.zeros(1, 4, 8, 8), torch.zeros(1, 4, 8, 8)),)
        cropped = crop_cache(legacy, 3)
        self.assertEqual(cache_seq_len(cropped), 5)
        cropped_empty = crop_cache(cropped, 9)
        self.assertEqual(cache_seq_len(cropped_empty), 0)

        with self.assertRaises(ValueError):
            crop_cache(past, -1)

    def test_generate_with_primed_dynamic_cache_without_cache_position_error(self) -> None:
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)
        with torch.no_grad():
            primed = self.model(input_ids=ids[:, :-1], use_cache=True).past_key_values
        self.assertEqual(cache_seq_len(primed), 7)

        # Even if a caller passes cache_position, generate_with_cache strips it cleanly.
        out = generate_with_cache(
            self.model,
            ids,
            attention_mask=torch.ones_like(ids),
            past_key_values=primed,
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=2,
            cache_position=torch.tensor([7]),
        )
        self.assertEqual(tuple(out.shape), (1, 12))

    def test_local_hf_chat_model_latent_injection_and_guards(self) -> None:
        metrics = RunMetrics(arm="Latent-DA", task_id="unit")
        chat = LocalHFChatModel(
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=4,
            metrics=metrics,
        )
        prompt = [SimpleMessage(content=f"First: {LATENT_SLOT} Second: {LATENT_SLOT} Answer:")]
        first, second = torch.randn(3, 32), torch.randn(2, 32)
        res = chat.generate_with_latent(prompt, latent_bundles=[first, second])
        self.assertEqual(res.llm_output["latent_steps"], 5)
        self.assertEqual(res.generations[0].message.response_metadata["latent_rows_injected"], 5)
        self.assertEqual([c.kind for c in metrics.calls], ["prime"])

        embeds, mask, text_tokens = chat._build_inputs_embeds_with_latents(
            f"ab{LATENT_SLOT}c{LATENT_SLOT}", [first, second]
        )
        self.assertEqual((tuple(embeds.shape), tuple(mask.shape), text_tokens), ((1, 8, 32), (1, 8), 3))
        self.assertTrue(torch.equal(embeds[0, 2:5], first))
        self.assertTrue(torch.equal(embeds[0, 6:8], second))

        for bad in (torch.full((3, 32), float("nan")), torch.zeros(3, 48)):
            with self.assertRaisesRegex(ValueError, "latent bundle"):
                chat.generate_with_latent(prompt, latent_bundles=[first, bad])
        with self.assertRaisesRegex(ValueError, "2 latent slots but 1 bundles"):
            chat.generate_with_latent(prompt, latent_bundles=[first])

    def test_prompt_longer_than_the_context_is_rejected(self) -> None:
        chat = LocalHFChatModel(model=self.model, tokenizer=self.tokenizer, max_new_tokens=4)
        with self.assertRaisesRegex(ValueError, "exceeds context 512"):
            chat.generate_with_latent([SimpleMessage(content="x" * 600)])


if __name__ == "__main__":
    unittest.main()
