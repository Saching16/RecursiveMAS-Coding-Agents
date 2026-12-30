"""Local Hugging Face chat model wrapper with `bind_tools` and transformers 5.x cache guards.

Closes the Gate 1 traps catalogued in `PLAN.md` §11:
1. `bind_tools` is implemented via `tool_calling.format_tools` and Hermes
   `<tool_call>` responses are parsed back via `tool_calling.extract_tool_calls`.
2. `cache_seq_len(past)` reads `past.get_seq_length()` on `Cache`/`DynamicCache`
   objects with a legacy tuple fallback — never `past[0][0].shape[-2]`.
3. `crop_cache(past, num_tokens_to_remove)` uses negative-index semantics and
   verifies the exact post-crop sequence length (`max(0, seq_len - n)`).
4. `generate_with_cache` never passes explicit `cache_position` into
   `model.generate(...)` alongside primed `past_key_values`.

Inherits `langchain_core.language_models.chat_models.BaseChatModel` when
`langchain_core` is installed, and falls back to a lightweight compatible base
class when absent so unit tests and `--smoke` runs work inside `.venv`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from .instrumentation import CallRecord, RunMetrics
from .tool_calling import extract_tool_calls, format_tools, lc_messages_to_hf

LATENT_SLOT = "<|latent_handoff|>"

try:
    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models.chat_models import BaseChatModel as _LCBaseChatModel
    from langchain_core.messages import AIMessage as _LCAIMessage
    from langchain_core.messages import BaseMessage as _LCBaseMessage
    from langchain_core.outputs import ChatGeneration as _LCChatGeneration
    from langchain_core.outputs import ChatResult as _LCChatResult
    from pydantic import ConfigDict as _PydanticConfigDict

    HAS_LANGCHAIN_CORE = True
except ImportError:
    CallbackManagerForLLMRun = Any  # type: ignore[misc, assignment]
    _LCBaseChatModel = None
    _LCAIMessage = None
    _LCBaseMessage = None
    _LCChatGeneration = None
    _LCChatResult = None
    _PydanticConfigDict = None
    HAS_LANGCHAIN_CORE = False


@dataclass
class SimpleMessage:
    """Lightweight message fallback compatible with `lc_messages_to_hf`."""

    type: str = "human"
    content: str = ""
    name: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.content


@dataclass
class SimpleAIMessage(SimpleMessage):
    type: str = "ai"


@dataclass
class SimpleChatGeneration:
    message: Any
    generation_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimpleChatResult:
    generations: list[SimpleChatGeneration]
    llm_output: dict[str, Any] = field(default_factory=dict)


class SyntheticChatTokenizer:
    """Deterministic byte-level tokenizer (vocab_size=256) for CPU `--smoke` tests.

    Avoids any network/checkpoint download while supporting `apply_chat_template`
    with Hermes-style tool schema rendering and lossless ASCII encode/decode.
    """

    def __init__(self, vocab_size: int = 256) -> None:
        if vocab_size < 132:
            raise ValueError(f"vocab_size must be >= 132 for ASCII byte encoding, got {vocab_size}")
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token = "<pad>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.padding_side = "left"
        self.truncation_side = "left"
        self.chat_template = "synthetic_hermes"
        self._offset = 3  # reserve 0=pad, 1=bos, 2=eos

    def _encode_str(self, text: str) -> list[int]:
        raw = text.encode("utf-8", errors="replace")
        span = self.vocab_size - self._offset
        return [self._offset + (b % span) for b in raw]

    def __call__(
        self,
        text: str | Sequence[str],
        *,
        return_tensors: str | None = None,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        padding: bool = False,
    ) -> dict[str, Any]:
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        encoded: list[list[int]] = []
        for item in texts:
            ids = self._encode_str(item)
            if add_special_tokens:
                ids = [self.bos_token_id] + ids
            if truncation and max_length is not None and len(ids) > max_length:
                ids = ids[-max_length:] if self.truncation_side == "left" else ids[:max_length]
            encoded.append(ids)

        if padding and len(encoded) > 1:
            max_len = max(len(seq) for seq in encoded)
            padded_ids: list[list[int]] = []
            masks: list[list[int]] = []
            for seq in encoded:
                pad_n = max_len - len(seq)
                if self.padding_side == "left":
                    padded_ids.append([self.pad_token_id] * pad_n + seq)
                    masks.append([0] * pad_n + [1] * len(seq))
                else:
                    padded_ids.append(seq + [self.pad_token_id] * pad_n)
                    masks.append([1] * len(seq) + [0] * pad_n)
        else:
            padded_ids = encoded
            masks = [[1] * len(seq) for seq in encoded]

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded_ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }
        if single:
            return {"input_ids": padded_ids[0], "attention_mask": masks[0]}
        return {"input_ids": padded_ids, "attention_mask": masks}

    def decode(self, token_ids: Sequence[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if torch.is_tensor(token_ids):
            ids = token_ids.detach().cpu().tolist()
        else:
            ids = [int(x) for x in token_ids]
        out_bytes = bytearray()
        for tok in ids:
            if tok in (self.pad_token_id, self.bos_token_id, self.eos_token_id):
                if skip_special_tokens:
                    continue
                continue
            byte_val = (tok - self._offset) % 256
            out_bytes.append(byte_val)
        return out_bytes.decode("utf-8", errors="replace")

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str | list[int]:
        del enable_thinking
        parts: list[str] = []
        if tools:
            tool_block = "\n".join(json.dumps(t, sort_keys=True) for t in tools)
            parts.append(
                "<|im_start|>system\n"
                "You may call tools using <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>.\n"
                f"<tools>\n{tool_block}\n</tools><|im_end|>\n"
            )
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        rendered = "".join(parts)
        if tokenize:
            return self._encode_str(rendered)
        return rendered


def cache_seq_len(past: Any) -> int:
    """Return KV cache sequence length safely across transformers 5.x `Cache` and legacy tuples.

    Never subscripts `DynamicCache` (`past[0][0].shape[-2]` raises `TypeError` in
    transformers 5.x; see `PLAN.md` §11).
    """
    if past is None:
        return 0
    get_seq_length = getattr(past, "get_seq_length", None)
    if callable(get_seq_length):
        return int(get_seq_length())
    if isinstance(past, (tuple, list)):
        if not past:
            return 0
        first_layer = past[0]
        if isinstance(first_layer, (tuple, list)) and first_layer and torch.is_tensor(first_layer[0]):
            return int(first_layer[0].shape[-2])
    raise TypeError(f"Unsupported KV cache type for cache_seq_len: {type(past).__name__}")


def crop_cache(past: Any, num_tokens_to_remove: int) -> Any:
    """Remove `num_tokens_to_remove` tokens from the end of a KV cache.

    Guards against `Cache.crop()` positive-index legacy semantics (`PLAN.md` §11):
    `past.crop(5)` truncates TO 5 tokens rather than removing 5 tokens. This
    helper uses negative-index semantics (`past.crop(-n)`) and verifies the exact
    resulting `cache_seq_len(past) == max(0, before - n)`.
    """
    if num_tokens_to_remove < 0:
        raise ValueError(f"num_tokens_to_remove must be >= 0, got {num_tokens_to_remove}")
    if past is None or num_tokens_to_remove == 0:
        return past

    before = cache_seq_len(past)
    target_len = max(0, before - num_tokens_to_remove)

    crop_fn = getattr(past, "crop", None)
    if callable(crop_fn):
        if target_len == 0:
            crop_fn(0)
        else:
            crop_fn(-num_tokens_to_remove)
        after = cache_seq_len(past)
        if after != target_len:
            # Defensive fallback if a Cache subclass expects absolute max_length.
            crop_fn(target_len)
            after = cache_seq_len(past)
        if after != target_len:
            raise RuntimeError(
                f"crop_cache failed to reach target length {target_len} "
                f"(before={before}, removed={num_tokens_to_remove}, after={after})"
            )
        return past

    if isinstance(past, (tuple, list)):
        cropped_layers = []
        for layer in past:
            if isinstance(layer, (tuple, list)) and len(layer) >= 2:
                k, v = layer[0], layer[1]
                rest = tuple(layer[2:])
                cropped_layers.append((k[..., :target_len, :], v[..., :target_len, :], *rest))
            else:
                raise TypeError(f"Malformed legacy KV cache layer: {type(layer).__name__}")
        result: Any = tuple(cropped_layers) if isinstance(past, tuple) else cropped_layers
        after = cache_seq_len(result)
        if after != target_len:
            raise RuntimeError(
                f"crop_cache legacy tuple mismatch: expected {target_len}, got {after}"
            )
        return result

    raise TypeError(f"Unsupported KV cache type for crop_cache: {type(past).__name__}")


@torch.no_grad()
def generate_with_cache(
    model: Any,
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any = None,
    max_new_tokens: int = 32,
    do_sample: bool = False,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
    **generate_kwargs: Any,
) -> torch.Tensor:
    """Run `model.generate` safely with optional primed `past_key_values`.

    Never passes explicit `cache_position` into `model.generate(...)` alongside
    primed `past_key_values` (`PLAN.md` §11: transformers 5.x rejects it with
    `ValueError: model_kwargs not used by the model`).
    """
    clean_kwargs = dict(generate_kwargs)
    if past_key_values is not None:
        clean_kwargs.pop("cache_position", None)

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    gen_args: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(do_sample),
    }
    if past_key_values is not None:
        gen_args["past_key_values"] = past_key_values
    if pad_token_id is not None:
        gen_args["pad_token_id"] = pad_token_id
    if eos_token_id is not None:
        gen_args["eos_token_id"] = eos_token_id
    gen_args.update(clean_kwargs)
    return model.generate(**gen_args)


@torch.no_grad()
def generate_from_embeds(
    model: Any,
    inputs_embeds: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    max_new_tokens: int = 32,
    do_sample: bool = False,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
    **generate_kwargs: Any,
) -> torch.Tensor:
    """Run `model.generate(inputs_embeds=...)` with finiteness & cache guards."""
    if not torch.isfinite(inputs_embeds).all():
        raise ValueError("inputs_embeds contains NaN or Inf before receiver generation")

    clean_kwargs = dict(generate_kwargs)
    if clean_kwargs.get("past_key_values") is not None:
        clean_kwargs.pop("cache_position", None)

    if attention_mask is None:
        attention_mask = torch.ones(
            inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device
        )

    gen_args: dict[str, Any] = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(do_sample),
    }
    if pad_token_id is not None:
        gen_args["pad_token_id"] = pad_token_id
    if eos_token_id is not None:
        gen_args["eos_token_id"] = eos_token_id
    gen_args.update(clean_kwargs)
    return model.generate(**gen_args)


def _normalize_messages_to_hf(messages: Sequence[Any]) -> list[dict[str, str]]:
    """Accept LangChain `BaseMessage`, `SimpleMessage`, or raw `{"role", "content"}` dicts."""
    if not messages:
        return []
    if all(isinstance(m, Mapping) for m in messages):
        return [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in messages]
    return lc_messages_to_hf(list(messages))


def _render_prompt_text(
    tokenizer: Any,
    messages: Sequence[Any],
    tools: list[dict[str, Any]] | None = None,
) -> str:
    hf_msgs = _normalize_messages_to_hf(messages)
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn) and getattr(tokenizer, "chat_template", None):
        try:
            rendered = apply_fn(
                hf_msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str):
                return rendered
        except TypeError:
            rendered = apply_fn(
                hf_msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str):
                return rendered

    parts: list[str] = []
    if tools:
        tool_json = "\n".join(json.dumps(t, sort_keys=True) for t in tools)
        parts.append(
            f"<|im_start|>system\n<tools>\n{tool_json}\n</tools><|im_end|>\n"
        )
    for msg in hf_msgs:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _make_ai_message(content: str, tool_calls: list[dict[str, Any]]) -> Any:
    if HAS_LANGCHAIN_CORE and _LCAIMessage is not None:
        return _LCAIMessage(content=content, tool_calls=tool_calls)
    return SimpleAIMessage(content=content, tool_calls=tool_calls)


def _make_chat_result(message: Any, llm_output: dict[str, Any]) -> Any:
    if HAS_LANGCHAIN_CORE and _LCChatGeneration is not None and _LCChatResult is not None:
        return _LCChatResult(
            generations=[_LCChatGeneration(message=message)],
            llm_output=llm_output,
        )
    return SimpleChatResult(
        generations=[SimpleChatGeneration(message=message)],
        llm_output=llm_output,
    )


class _BoundChatModel:
    """Fallback RunnableBinding-style wrapper returned by `.bind(...)` without langchain_core."""

    def __init__(self, target: Any, bound_kwargs: dict[str, Any]) -> None:
        self.target = target
        self.kwargs = dict(bound_kwargs)

    def bind(self, **kwargs: Any) -> "_BoundChatModel":
        merged = dict(self.kwargs)
        merged.update(kwargs)
        return _BoundChatModel(self.target, merged)

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> "_BoundChatModel":
        formatted = format_tools(tools)
        extra = dict(kwargs)
        if tool_choice is not None:
            extra["tool_choice"] = tool_choice
        return self.bind(tools=formatted, **extra)

    def invoke(self, messages: Sequence[Any], **kwargs: Any) -> Any:
        merged = dict(self.kwargs)
        merged.update(kwargs)
        return self.target.invoke(messages, **merged)

    def _generate(self, messages: Sequence[Any], **kwargs: Any) -> Any:
        merged = dict(self.kwargs)
        merged.update(kwargs)
        return self.target._generate(messages, **merged)


class _LocalHFChatModelCore:
    """Shared generation, tool-binding, and latent-injection logic."""

    model: Any
    tokenizer: Any
    max_new_tokens: int
    do_sample: bool
    temperature: float
    device: str
    metrics: RunMetrics | None
    slot_marker: str

    @property
    def _llm_type(self) -> str:
        return "local_hf_latent_chat"

    def _resolve_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device(self.device)

    def _encode_ids(self, text: str) -> list[int]:
        if not text:
            return []
        encoded = self.tokenizer(text, add_special_tokens=False)
        ids = encoded["input_ids"]
        if torch.is_tensor(ids):
            ids = ids.squeeze(0).tolist()
        elif ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    def _build_inputs_embeds_with_latent(
        self,
        prompt_text: str,
        latent_bundle: torch.Tensor,
        *,
        slot_marker: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        marker = slot_marker or self.slot_marker
        device = self._resolve_device()
        embed_layer = self.model.get_input_embeddings()
        embed_dtype = embed_layer.weight.dtype
        hidden_size = int(embed_layer.weight.size(-1))

        bundle = latent_bundle
        if bundle.dim() == 2:
            bundle = bundle.unsqueeze(0)
        if bundle.dim() != 3:
            raise ValueError(f"latent_bundle must be 2D [T, D] or 3D [1, T, D], got {tuple(bundle.shape)}")
        if bundle.size(-1) != hidden_size:
            raise ValueError(
                f"latent_bundle hidden dim {bundle.size(-1)} != model hidden_size {hidden_size}"
            )
        if not torch.isfinite(bundle).all():
            raise ValueError("latent_bundle contains NaN or Inf")
        bundle = bundle.to(device=device, dtype=embed_dtype)

        if marker and marker in prompt_text:
            prefix_text, suffix_text = prompt_text.split(marker, 1)
        else:
            prefix_text, suffix_text = prompt_text, ""

        prefix_ids = self._encode_ids(prefix_text)
        suffix_ids = self._encode_ids(suffix_text)
        parts: list[torch.Tensor] = []
        if prefix_ids:
            p_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=device)
            parts.append(embed_layer(p_tensor).to(embed_dtype))
        parts.append(bundle)
        if suffix_ids:
            s_tensor = torch.tensor([suffix_ids], dtype=torch.long, device=device)
            parts.append(embed_layer(s_tensor).to(embed_dtype))

        inputs_embeds = torch.cat(parts, dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)
        text_prompt_tokens = len(prefix_ids) + len(suffix_ids)
        return inputs_embeds, attention_mask, text_prompt_tokens

    def generate_with_latent(
        self,
        messages: Sequence[Any],
        *,
        latent_bundle: torch.Tensor | None = None,
        slot_marker: str | None = None,
        tools: Sequence[Any] | None = None,
        max_new_tokens: int | None = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Run one turn with optional post-outer-link `latent_bundle` injection."""
        t0 = time.perf_counter()
        formatted_tools: list[dict[str, Any]] | None
        if tools is None:
            formatted_tools = None
        elif isinstance(tools, list) and tools and isinstance(tools[0], dict) and tools[0].get("type") == "function":
            formatted_tools = tools  # already formatted OpenAI schemas
        else:
            formatted_tools = format_tools(tools)

        prompt_text = _render_prompt_text(self.tokenizer, messages, tools=formatted_tools)
        max_toks = int(max_new_tokens if max_new_tokens is not None else self.max_new_tokens)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        gen_extra: dict[str, Any] = {}
        if self.do_sample:
            gen_extra["temperature"] = float(self.temperature)
        # Drop middleware/langchain metadata keys that HF generate does not consume.
        for key in ("top_p", "top_k", "repetition_penalty"):
            if key in kwargs and kwargs[key] is not None:
                gen_extra[key] = kwargs[key]

        if latent_bundle is not None:
            inputs_embeds, attention_mask, prompt_tokens = self._build_inputs_embeds_with_latent(
                prompt_text, latent_bundle, slot_marker=slot_marker
            )
            latent_steps = int(latent_bundle.shape[-2])
            sequences = generate_from_embeds(
                self.model,
                inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_toks,
                do_sample=self.do_sample,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                **gen_extra,
            )
            # In transformers 5.x, generate(inputs_embeds=...) returns ONLY newly
            # generated tokens [B, new_tokens]. Guard against custom models that echo.
            prompt_seq_len = int(inputs_embeds.size(1))
            if sequences.size(1) > max_toks and sequences.size(1) >= prompt_seq_len:
                new_tokens = sequences[0, prompt_seq_len:]
            else:
                new_tokens = sequences[0]
            call_kind = "prime"
        else:
            device = self._resolve_device()
            prompt_ids = self._encode_ids(prompt_text)
            if not prompt_ids:
                prompt_ids = [getattr(self.tokenizer, "bos_token_id", 1) or 1]
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
            prompt_tokens = int(input_ids.size(1))
            latent_steps = 0
            sequences = generate_with_cache(
                self.model,
                input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                max_new_tokens=max_toks,
                do_sample=self.do_sample,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                **gen_extra,
            )
            new_tokens = sequences[0, prompt_tokens:] if sequences.size(1) > prompt_tokens else sequences[0]
            call_kind = "generate"

        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        content, tool_calls = extract_tool_calls(raw_text)
        completion_tokens = int(new_tokens.numel())
        wall_seconds = time.perf_counter() - t0

        if self.metrics is not None:
            self.metrics.add(
                CallRecord(
                    kind=call_kind,
                    prompt_tokens=prompt_tokens,
                    generated_tokens=completion_tokens,
                    latent_steps=latent_steps,
                    forward_passes=1 + completion_tokens,
                    wall_seconds=wall_seconds,
                )
            )

        message = _make_ai_message(content=content, tool_calls=tool_calls)
        llm_output = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latent_steps": latent_steps,
            "wall_clock_seconds": wall_seconds,
            "rendered_prompt": prompt_text,
            "raw_text": raw_text,
            "used_latent_injection": latent_bundle is not None,
        }
        return _make_chat_result(message=message, llm_output=llm_output)


if HAS_LANGCHAIN_CORE and _LCBaseChatModel is not None:

    class LocalHFChatModel(_LocalHFChatModelCore, _LCBaseChatModel):  # type: ignore[misc]
        """LangChain `BaseChatModel` wrapping a local HF model + `inputs_embeds` injection."""

        model_config = _PydanticConfigDict(arbitrary_types_allowed=True)  # type: ignore[misc]

        model: Any
        tokenizer: Any
        max_new_tokens: int = 128
        do_sample: bool = False
        temperature: float = 0.0
        device: str = "cpu"
        metrics: Any = None
        slot_marker: str = LATENT_SLOT

        def bind_tools(
            self,
            tools: Sequence[Any],
            *,
            tool_choice: str | None = None,
            **kwargs: Any,
        ) -> Any:
            formatted = format_tools(tools)
            bind_kwargs = dict(kwargs)
            if tool_choice is not None:
                bind_kwargs["tool_choice"] = tool_choice
            return self.bind(tools=formatted, **bind_kwargs)

        def _generate(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> Any:
            del stop, run_manager
            return self.generate_with_latent(messages, **kwargs)

else:

    class LocalHFChatModel(_LocalHFChatModelCore):  # type: ignore[no-redef]
        """Fallback `BaseChatModel`-compatible local HF wrapper when `langchain_core` is absent."""

        def __init__(
            self,
            model: Any,
            tokenizer: Any,
            *,
            max_new_tokens: int = 128,
            do_sample: bool = False,
            temperature: float = 0.0,
            device: str = "cpu",
            metrics: RunMetrics | None = None,
            slot_marker: str = LATENT_SLOT,
        ) -> None:
            self.model = model
            self.tokenizer = tokenizer
            self.max_new_tokens = max_new_tokens
            self.do_sample = do_sample
            self.temperature = temperature
            self.device = device
            self.metrics = metrics
            self.slot_marker = slot_marker

        def bind(self, **kwargs: Any) -> _BoundChatModel:
            return _BoundChatModel(self, kwargs)

        def bind_tools(
            self,
            tools: Sequence[Any],
            *,
            tool_choice: str | None = None,
            **kwargs: Any,
        ) -> _BoundChatModel:
            formatted = format_tools(tools)
            bind_kwargs = dict(kwargs)
            if tool_choice is not None:
                bind_kwargs["tool_choice"] = tool_choice
            return self.bind(tools=formatted, **bind_kwargs)

        def _generate(
            self,
            messages: Sequence[Any],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> SimpleChatResult:
            del stop, run_manager
            return self.generate_with_latent(messages, **kwargs)

        def invoke(self, messages: Sequence[Any], **kwargs: Any) -> SimpleAIMessage:
            result = self._generate(messages, **kwargs)
            return result.generations[0].message


def generate_bound(chat_model: Any, messages: Sequence[Any], **kwargs: Any) -> Any:
    """Call `_generate` on a `bind_tools(...)` result without losing the bound tools.

    LangChain's `RunnableBinding` proxies `_generate` straight to the wrapped model and
    drops its bound kwargs, so calling it directly renders a prompt with no tool schemas.
    """
    bound = getattr(chat_model, "bound", None)
    if bound is None:
        return chat_model._generate(messages, **kwargs)
    return bound._generate(messages, **{**chat_model.kwargs, **kwargs})
