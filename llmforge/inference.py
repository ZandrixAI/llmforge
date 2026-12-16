"""
LLMForge - Clean Inference Engine
Works on CPU, GPU (CUDA), MPS (Apple Silicon), and TPU.
"""

from typing import List

import torch
import torch.nn.functional as F

from llmforge.base_engine import BaseEngine, _torch_device
from llmforge.generate import generate_step
from llmforge.models.cache import make_prompt_cache
from llmforge.sample_utils import make_sampler
from llmforge.tool_calling import ChatResult, ToolCallError, parse_tool_calls


class InferenceEngine(BaseEngine):
    """Inference engine with generation and chat support."""

    def __init__(self, model_name, device=None, tensor_parallel=None, bits=16,
                 offload=False, memory_budget=None, expert_cache=None,
                 group_size=64, trust_remote_code=False):
        super().__init__(
            model_name, device, tensor_parallel, bits, offload,
            memory_budget=memory_budget, expert_cache=expert_cache,
            group_size=group_size, trust_remote_code=trust_remote_code,
        )
        self.eos_token_ids = self._get_eos_ids()

    def _sample_token(self, logits, temperature=1.0):
        if temperature <= 0:
            return torch.argmax(logits).item()
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).item()

    def _generate_ids(self, input_ids, max_tokens, temperature):
        """Generate token ids through generate_step with a fresh KV cache.

        The prompt is prefilled once and each step after that forwards a
        single token, instead of re-running the whole sequence per token.
        """
        if max_tokens <= 0:
            return []
        prompt = torch.tensor(input_ids, device=_torch_device(self.device))
        # temperature <= 0 stays greedy: generate_step's default sampler
        # is argmax. Above 0, use the same sampler the CLI/server use.
        sampler = make_sampler(temp=temperature) if temperature > 0 else None
        generated = []
        with torch.no_grad():
            for token_id, _logprobs in generate_step(
                prompt,
                self.model,
                max_tokens=max_tokens,
                sampler=sampler,
                prompt_cache=make_prompt_cache(self.model),
            ):
                if token_id in self.eos_token_ids:
                    break
                generated.append(token_id)
        return generated

    def generate(self, prompt: str, max_tokens: int = 128, temperature: float = 0.7) -> str:
        """Plain text generation."""
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        generated = self._generate_ids(input_ids, max_tokens, temperature)
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def _chat_once(self, messages, tools, max_tokens, temperature):
        kwargs = {"tools": tools} if tools else {}
        chat_prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **kwargs
        )
        input_ids = self.tokenizer.encode(chat_prompt, add_special_tokens=True)
        generated = self._generate_ids(input_ids, max_tokens, temperature)
        # Keep special tokens when tools are in play: the tool-call
        # markers are special tokens on most tokenizers.
        return self.tokenizer.decode(
            generated, skip_special_tokens=not tools
        )

    def chat(self, messages: List[dict], max_tokens: int = 128, temperature: float = 0.7, enable_thinking: bool = False, tools=None):
        """Chat format generation.

        Without tools, returns the reply as a plain string (unchanged
        behaviour). With tools=[...] (OpenAI-style function schemas),
        returns a ChatResult with content and validated tool_calls —
        the same structured call the HTTP server returns. llmforge
        only proposes calls; executing them is the caller's job.
        """
        if not tools:
            return self._chat_once(messages, None, max_tokens, temperature)
        if not getattr(self.tokenizer, "has_tool_calling", False):
            raise ValueError(
                "Received tools but model does not support tool calling. "
                "If you think this is an error, file an issue here: "
                "https://github.com/llmforge/llmforge/issues"
            )
        raw = self._chat_once(messages, tools, max_tokens, temperature)
        try:
            content, calls = parse_tool_calls(
                raw, tools,
                parser=getattr(self.tokenizer, "tool_parser", None),
                start=getattr(self.tokenizer, "tool_call_start", None),
                end=getattr(self.tokenizer, "tool_call_end", None),
            )
        except ToolCallError as first_error:
            # One repair retry with the validation error fed back.
            retry_messages = list(messages) + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        f"That tool call was invalid: {first_error}. "
                        "Reply with a corrected tool call using only the "
                        "provided tools and argument types."
                    ),
                },
            ]
            raw = self._chat_once(retry_messages, tools, max_tokens, temperature)
            try:
                content, calls = parse_tool_calls(
                    raw, tools,
                    parser=getattr(self.tokenizer, "tool_parser", None),
                    start=getattr(self.tokenizer, "tool_call_start", None),
                    end=getattr(self.tokenizer, "tool_call_end", None),
                )
            except ToolCallError as second_error:
                raise ToolCallError(
                    f"tool call still invalid after one repair retry: "
                    f"{second_error} (first error: {first_error})"
                ) from second_error
        return ChatResult(content=content, tool_calls=calls)
