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


class InferenceEngine(BaseEngine):
    """Inference engine with generation and chat support."""

    def __init__(self, model_name, device=None, tensor_parallel=None, bits=16,
                 offload=False, memory_budget=None, expert_cache=None,
                 group_size=64):
        super().__init__(
            model_name, device, tensor_parallel, bits, offload,
            memory_budget=memory_budget, expert_cache=expert_cache,
            group_size=group_size,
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

    def chat(self, messages: List[dict], max_tokens: int = 128, temperature: float = 0.7, enable_thinking: bool = False) -> str:
        """Chat format generation."""
        chat_prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        input_ids = self.tokenizer.encode(chat_prompt, add_special_tokens=True)
        generated = self._generate_ids(input_ids, max_tokens, temperature)
        return self.tokenizer.decode(generated, skip_special_tokens=True)
