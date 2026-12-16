"""Streaming counterpart of SwitchGLU for the expert-streaming path.

Same forward signature as ``SwitchGLU`` (``forward(x, indices)``), but
holds no expert weights: each routed expert's (gate, up, down) matrices
come from an ``expert_provider(expert_id)`` callable, which the
streaming loader binds to the weight store and LRU expert cache.
Inference only.
"""

import torch.nn as nn
import torch.nn.functional as F

from .switch_layers import SwiGLU, _grouped_expert_forward


class StreamingSwitchGLU(nn.Module):
    def __init__(self, input_dims, hidden_dims, num_experts, expert_provider,
                 activation=None):
        super().__init__()
        self.input_dims = input_dims
        self.hidden_dims = hidden_dims
        self.num_experts = num_experts
        self.expert_provider = expert_provider
        self.activation = activation if activation is not None else SwiGLU()

    def forward(self, x, indices):
        if self.training:
            raise RuntimeError(
                "StreamingSwitchGLU is inference-only; training or LoRA "
                "on streamed experts is not supported. Load without "
                "memory_budget for training."
            )

        # Fetch the routed set in parallel first when the provider
        # supports it (disk reads + device copies overlap); compute
        # below then hits the cache. Providers without prefetch, or
        # a cache too small for the whole routed set, fetch on demand.
        prefetch_many = getattr(self.expert_provider, "prefetch_many", None)
        if prefetch_many is not None:
            prefetch_many(indices.unique().tolist())

        def expert_fn(tokens, expert_id):
            gate_w, up_w, down_w = self.expert_provider(expert_id)
            gate = F.linear(tokens, gate_w)
            up = F.linear(tokens, up_w)
            return F.linear(self.activation(up, gate), down_w)

        return _grouped_expert_forward(x, indices, expert_fn)

    def extra_repr(self):
        return (
            f"input_dims={self.input_dims}, hidden_dims={self.hidden_dims}, "
            f"num_experts={self.num_experts}, streamed=True"
        )
