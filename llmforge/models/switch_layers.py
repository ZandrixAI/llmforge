# Copyright © 2023-2024 Apple Inc.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activations import swiglu


def _grouped_expert_forward(x, indices, expert_fn):
    """Run expert_fn(tokens, expert_id) once per routed expert.

    x: (..., input_dims), indices: (..., top_k).
    Returns (..., top_k, output_dims).

    Grouping by expert avoids gathering a copy of every routed expert's
    weights per token (weight[indices] materializes top_k copies of the
    expert matrices), which dominated both time and memory for MoE
    models. Each expert's weight is used as a view via F.linear.
    """
    *token_shape, top_k = indices.shape
    tokens = x.reshape(-1, x.shape[-1])
    flat_indices = indices.reshape(-1, top_k)
    order = torch.argsort(flat_indices.flatten(), stable=True)
    sorted_experts = flat_indices.flatten()[order]
    counts = torch.bincount(
        sorted_experts, minlength=int(sorted_experts.max()) + 1
    ).tolist()
    routed_tokens = tokens[order // top_k]
    outputs = []
    start = 0
    for expert_id, count in enumerate(counts):
        if count == 0:
            continue
        outputs.append(expert_fn(routed_tokens[start : start + count], expert_id))
        start += count
    routed_out = torch.cat(outputs, dim=0)
    inv_order = torch.argsort(order)
    return routed_out[inv_order].reshape(*token_shape, top_k, -1)


class SwitchLinear(nn.Module):
    def __init__(
        self, input_dims: int, output_dims: int, num_experts: int, bias: bool = True
    ):
        super().__init__()
        scale = math.sqrt(1 / input_dims)
        self.weight = nn.Parameter(
            torch.empty(num_experts, output_dims, input_dims).uniform_(-scale, scale)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(num_experts, output_dims))
        else:
            self.bias = None

    @property
    def input_dims(self):
        return self.weight.shape[2]

    @property
    def output_dims(self):
        return self.weight.shape[1]

    @property
    def num_experts(self):
        return self.weight.shape[0]

    def forward(self, x, indices, sorted_indices=False):
        # indices selects which expert to use for each token.
        # Sorted path: x is (num_routed, input_dims) and indices is
        # (num_routed,), one expert per row.
        # Otherwise x is (..., input_dims) with indices (..., top_k), or
        # x is (..., top_k, input_dims) already expanded per expert.
        # Returns (..., top_k, output_dims), or (num_routed, output_dims)
        # on the sorted path.
        w = self.weight[indices]  # (..., output_dims, input_dims)
        if sorted_indices:
            x = torch.einsum("nod,nd->no", w, x)
        elif x.dim() == indices.dim():
            # One input vector per token, broadcast over the top-k experts.
            x = torch.einsum("...kod,...d->...ko", w, x)
        else:
            x = torch.einsum("...kod,...kd->...ko", w, x)
        if self.bias is not None:
            x = x + self.bias[indices]
        return x


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, gate):
        return swiglu(gate, x)


class SwitchGLU(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        activation=None,
        bias: bool = False,
    ):
        super().__init__()

        if activation is None:
            activation = SwiGLU()

        self.gate_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.up_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.down_proj = SwitchLinear(hidden_dims, input_dims, num_experts, bias=bias)
        self.activation = activation

    def forward(self, x, indices) -> torch.Tensor:
        # x: (..., input_dims), indices: (..., top_k)
        # returns (..., top_k, input_dims)
        if self.training:
            indices = indices.detach()

        def expert_fn(tokens, expert_id):
            gate = F.linear(
                tokens,
                self.gate_proj.weight[expert_id],
                None if self.gate_proj.bias is None else self.gate_proj.bias[expert_id],
            )
            up = F.linear(
                tokens,
                self.up_proj.weight[expert_id],
                None if self.up_proj.bias is None else self.up_proj.bias[expert_id],
            )
            return F.linear(
                self.activation(up, gate),
                self.down_proj.weight[expert_id],
                None if self.down_proj.bias is None else self.down_proj.bias[expert_id],
            )

        return _grouped_expert_forward(x, indices, expert_fn)


class SwitchMLP(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        activation=None,
        bias: bool = False,
    ):
        super().__init__()

        if activation is None:
            activation = nn.GELU()

        self.fc1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.fc2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=bias)
        self.activation = activation

    def forward(self, x, indices) -> torch.Tensor:
        # x: (..., input_dims), indices: (..., top_k)
        # returns (..., top_k, input_dims)
        if self.training:
            indices = indices.detach()

        def expert_fn(tokens, expert_id):
            hidden = F.linear(
                tokens,
                self.fc1.weight[expert_id],
                None if self.fc1.bias is None else self.fc1.bias[expert_id],
            )
            return F.linear(
                self.activation(hidden),
                self.fc2.weight[expert_id],
                None if self.fc2.bias is None else self.fc2.bias[expert_id],
            )

        return _grouped_expert_forward(x, indices, expert_fn)
