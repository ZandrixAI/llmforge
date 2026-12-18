# Copyright © 2025 Apple Inc.

import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import tree_flatten, tree_unflatten


def _pack_ternary(ternary):
    """Pack {-1, 0, 1} weights (out, in) four rows per byte.

    Row 4*r + i goes into bits 2*i of byte row r, stored as value + 1.
    This is the layout BitNet checkpoints ship in.
    """
    out_features, in_features = ternary.shape
    codes = (ternary + 1).to(torch.uint8)
    padded = torch.zeros(
        ((out_features + 3) // 4) * 4, in_features, dtype=torch.uint8
    )
    padded[:out_features] = codes
    packed = torch.zeros((out_features + 3) // 4, in_features, dtype=torch.uint8)
    for i in range(4):
        packed |= padded[i::4] << (2 * i)
    return packed


def bitnet_quantize(model, quantization_config: dict):
    quantize_layers = []
    modules_to_not_convert = quantization_config.get("modules_to_not_convert", [])
    invert_weight_scales = (
        quantization_config.get("linear_class", "") != "autobitlinear"
    )

    for name, module in model.named_modules():
        if name not in modules_to_not_convert and isinstance(module, nn.Linear):
            old_weight = module.weight.detach()
            out_features, in_features = old_weight.shape
            bias = module.bias is not None
            new_layer = BitLinear(
                in_features,
                out_features,
                bias=bias,
                invert_weight_scales=invert_weight_scales,
            )
            # Ternary quantization with the absmean scale, same as the
            # checkpoints: round(W / scale) clamped to {-1, 0, 1}.
            scale = old_weight.float().abs().mean()
            if scale == 0:
                scale = torch.tensor(1.0)
            ternary = (old_weight.float() / scale).round().clamp(-1, 1)
            with torch.no_grad():
                new_layer.weight.copy_(_pack_ternary(ternary))
                stored = 1.0 / scale if invert_weight_scales else scale
                new_layer.weight_scale.copy_(stored.reshape(1))
                if bias:
                    new_layer.bias.copy_(module.bias.detach())
            quantize_layers.append((name, new_layer))
    if len(quantize_layers) > 0:
        for name, new_layer in quantize_layers:
            parts = name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], new_layer)
    return model


class BitLinear(nn.Module):
    """
    BitLinear module with memory-efficient weight handling.

    Weights are ternary {-1, 0, 1} packed four output rows per byte
    (2 bits each, stored as value + 1) in a uint8 tensor of shape
    (ceil(out_features / 4), in_features), with one weight_scale for
    the whole matrix. Forward unpacks and dequantizes, then runs a
    plain linear; there is no fused kernel on the torch side.
    """

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        invert_weight_scales=False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        packed_out_features = (out_features + 3) // 4
        self.weight = nn.Parameter(
            torch.zeros((packed_out_features, in_features), dtype=torch.uint8),
            requires_grad=False,
        )

        self.invert_weight_scales = invert_weight_scales
        # Buffer, not a plain tensor, so checkpoints load it and
        # .to(device/dtype) moves it with the rest of the model.
        self.register_buffer("weight_scale", torch.tensor([1.0]))

        if bias:
            self.bias = nn.Parameter(torch.zeros((out_features,)))
        else:
            self.bias = None

    def dequantize_weight(self, dtype=None):
        packed = self.weight
        codes = torch.stack(
            [(packed >> (2 * i)) & 3 for i in range(4)], dim=1
        ).reshape(-1, self.in_features)[: self.out_features]
        scale = self.weight_scale.float()
        if self.invert_weight_scales:
            scale = 1.0 / scale
        weight = (codes.float() - 1.0) * scale
        return weight.to(dtype) if dtype is not None else weight

    def forward(self, x):
        weight = self.dequantize_weight(dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)
