"""
Group-wise affine weight quantization for linear layers (bits=4/8).

Weights are stored packed (4-bit: two values per byte; 8-bit: one byte
per value) with a float16 scale and minimum per group of ``group_size``
consecutive input features in each output row. A group reconstructs as
``q * scale + minimum`` with ``q`` in ``[0, 2**bits - 1]``, so the
stored range always covers the group's actual [min, max] -- including
one-signed groups, where a clamped zero-point used to shift every
weight. The last group may be short when ``in_features`` is not a
multiple of ``group_size``; packing is per row, so odd ``in_features``
cannot shift later rows.

Forward dequantizes into a transient tensor and drops it; nothing
float-sized is cached on the layer, so resident memory stays at the
packed size between forwards. (One layer's dequantized weight exists
briefly during its matmul -- that is the honest peak cost of this
implementation; there is no fused dequant+matmul kernel yet.)

Usage:
    from llmforge.quant_module import quantize_model

    model = quantize_model(model, bits=4)   # ~4x smaller weights
    model = quantize_model(model, bits=8)   # ~2x smaller weights
"""

import math
from collections import Counter
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_BITS = (4, 8, 16)
DEFAULT_GROUP_SIZE = 64


def validate_bits(bits) -> int:
    """Return ``bits`` if supported, else raise a clear ValueError.

    Call this before downloading or loading anything: an unsupported
    value must never degrade into a silent no-op that still claims
    quantization happened.
    """
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(
            f"bits must be one of {SUPPORTED_BITS} (16 = full precision, "
            f"8 = INT8, 4 = INT4); got {bits!r}."
        )
    return bits


def validate_group_size(group_size) -> int:
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, int)
        or group_size <= 0
    ):
        raise ValueError(
            f"group_size must be a positive int (e.g. 64 or 128); "
            f"got {group_size!r}."
        )
    return group_size


def _num_groups(in_features: int, group_size: int) -> int:
    return math.ceil(in_features / group_size)


def quantize_weight(tensor: torch.Tensor, bits: int, group_size: int = DEFAULT_GROUP_SIZE):
    """Quantize a 2D weight tensor.

    Returns ``(packed, scales, minimums)``: packed uint8 of shape
    ``(out, ceil(in / 2))`` for bits=4 or ``(out, in)`` for bits=8,
    and float16 scales/minimums of shape ``(out, num_groups)``.
    Quantization uses the float16-rounded scale/minimum, so what is
    stored is exactly what dequantization reconstructs from.
    """
    validate_bits(bits)
    if bits == 16:
        raise ValueError("quantize_weight needs bits=4 or 8; bits=16 is full precision.")
    validate_group_size(group_size)
    if tensor.ndim != 2:
        raise ValueError(f"expected a 2D weight tensor, got shape {tuple(tensor.shape)}")
    out_features, in_features = tensor.shape
    levels = (1 << bits) - 1
    n_groups = _num_groups(in_features, group_size)
    padded_in = n_groups * group_size

    w = tensor.detach().to(torch.float32)
    if padded_in != in_features:
        # Pad with each row's last value so the short final group keeps
        # its true min/max; padded columns are sliced off on dequant.
        w = F.pad(w, (0, padded_in - in_features), mode="replicate")
    grouped = w.reshape(out_features, n_groups, group_size)
    minimums = grouped.amin(dim=-1)
    maximums = grouped.amax(dim=-1)
    scales = (maximums - minimums) / levels
    # Constant groups get scale 0 and q=0, reconstructing the constant
    # exactly from the stored minimum.
    scales16 = scales.to(torch.float16)
    minimums16 = minimums.to(torch.float16)
    # Quantize against the values that will actually be stored.
    scale32 = scales16.to(torch.float32)
    min32 = minimums16.to(torch.float32)
    safe_scale = torch.where(scale32 == 0, torch.ones_like(scale32), scale32)
    q = grouped.sub(min32.unsqueeze(-1)).div_(safe_scale.unsqueeze(-1))
    q = q.round_().clamp_(0, levels).reshape(out_features, padded_in)[:, :in_features]
    q = q.to(torch.uint8)
    if bits == 8:
        packed = q
    else:
        if in_features % 2:
            q = F.pad(q, (0, 1))
        packed = q[:, 0::2] | (q[:, 1::2] << 4)
    return packed.contiguous(), scales16.contiguous(), minimums16.contiguous()


def dequantize_packed(packed, scales, minimums, bits, group_size,
                      in_features, dtype=torch.float32):
    """Reconstruct a float weight from quantize_weight() output."""
    out_features = packed.shape[0]
    if bits == 4:
        q = torch.stack([packed & 0xF, (packed >> 4) & 0xF], dim=-1)
        q = q.reshape(out_features, -1)[:, :in_features]
    else:
        q = packed
    n_groups = scales.shape[1]
    padded_in = n_groups * group_size
    if padded_in != in_features:
        q = F.pad(q, (0, padded_in - in_features))
    grouped = q.reshape(out_features, n_groups, group_size)
    weight = grouped.to(dtype)
    weight.mul_(scales.to(dtype).unsqueeze(-1))
    weight.add_(minimums.to(dtype).unsqueeze(-1))
    weight = weight.reshape(out_features, padded_in)[:, :in_features]
    return weight.contiguous()


class QuantizedWeight(NamedTuple):
    """One quantized matrix as stored in the streamed-expert cache.

    The cache holds this packed form (that is what the memory budget
    accounts); dequantize() materializes a transient float copy for
    compute and the caller drops it.
    """

    packed: torch.Tensor
    scales: torch.Tensor
    minimums: torch.Tensor
    bits: int
    group_size: int
    in_features: int

    @property
    def nbytes(self):
        return sum(
            t.nelement() * t.element_size()
            for t in (self.packed, self.scales, self.minimums)
        )

    def dequantize(self, dtype=torch.float32):
        return dequantize_packed(
            self.packed, self.scales, self.minimums, self.bits,
            self.group_size, self.in_features, dtype,
        )


def quantize_to_weight(tensor, bits, group_size=DEFAULT_GROUP_SIZE):
    packed, scales, minimums = quantize_weight(tensor, bits, group_size)
    return QuantizedWeight(
        packed, scales, minimums, bits, group_size, tensor.shape[1]
    )


class QuantizedLinear(nn.Module):
    """Linear layer with group-wise affine quantized weights.

    Buffers: ``weight_packed`` (uint8), ``weight_scales`` and
    ``weight_mins`` (float16, per row/group). No dequantized weight is
    retained after forward.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        bits: int = 4,
        group_size: int = DEFAULT_GROUP_SIZE,
        bias_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        validate_bits(bits)
        if bits == 16:
            raise ValueError("QuantizedLinear needs bits=4 or 8; use nn.Linear for bits=16.")
        validate_group_size(group_size)
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"in_features/out_features must be positive; got "
                f"{in_features}/{out_features}."
            )
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        packed_in = math.ceil(in_features / 2) if bits == 4 else in_features
        self.register_buffer(
            "weight_packed", torch.zeros(out_features, packed_in, dtype=torch.uint8)
        )
        n_groups = _num_groups(in_features, group_size)
        self.register_buffer(
            "weight_scales", torch.zeros(out_features, n_groups, dtype=torch.float16)
        )
        self.register_buffer(
            "weight_mins", torch.zeros(out_features, n_groups, dtype=torch.float16)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=bias_dtype))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear, bits: int = 4,
                    group_size: int = DEFAULT_GROUP_SIZE):
        layer = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            bits=bits,
            group_size=group_size,
            bias_dtype=linear.bias.dtype if linear.bias is not None else torch.float32,
        )
        packed, scales, minimums = quantize_weight(linear.weight.data, bits, group_size)
        device = linear.weight.device
        layer.weight_packed = packed.to(device)
        layer.weight_scales = scales.to(device)
        layer.weight_mins = minimums.to(device)
        if linear.bias is not None:
            with torch.no_grad():
                layer.bias.copy_(linear.bias.data)
        return layer

    def load_quantized_weight(self, tensor: torch.Tensor) -> None:
        """Quantize a float weight tensor into this layer's buffers."""
        if tuple(tensor.shape) != (self.out_features, self.in_features):
            raise ValueError(
                f"weight shape {tuple(tensor.shape)} does not match layer "
                f"({self.out_features}, {self.in_features})"
            )
        packed, scales, minimums = quantize_weight(tensor, self.bits, self.group_size)
        # Buffers may still be on the meta device when quantizing
        # during load; assigning the real tensors materializes them.
        for name, value in (
            ("weight_packed", packed),
            ("weight_scales", scales),
            ("weight_mins", minimums),
        ):
            buffer = getattr(self, name)
            setattr(self, name,
                    value if buffer.device.type == "meta" else value.to(buffer.device))

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct the float weight. Transient: caller owns it."""
        return dequantize_packed(
            self.weight_packed, self.weight_scales, self.weight_mins,
            self.bits, self.group_size, self.in_features, dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype if x.is_floating_point() else torch.float32
        weight = self.dequantize(dtype)
        bias = self.bias.to(dtype) if self.bias is not None else None
        return F.linear(x.to(dtype), weight, bias)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, "
            f"bias={self.bias is not None}"
        )


class Linear4Bit(QuantizedLinear):
    """4-bit quantized linear layer (group-wise affine)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 group_size: int = DEFAULT_GROUP_SIZE):
        super().__init__(in_features, out_features, bias=bias, bits=4,
                         group_size=group_size)


class Linear8Bit(QuantizedLinear):
    """8-bit quantized linear layer (group-wise affine)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 group_size: int = DEFAULT_GROUP_SIZE):
        super().__init__(in_features, out_features, bias=bias, bits=8,
                         group_size=group_size)


def _module_bytes(model: nn.Module) -> int:
    total = sum(p.nelement() * p.element_size() for p in model.parameters())
    total += sum(b.nelement() * b.element_size() for b in model.buffers())
    return total


def quantize_model(model: nn.Module, bits: int = 4,
                   group_size: int = DEFAULT_GROUP_SIZE):
    """Replace every ``nn.Linear`` in ``model`` with a quantized layer.

    In place; returns the model (or the new layer if ``model`` itself
    is a Linear). Embeddings, norms and other non-Linear weights are
    left at full precision. ``bits=16`` is full precision and returns
    the model unchanged; anything outside (4, 8, 16) is an error.

    Note this quantizes a model that is already loaded, so peak RAM
    during the call still includes each original layer until it is
    replaced. ``InferenceEngine(bits=...)`` quantizes during load
    instead and never holds the full float model (see utils.load).
    """
    validate_bits(bits)
    validate_group_size(group_size)
    if bits == 16:
        print("[quant] bits=16 is full precision; model left unchanged.")
        return model
    if isinstance(model, nn.Linear):
        return QuantizedLinear.from_linear(model, bits=bits, group_size=group_size)

    original_bytes = _module_bytes(model)
    # A Linear whose weight is tied to another parameter (usually
    # lm_head tied to the embedding) is left alone: the shared float
    # weight stays resident either way, so quantizing it would save
    # no memory and only lose quality.
    tied_ids = {pid for pid, n in Counter(id(p) for _, p in model.named_parameters(remove_duplicate=False)).items() if n > 1}
    # Snapshot names only: holding module references would keep every
    # original float weight alive until the whole model is done.
    names = [name for name, module in model.named_modules()
             if isinstance(module, nn.Linear)]
    quantized = 0
    skipped_tied = 0
    for name in names:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        module = getattr(parent, child_name)
        if not isinstance(module, nn.Linear):
            continue
        if id(module.weight) in tied_ids:
            skipped_tied += 1
            continue
        setattr(parent, child_name,
                QuantizedLinear.from_linear(module, bits=bits, group_size=group_size))
        del module
        quantized += 1
    if quantized == 0:
        raise ValueError(
            f"bits={bits} requested but the model has no untied nn.Linear "
            "layers to quantize; refusing to claim quantization happened."
        )
    new_bytes = _module_bytes(model)
    tied_note = f" {skipped_tied} tied linear(s) left full precision." if skipped_tied else ""
    print(
        f"[quant] Quantized {quantized} linear layers to {bits}-bit "
        f"(group_size={group_size}): {original_bytes / 1e9:.2f} GB -> "
        f"{new_bytes / 1e9:.2f} GB of parameters+buffers "
        f"({original_bytes / new_bytes:.2f}x). Embeddings/norms stay "
        f"full precision.{tied_note}"
    )
    return model
