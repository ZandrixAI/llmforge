"""Second, separate load path: streaming under a memory budget.

Selected only by passing ``memory_budget`` (a float, in GB) alongside
the model name. The existing resident path in ``utils.load_model`` is
not changed and stays the default; this module shares only small
helpers (download, config, tokenizer, model-class lookup) with it.

Supported families, each with an explicit layout mapping below:
Granite MoE (``granitemoe``, fused stacked
``input_linear``/``output_linear`` experts) and OLMoE (``olmoe``,
separate ``gate_proj``/``up_proj``/``down_proj`` per expert) stream
routed experts; dense Qwen (``qwen2``/``qwen3``) streams whole
transformer layers. The resident trunk (embeddings, final norm,
untied ``lm_head``; plus attention/routers/norms for MoE) loads in
the checkpoint's storage dtype (bf16/fp16 checkpoints stay
bf16/fp16, float32 stays float32, matching the resident path);
streamed weights stay in the checkpoint on disk and are fetched per
token through a byte-budgeted LRU cache that holds them in that
same dtype, so budget accounting is in stored-dtype bytes. Anything
else is a clear error, never a silent fallback to the resident path.

``device`` chooses where calculation happens and where the streamed
weights are cached, the same way it does on the resident path:
``device="cpu"`` (the default) caches in system RAM under the
budget; ``device="cuda"``/``"mps"``/``"tpu"`` makes the budget GB
of device memory (VRAM / MPS unified memory / TPU HBM) — the trunk
is resident on the device and layers/experts stream disk -> a small
staging buffer in RAM (pinned for CUDA) -> the LRU cache on the
device, evicting from device memory. An unavailable device is a
clear error, never a fallback to CPU.

Dense layer streaming re-reads every layer on every token once the
cache can no longer hold them all: unlike MoE experts, every dense
layer is used by every token, so a small budget trades disk reads
for RAM on each step. When the layer cache can hold at least two
layers, the next layer is prefetched on a background thread while
the current one computes.
"""

import math
import threading
from pathlib import Path

import torch
import torch.nn as nn

from .expert_cache import GB, ExpertCache, validate_budgets
from .models.streaming_switch import StreamingSwitchGLU
from .weight_store import WeightStore

# Room inside the budget for KV cache and activations. Torch and
# interpreter overhead sit outside the budget and are reported
# separately in streaming_stats().
RESERVE_BYTES = 256 * 1024**2

SUPPORTED_MODEL_TYPES = ("granitemoe", "olmoe", "qwen2", "qwen3")
DENSE_MODEL_TYPES = ("qwen2", "qwen3")


# llmforge device name -> where its memory lives, for stats/docs.
_DEVICE_MEMORY = {
    "cpu": "system RAM",
    "cuda": "VRAM",
    "mps": "MPS unified memory",
    "tpu": "TPU HBM",
}


def resolve_streaming_device(device=None):
    """Resolve an llmforge device name to ``(name, torch.device)``.

    Accepts the resident path's names (``cpu``/``cuda``/``mps``/
    ``tpu``, plus ``cuda:N`` and the ``xla`` alias for TPU) and
    ``None`` for CPU. Availability is checked here, before any
    download: asking for a device that is not present is a clear
    error, never a silent fallback to CPU.
    """
    if device is None:
        return "cpu", torch.device("cpu")
    if isinstance(device, torch.device):
        device = str(device)
    if not isinstance(device, str):
        raise TypeError(
            f"device must be a string like 'cpu', 'cuda', 'mps' or "
            f"'tpu'; got {device!r}."
        )
    name = device.lower().strip()
    if name == "cpu":
        return "cpu", torch.device("cpu")
    if name == "cuda" or name.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "memory_budget streaming: device='cuda' was requested "
                "but CUDA is not available on this machine; refusing "
                "to fall back to CPU. Use device='cpu'."
            )
        index = int(name.split(":", 1)[1]) if ":" in name else torch.cuda.current_device()
        if not 0 <= index < torch.cuda.device_count():
            raise RuntimeError(
                f"memory_budget streaming: device={name!r} but only "
                f"{torch.cuda.device_count()} CUDA device(s) present."
            )
        return "cuda", torch.device("cuda", index)
    if name == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError(
                "memory_budget streaming: device='mps' was requested "
                "but MPS is not available on this machine; refusing "
                "to fall back to CPU. Use device='cpu'."
            )
        return "mps", torch.device("mps")
    if name in ("tpu", "xla"):
        try:
            import torch_xla.core.xla_model as xm
        except ImportError:
            raise RuntimeError(
                "memory_budget streaming: device='tpu' was requested "
                "but torch_xla is not installed; refusing to fall "
                "back to CPU. Install torch_xla or use device='cpu'."
            ) from None
        return "tpu", xm.xla_device()
    raise ValueError(
        f"memory_budget streaming: unknown device {device!r}. "
        "Choose from: cpu, cuda, mps, tpu."
    )


def _place(tensor, device):
    """Move a staged tensor into the cache's memory.

    CPU is the identity (the original path, byte for byte). For CUDA
    the staging tensor is pinned first so the host-to-device copy
    runs at full bus speed; the copy itself is synchronous, so a
    prefetched entry is fully resident on the device before the
    cache hands it out — no stream races with the compute thread.
    MPS/TPU take a plain copy (unified memory / HBM staging is the
    runtime's job there).
    """
    if device.type == "cpu" or tensor.device == device:
        return tensor
    if device.type == "cuda" and tensor.device.type == "cpu":
        try:
            tensor = tensor.pin_memory()
        except RuntimeError:
            pass  # pinned allocation is an optimization, not required
    return tensor.to(device)


def _set_thread_device(device):
    """Bind a prefetch thread to the CUDA device it copies into."""
    if device.type == "cuda":
        torch.cuda.set_device(device)


def _quantized_matrix_bytes(out_features, in_features, bits, group_size):
    packed = out_features * (
        math.ceil(in_features / 2) if bits == 4 else in_features
    )
    scales_mins = out_features * math.ceil(in_features / group_size) * 4
    return packed + scales_mins


def _maybe_quantize(tensor, bits, group_size, device):
    if bits == 16:
        return _place(tensor, device)
    from .quant_module import QuantizedWeight, quantize_to_weight

    q = quantize_to_weight(tensor, bits, group_size)
    return QuantizedWeight(
        _place(q.packed, device), _place(q.scales, device),
        _place(q.minimums, device), q.bits, q.group_size, q.in_features,
    )


def _numel(shape):
    count = 1
    for dim in shape:
        count *= dim
    return count


def _require(store, key, expected, layout):
    if key not in store:
        raise ValueError(
            f"memory_budget streaming: checkpoint is missing {key}; "
            f"only the {layout} expert layout is supported for this "
            "model type in this version."
        )
    if store.shape(key) != expected:
        raise ValueError(
            f"memory_budget streaming: {key} has shape "
            f"{store.shape(key)}, expected {expected}; unsupported "
            "checkpoint layout."
        )


def _attach_expert_prefetch(provider, cache, per_expert_resident, device):
    """Give a provider a parallel prefetch for one layer's routed set.

    Routing is only known after the router runs, so experts cannot be
    prefetched a layer ahead like dense layers; instead the routed
    set for this layer is fetched in parallel (disk reads + device
    copies overlap) before compute starts. Skipped when the cache
    cannot hold the whole routed set at once — prefetching then would
    evict experts before their turn and double the reads.
    """

    def prefetch_many(expert_ids):
        # CPU keeps the original sequential on-demand fetch: parallel
        # loader threads there only add allocator arenas to RSS,
        # which is exactly what the budget is meant to bound. The
        # overlap pays off when copies go to a device.
        if device.type == "cpu":
            return
        ids = sorted({int(e) for e in expert_ids})
        if len(ids) < 2 or len(ids) * per_expert_resident > cache.max_bytes:
            return

        def run(expert_id):
            _set_thread_device(device)
            try:
                provider(expert_id, count=False)
            except Exception:
                pass  # the real fetch on the main thread re-raises

        threads = [
            threading.Thread(target=run, args=(e,), daemon=True) for e in ids
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    provider.prefetch_many = prefetch_many
    return provider


class _GraniteLayout:
    """Fused stacked experts: input_linear (gate+up) / output_linear."""

    name = "granite-fused"
    description = "fused Granite MoE (block_sparse_moe.input_linear/output_linear)"

    @staticmethod
    def num_experts(args):
        return args.num_local_experts

    @staticmethod
    def _keys(layer):
        prefix = f"model.layers.{layer}.block_sparse_moe"
        return f"{prefix}.input_linear.weight", f"{prefix}.output_linear.weight"

    def check(self, store, args):
        hidden, intermediate = args.hidden_size, args.intermediate_size
        experts = self.num_experts(args)
        for layer in range(args.num_hidden_layers):
            in_key, out_key = self._keys(layer)
            _require(store, in_key, (experts, 2 * intermediate, hidden),
                     self.description)
            _require(store, out_key, (experts, hidden, intermediate),
                     self.description)

    def expert_keys(self, args):
        keys = set()
        for layer in range(args.num_hidden_layers):
            keys.update(self._keys(layer))
        return keys

    def per_expert(self, store, args):
        keys = self._keys(0)
        disk = sum(store.stored_bytes(k) for k in keys) // self.num_experts(args)
        params = sum(_numel(store.shape(k)[1:]) for k in keys)
        return disk, params

    def make_provider(self, store, cache, args, layer,
                      per_expert_resident, per_expert_disk, dtype, device,
                      bits=16, group_size=64):
        in_key, out_key = self._keys(layer)
        intermediate = args.intermediate_size

        def provider(expert_id, count=True):
            def loader():
                fused = store.get_slice(in_key, expert_id).to(dtype)
                gate = _maybe_quantize(
                    fused[:intermediate], bits, group_size, device)
                up = _maybe_quantize(
                    fused[intermediate:], bits, group_size, device)
                down = _maybe_quantize(
                    store.get_slice(out_key, expert_id).to(dtype),
                    bits, group_size, device,
                )
                return (gate, up, down), per_expert_resident, per_expert_disk

            return cache.get((layer, expert_id), loader, count=count)

        return _attach_expert_prefetch(
            provider, cache, per_expert_resident, device
        )

    @staticmethod
    def attach(model, args, provider_for_layer):
        for layer_idx, layer in enumerate(model.model.layers):
            layer.block_sparse_moe.switch_mlp = StreamingSwitchGLU(
                args.hidden_size,
                args.intermediate_size,
                args.num_local_experts,
                provider_for_layer(layer_idx),
            )


class _OlmoeLayout:
    """Separate experts: mlp.experts.{e}.gate_proj/up_proj/down_proj.

    Naming follows ``Model.sanitize`` in ``llmforge/models/olmoe.py``,
    which stacks exactly these tensors on the resident path. No shared
    experts and no expert biases in this layout; a checkpoint carrying
    bias/scale tensors is rejected by the leftover-tensor check, and
    ``mlp_bias=True`` is rejected up front.
    """

    name = "olmoe-separate"
    description = "separate OLMoE (mlp.experts.{e}.gate_proj/up_proj/down_proj)"
    _PROJS = ("gate_proj", "up_proj", "down_proj")

    @staticmethod
    def num_experts(args):
        return args.num_experts

    @classmethod
    def _keys(cls, layer, expert):
        prefix = f"model.layers.{layer}.mlp.experts.{expert}"
        return tuple(f"{prefix}.{proj}.weight" for proj in cls._PROJS)

    def check(self, store, args):
        if getattr(args, "mlp_bias", False):
            raise ValueError(
                "memory_budget streaming: OLMoE checkpoints with "
                "mlp_bias=True (expert biases) are not supported yet."
            )
        hidden, intermediate = args.hidden_size, args.intermediate_size
        shapes = (
            (intermediate, hidden),  # gate_proj
            (intermediate, hidden),  # up_proj
            (hidden, intermediate),  # down_proj
        )
        for layer in range(args.num_hidden_layers):
            for expert in range(self.num_experts(args)):
                for key, expected in zip(self._keys(layer, expert), shapes):
                    _require(store, key, expected, self.description)

    def expert_keys(self, args):
        keys = set()
        for layer in range(args.num_hidden_layers):
            for expert in range(self.num_experts(args)):
                keys.update(self._keys(layer, expert))
        return keys

    def per_expert(self, store, args):
        keys = self._keys(0, 0)
        disk = sum(store.stored_bytes(k) for k in keys)
        params = sum(_numel(store.shape(k)) for k in keys)
        return disk, params

    def make_provider(self, store, cache, args, layer,
                      per_expert_resident, per_expert_disk, dtype, device,
                      bits=16, group_size=64):
        def provider(expert_id, count=True):
            def loader():
                gate_key, up_key, down_key = self._keys(layer, expert_id)
                weights = tuple(
                    _maybe_quantize(store.get(key).to(dtype), bits,
                                    group_size, device)
                    for key in (gate_key, up_key, down_key)
                )
                return weights, per_expert_resident, per_expert_disk

            return cache.get((layer, expert_id), loader, count=count)

        return _attach_expert_prefetch(
            provider, cache, per_expert_resident, device
        )

    @staticmethod
    def attach(model, args, provider_for_layer):
        for layer_idx, layer in enumerate(model.model.layers):
            layer.mlp.switch_mlp = StreamingSwitchGLU(
                args.hidden_size,
                args.intermediate_size,
                args.num_experts,
                provider_for_layer(layer_idx),
            )


# Explicit per-family expert-layout registry. A model type not listed
# here, or a checkpoint whose tensors do not match its family's
# layout, is a clear error — never a guess and never a fallback.
_LAYOUTS = {
    "granitemoe": _GraniteLayout(),
    "olmoe": _OlmoeLayout(),
}


_DTYPE_STRINGS = {"BF16": torch.bfloat16, "F16": torch.float16,
                  "F32": torch.float32}


def _storage_dtype(store):
    """Dominant floating dtype in the checkpoint, by stored bytes."""
    by_bytes = {}
    for name in store.keys():
        dtype = _DTYPE_STRINGS.get(store.dtype(name))
        if dtype is not None:
            by_bytes[dtype] = by_bytes.get(dtype, 0) + store.stored_bytes(name)
    if not by_bytes:
        raise ValueError(
            "memory_budget streaming: checkpoint has no bf16/fp16/float32 "
            "weights; unsupported checkpoint dtype."
        )
    return max(by_bytes, key=by_bytes.get)


def _sizing(store, args, layout, expert_keys, dtype, bits=16, group_size=64):
    """Trunk/expert byte counts at the checkpoint's storage dtype."""
    element_size = torch.empty((), dtype=dtype).element_size()
    trunk_bytes = 0
    for name in store.keys():
        if name in expert_keys:
            continue
        # A tied lm_head duplicates the embedding and is not loaded
        # separately; an untied one (OLMoE) is resident trunk.
        if name == "lm_head.weight" and getattr(
            args, "tie_word_embeddings", True
        ):
            continue
        if store.dtype(name) in _DTYPE_STRINGS:
            trunk_bytes += _numel(store.shape(name)) * element_size
        else:
            trunk_bytes += store.stored_bytes(name)
    per_expert_disk, expert_params = layout.per_expert(store, args)
    if bits == 16:
        # The cache holds experts in the storage dtype, so resident
        # bytes equal disk bytes for a uniform-dtype checkpoint.
        per_expert_resident = expert_params * element_size
    else:
        # Cache holds packed experts + scales/minimums; the trunk
        # stays at checkpoint dtype. Disk reads are still full-size
        # (quantization happens on fetch), so bytes_read accounting
        # keeps using per_expert_disk.
        hidden, intermediate = args.hidden_size, args.intermediate_size
        per_expert_resident = (
            2 * _quantized_matrix_bytes(intermediate, hidden, bits, group_size)
            + _quantized_matrix_bytes(hidden, intermediate, bits, group_size)
        )
    total_expert_resident = (
        per_expert_resident * layout.num_experts(args) * args.num_hidden_layers
    )
    return trunk_bytes, per_expert_disk, per_expert_resident, total_expert_resident


def _plan_cache(budget_bytes, cache_bytes, trunk_bytes, per_expert_resident,
                total_expert_resident, noun="expert"):
    if cache_bytes is None:
        cache_bytes = budget_bytes - trunk_bytes - RESERVE_BYTES
        if cache_bytes < per_expert_resident:
            minimum = (trunk_bytes + RESERVE_BYTES + per_expert_resident) / GB
            # Round up so the suggested value actually loads.
            minimum = math.ceil(minimum * 10000) / 10000
            raise ValueError(
                f"memory_budget is too small for this model: the resident "
                f"trunk alone is {trunk_bytes / GB:.2f} GB "
                f"({trunk_bytes / 1024**2:.1f} MiB), plus "
                f"a {RESERVE_BYTES / GB:.2f} GB reserve for KV cache and "
                f"activations and one {noun} "
                f"({per_expert_resident / 1024**2:.1f} MiB). Pass "
                f"memory_budget of at least {minimum:.4f} (float, in GB)."
            )
    elif trunk_bytes + cache_bytes + RESERVE_BYTES > budget_bytes:
        raise ValueError(
            f"memory_budget does not cover trunk "
            f"({trunk_bytes / GB:.2f} GB) + {noun} cache "
            f"({cache_bytes / GB:.2f} GB) + reserve "
            f"({RESERVE_BYTES / GB:.2f} GB). Increase memory_budget or "
            "reduce expert_cache (floats, in GB)."
        )
    if cache_bytes < per_expert_resident:
        raise ValueError(
            f"cache is smaller than one {noun} "
            f"({per_expert_resident / 1024**2:.2f} MiB); "
            f"pass expert_cache of at least "
            f"{per_expert_resident / GB:.6f} (float, in GB)."
        )
    # No point budgeting cache beyond every expert there is.
    return min(cache_bytes, total_expert_resident)


def _materialize_rope_buffers(model, device):
    """Recompute RoPE freq buffers that meta construction left empty,
    and move any real buffers onto the streaming device."""
    for module in model.modules():
        freqs = getattr(module, "_freqs", None)
        if isinstance(freqs, torch.Tensor) and freqs.device.type == "meta":
            dims, base = module.dims, module.base
            module._freqs = _place(
                1.0 / (base ** (torch.arange(0, dims, 2, dtype=torch.float32) / dims)),
                device,
            )
    for name, buffer in list(model.named_buffers()):
        if name.rpartition(".")[2] == "_freqs":
            continue  # materialized above (may legitimately be meta in tests)
        if buffer.device.type == "meta":
            raise ValueError(
                f"memory_budget streaming: buffer {name} has no checkpoint "
                "value and cannot be materialized; unsupported model."
            )
        if buffer.device != device:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, _place(buffer, device))



class _StreamingDenseLayer(nn.Module):
    """One dense transformer block whose weights live on disk.

    The real block is held outside the module tree (``object.__setattr__``)
    so its meta parameters never appear in ``named_parameters()`` /
    ``state_dict()`` and ``model.to(device)`` only moves the resident
    trunk. On each forward the layer's tensors are fetched through the
    byte-budgeted cache, swapped into the block, and swapped back out
    for meta placeholders afterwards, so an evicted layer's tensors are
    actually freed instead of staying referenced by the block.
    """

    def __init__(self, block, provider, prefetch=None):
        super().__init__()
        object.__setattr__(self, "_block", block)
        object.__setattr__(self, "_provider", provider)
        object.__setattr__(self, "_prefetch", prefetch)
        placeholders = {}
        targets = {}
        for name, param in block.named_parameters():
            parent_name, _, attr = name.rpartition(".")
            parent = block.get_submodule(parent_name) if parent_name else block
            targets[name] = (parent, attr)
            placeholders[name] = param  # meta placeholder, restored after use
        object.__setattr__(self, "_targets", targets)
        object.__setattr__(self, "_placeholders", placeholders)
        self.num_attention_heads = getattr(block, "num_attention_heads", None)
        self.hidden_size = getattr(block, "hidden_size", None)

    def forward(self, x, mask=None, cache=None):
        if self.training:
            raise RuntimeError(
                "memory_budget dense layer streaming is inference-only; "
                "call model.eval() first."
            )
        weights = self._provider()
        if self._prefetch is not None:
            self._prefetch()
        for name, tensor in weights.items():
            parent, attr = self._targets[name]
            setattr(parent, attr, nn.Parameter(tensor, requires_grad=False))
        try:
            return self._block(x, mask, cache)
        finally:
            for name, placeholder in self._placeholders.items():
                parent, attr = self._targets[name]
                setattr(parent, attr, placeholder)


def _load_dense_streaming_model(model_path, config, model_type, budget_bytes,
                                cache_bytes, memory_budget, device_name, device):
    """Dense Qwen: trunk resident, transformer layers streamed.

    The expected checkpoint layout is derived from the model class
    itself: every parameter under ``model.layers.{i}.`` is streamed,
    everything else (embeddings, final norm, untied lm_head) is
    resident trunk. A checkpoint tensor that is neither a model
    parameter, a tied ``lm_head.weight``, nor a qwen2 rotary
    ``inv_freq`` buffer (dropped by that model's ``sanitize`` on the
    resident path) is a clear error.
    """
    from .utils import _get_classes

    model_class, model_args_class = _get_classes(config=config)
    args = model_args_class.from_dict(config)
    store = WeightStore(model_path)
    dtype = _storage_dtype(store)
    element_size = torch.empty((), dtype=dtype).element_size()

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("meta"):
            model = model_class(args)
    finally:
        torch.set_default_dtype(previous_dtype)

    num_layers = len(model.model.layers)
    layer_params = [[] for _ in range(num_layers)]  # (relative name, full name)
    trunk_params = []
    for name, param in model.named_parameters():
        parts = name.split(".")
        if parts[:2] == ["model", "layers"] and parts[2].isdigit():
            layer_params[int(parts[2])].append((".".join(parts[3:]), name))
        else:
            trunk_params.append(name)
        if name not in store:
            raise ValueError(
                f"memory_budget streaming: weight {name} is missing from "
                "the checkpoint; unsupported layout for dense streaming."
            )
        if store.shape(name) != tuple(param.shape):
            raise ValueError(
                f"memory_budget streaming: {name} has shape "
                f"{store.shape(name)}, expected {tuple(param.shape)}; "
                "unsupported checkpoint layout."
            )
    if not num_layers or any(not params for params in layer_params):
        raise ValueError(
            "memory_budget streaming: model has no streamable "
            "transformer layers; unsupported layout."
        )
    accounted = {name for name, _ in model.named_parameters()}
    leftover = {
        name for name in store.keys() - accounted
        if name != "lm_head.weight"
        and not name.endswith(".self_attn.rotary_emb.inv_freq")
    }
    if leftover:
        raise ValueError(
            "memory_budget streaming: checkpoint tensors not accounted "
            f"for: {sorted(leftover)[:5]}; unsupported layout."
        )
    if "lm_head.weight" in store and getattr(args, "tie_word_embeddings", True):
        pass  # tied duplicate of the embedding; not loaded separately
    elif "lm_head.weight" in store and "lm_head.weight" not in accounted:
        raise ValueError(
            "memory_budget streaming: untied lm_head.weight is not part "
            "of the model; unsupported layout."
        )

    def resident_bytes(names):
        return sum(_numel(store.shape(n)) * element_size for n in names)

    trunk_bytes = resident_bytes(trunk_params)
    per_layer = [resident_bytes([full for _, full in params])
                 for params in layer_params]
    per_layer_bytes = max(per_layer)
    total_layer_bytes = sum(per_layer)
    cache_bytes = _plan_cache(
        budget_bytes, cache_bytes, trunk_bytes, per_layer_bytes,
        total_layer_bytes, noun="layer",
    )
    cache = ExpertCache(cache_bytes)
    # Prefetch only when the cache can hold the current and next layer
    # at once; with a one-layer cache the prefetched layer would evict
    # the one still computing and quietly exceed the budget.
    prefetch_enabled = cache_bytes >= 2 * per_layer_bytes

    def provider_for_layer(layer):
        params = layer_params[layer]

        def loader():
            weights = {}
            disk_bytes = 0
            for relative, full in params:
                tensor = store.get(full)
                if tensor.is_floating_point() and tensor.dtype != dtype:
                    tensor = tensor.to(dtype)
                weights[relative] = _place(tensor, device)
                disk_bytes += store.stored_bytes(full)
            return weights, per_layer[layer], disk_bytes

        return lambda count=True: cache.get(("layer", layer), loader, count=count)

    providers = [provider_for_layer(i) for i in range(num_layers)]

    def prefetch_for_layer(layer):
        if not prefetch_enabled or layer + 1 >= num_layers:
            return None
        nxt = providers[layer + 1]

        def prefetch():
            def run():
                _set_thread_device(device)
                try:
                    nxt(count=False)
                except Exception:
                    pass  # the real fetch on the main thread re-raises

            threading.Thread(target=run, daemon=True).start()

        return prefetch

    for layer_idx, block in enumerate(list(model.model.layers)):
        _materialize_rope_buffers(block, device)
        model.model.layers[layer_idx] = _StreamingDenseLayer(
            block, providers[layer_idx], prefetch_for_layer(layer_idx)
        )

    consumed = set()
    with torch.no_grad():
        for name in trunk_params:
            tensor = store.get(name)
            if tensor.is_floating_point() and tensor.dtype != dtype:
                tensor = tensor.to(dtype)
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(
                parent, attr,
                nn.Parameter(_place(tensor, device), requires_grad=False),
            )
            consumed.add(name)
    _materialize_rope_buffers(model, device)

    model.eval()
    info = {
        "streaming": True,
        "mode": "dense-layer",
        "device": device_name,
        "cache_location": _DEVICE_MEMORY[device_name],
        "model_type": model_type,
        "layer_layout": "dense-transformer-layers",
        "memory_budget_gb": float(memory_budget),
        "layer_cache_gb": cache_bytes / GB,
        "trunk_bytes": trunk_bytes,
        "reserve_bytes": RESERVE_BYTES,
        "num_layers": num_layers,
        "per_layer_bytes": per_layer_bytes,
        "total_layer_bytes": total_layer_bytes,
        "prefetch": prefetch_enabled,
        "dtype": str(dtype).removeprefix("torch."),
        "total_streamed_params": total_layer_bytes // element_size,
        "budget_covers": (
            f"trunk weights + layer cache + KV/activation reserve "
            f"in {_DEVICE_MEMORY[device_name]}"
        ),
        "budget_excludes": "torch/interpreter overhead",
    }
    model.streaming_info = info
    model._weight_store = store
    model._layer_cache = cache

    def streaming_stats():
        return {**info, **cache.stats()}

    model.streaming_stats = streaming_stats
    return model, config


def load_streaming_model(model_path, memory_budget, expert_cache=None,
                         model_config=None, device=None, bits=16,
                         group_size=64):
    """Load a supported MoE model with streamed experts from a local dir.

    Returns ``(model, config)``; the model carries ``streaming_info``
    and ``streaming_stats()``. Split from ``load_streaming`` so tests
    can use synthetic checkpoints without a tokenizer.
    """
    from .utils import _get_classes, load_config

    budget_bytes, cache_bytes = validate_budgets(memory_budget, expert_cache)
    from .quant_module import validate_bits, validate_group_size

    validate_bits(bits)
    validate_group_size(group_size)
    device_name, device = resolve_streaming_device(device)
    model_path = Path(model_path)
    config = load_config(model_path)
    if model_config:
        config.update(model_config)
    if config.get("quantization_config") or config.get("quantization"):
        raise ValueError(
            "memory_budget streaming does not support quantized "
            "checkpoints yet; load without memory_budget instead."
        )
    model_type = config.get("model_type")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"memory_budget streaming currently supports only "
            f"{', '.join(SUPPORTED_MODEL_TYPES)} models (MoE expert "
            f"streaming for granitemoe/olmoe, dense layer streaming "
            f"for qwen2/qwen3); got model_type={model_type!r}. Other "
            "families are not streamed yet — load without "
            "memory_budget for the resident path."
        )
    if model_type in DENSE_MODEL_TYPES:
        if bits < 16:
            raise ValueError(
                "memory_budget streaming with bits < 16 quantizes MoE "
                "experts (granitemoe/olmoe); dense qwen2/qwen3 layer "
                "streaming does not support bits < 16 yet. Use bits=16 "
                "for dense streaming, or load without memory_budget "
                "for quantized dense layers."
            )
        return _load_dense_streaming_model(
            model_path, config, model_type, budget_bytes, cache_bytes,
            memory_budget, device_name, device,
        )

    model_class, model_args_class = _get_classes(config=config)
    args = model_args_class.from_dict(config)
    layout = _LAYOUTS[model_type]
    store = WeightStore(model_path)
    layout.check(store, args)
    expert_keys = layout.expert_keys(args)
    dtype = _storage_dtype(store)
    trunk_bytes, per_expert_disk, per_expert_resident, total_expert = _sizing(
        store, args, layout, expert_keys, dtype, bits, group_size
    )
    cache_bytes = _plan_cache(
        budget_bytes, cache_bytes, trunk_bytes, per_expert_resident, total_expert
    )
    cache = ExpertCache(cache_bytes)

    def provider_for_layer(layer):
        return layout.make_provider(
            store, cache, args, layer, per_expert_resident,
            per_expert_disk, dtype, device, bits, group_size,
        )

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("meta"):
            model = model_class(args)
    finally:
        torch.set_default_dtype(previous_dtype)
    layout.attach(model, args, provider_for_layer)

    consumed = set()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in store:
                raise ValueError(
                    f"memory_budget streaming: trunk weight {name} is "
                    "missing from the checkpoint; unsupported layout."
                )
            tensor = store.get(name)
            if tensor.is_floating_point() and tensor.dtype != dtype:
                tensor = tensor.to(dtype)
            # Meta parameters cannot take .data assignment; swap the
            # Parameter object on its parent module instead.
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(
                parent, attr,
                nn.Parameter(_place(tensor, device), requires_grad=False),
            )
            consumed.add(name)
    _materialize_rope_buffers(model, device)
    leftover = set(store.keys()) - consumed - expert_keys - {"lm_head.weight"}
    if leftover:
        raise ValueError(
            "memory_budget streaming: checkpoint tensors not accounted "
            f"for: {sorted(leftover)[:5]}; unsupported layout."
        )

    model.eval()
    info = {
        "streaming": True,
        "mode": "expert",
        "device": device_name,
        "cache_location": _DEVICE_MEMORY[device_name],
        "model_type": model_type,
        "expert_layout": layout.name,
        "memory_budget_gb": float(memory_budget),
        "expert_cache_gb": cache_bytes / GB,
        "trunk_bytes": trunk_bytes,
        "reserve_bytes": RESERVE_BYTES,
        "total_expert_bytes": total_expert,
        "per_expert_bytes": per_expert_resident,
        "dtype": str(dtype).removeprefix("torch."),
        "bits": bits,
        "group_size": group_size if bits < 16 else None,
        "total_expert_params": (
            layout.per_expert(store, args)[1]
            * layout.num_experts(args) * args.num_hidden_layers
        ),
        "total_streamed_params": (
            layout.per_expert(store, args)[1]
            * layout.num_experts(args) * args.num_hidden_layers
        ),
        "budget_covers": (
            f"trunk weights + expert cache + KV/activation reserve "
            f"in {_DEVICE_MEMORY[device_name]}"
        ),
        "budget_excludes": "torch/interpreter overhead",
    }
    model.streaming_info = info
    model._weight_store = store
    model._expert_cache = cache

    def streaming_stats():
        return {**info, **cache.stats()}

    model.streaming_stats = streaming_stats
    return model, config


def load_streaming(path_or_hf_repo, memory_budget, expert_cache=None,
                   tokenizer_config=None, model_config=None,
                   adapter_path=None, return_config=False, revision=None,
                   device=None, bits=16, group_size=64):
    """Streaming counterpart of ``utils.load``; same return shape."""
    # Validate before any download, including device availability.
    validate_budgets(memory_budget, expert_cache)
    resolve_streaming_device(device)
    if adapter_path is not None:
        raise ValueError(
            "memory_budget streaming does not support adapters yet; "
            "load without memory_budget, or without adapter_path."
        )
    if model_config and model_config.get("quantize_activations"):
        raise ValueError(
            "memory_budget streaming does not support quantized "
            "activations yet."
        )
    from .utils import _download, load_tokenizer

    model_path = _download(path_or_hf_repo, revision=revision)
    model, config = load_streaming_model(
        model_path, memory_budget, expert_cache=expert_cache,
        model_config=model_config, device=device, bits=bits,
        group_size=group_size,
    )
    tokenizer = load_tokenizer(
        model_path, tokenizer_config, eos_token_ids=config.get("eos_token_id")
    )
    if return_config:
        return model, tokenizer, config
    return model, tokenizer
