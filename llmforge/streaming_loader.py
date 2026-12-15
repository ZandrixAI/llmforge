"""Second, separate load path: expert streaming under a memory budget.

Selected only by passing ``memory_budget`` (a float, in GB) alongside
the model name. The existing resident path in ``utils.load_model`` is
not changed and stays the default; this module shares only small
helpers (download, config, tokenizer, model-class lookup) with it.

Supported families, each with an explicit expert-layout mapping in
the registry below: Granite MoE (``granitemoe``, fused stacked
``input_linear``/``output_linear`` experts) and OLMoE (``olmoe``,
separate ``gate_proj``/``up_proj``/``down_proj`` per expert), on CPU.
The dense trunk (embeddings, attention, routers, norms) loads
resident in the checkpoint's storage dtype (bf16/fp16 checkpoints
stay bf16/fp16, float32 stays float32, matching the resident path);
routed experts stay in the checkpoint on disk and are fetched per
token through a byte-budgeted LRU cache that holds them in that
same dtype, so budget accounting is in stored-dtype bytes. Anything else is a clear
error, never a silent fallback to the resident path.
"""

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

SUPPORTED_MODEL_TYPES = ("granitemoe", "olmoe")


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
                      per_expert_resident, per_expert_disk, dtype):
        in_key, out_key = self._keys(layer)
        intermediate = args.intermediate_size

        def provider(expert_id):
            def loader():
                fused = store.get_slice(in_key, expert_id).to(dtype)
                gate = fused[:intermediate]
                up = fused[intermediate:]
                down = store.get_slice(out_key, expert_id).to(dtype)
                return (gate, up, down), per_expert_resident, per_expert_disk

            return cache.get((layer, expert_id), loader)

        return provider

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
                      per_expert_resident, per_expert_disk, dtype):
        def provider(expert_id):
            def loader():
                gate_key, up_key, down_key = self._keys(layer, expert_id)
                weights = (
                    store.get(gate_key).to(dtype),
                    store.get(up_key).to(dtype),
                    store.get(down_key).to(dtype),
                )
                return weights, per_expert_resident, per_expert_disk

            return cache.get((layer, expert_id), loader)

        return provider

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


def _sizing(store, args, layout, expert_keys, dtype):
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
    # The cache holds experts in the storage dtype, so resident bytes
    # equal disk bytes for a uniform-dtype checkpoint.
    per_expert_resident = expert_params * element_size
    total_expert_resident = (
        per_expert_resident * layout.num_experts(args) * args.num_hidden_layers
    )
    return trunk_bytes, per_expert_disk, per_expert_resident, total_expert_resident


def _plan_cache(budget_bytes, cache_bytes, trunk_bytes, per_expert_resident,
                total_expert_resident):
    if cache_bytes is None:
        cache_bytes = budget_bytes - trunk_bytes - RESERVE_BYTES
        if cache_bytes < per_expert_resident:
            minimum = (trunk_bytes + RESERVE_BYTES + per_expert_resident) / GB
            raise ValueError(
                f"memory_budget is too small for this model: the resident "
                f"trunk alone is {trunk_bytes / GB:.2f} GB, plus "
                f"a {RESERVE_BYTES / GB:.2f} GB reserve for KV cache and "
                f"activations. Pass memory_budget of at least "
                f"{minimum:.2f} (float, in GB)."
            )
    elif trunk_bytes + cache_bytes + RESERVE_BYTES > budget_bytes:
        raise ValueError(
            f"memory_budget does not cover trunk "
            f"({trunk_bytes / GB:.2f} GB) + expert_cache "
            f"({cache_bytes / GB:.2f} GB) + reserve "
            f"({RESERVE_BYTES / GB:.2f} GB). Increase memory_budget or "
            "reduce expert_cache (floats, in GB)."
        )
    if cache_bytes < per_expert_resident:
        raise ValueError(
            f"expert_cache is smaller than one expert "
            f"({per_expert_resident / 1024**2:.2f} MiB); "
            f"pass expert_cache of at least "
            f"{per_expert_resident / GB:.6f} (float, in GB)."
        )
    # No point budgeting cache beyond every expert there is.
    return min(cache_bytes, total_expert_resident)


def _materialize_rope_buffers(model):
    """Recompute RoPE freq buffers that meta construction left empty."""
    for module in model.modules():
        freqs = getattr(module, "_freqs", None)
        if isinstance(freqs, torch.Tensor) and freqs.device.type == "meta":
            dims, base = module.dims, module.base
            module._freqs = 1.0 / (
                base ** (torch.arange(0, dims, 2, dtype=torch.float32) / dims)
            )
    for name, buffer in model.named_buffers():
        if buffer.device.type == "meta":
            raise ValueError(
                f"memory_budget streaming: buffer {name} has no checkpoint "
                "value and cannot be materialized; unsupported model."
            )


def load_streaming_model(model_path, memory_budget, expert_cache=None,
                         model_config=None):
    """Load a supported MoE model with streamed experts from a local dir.

    Returns ``(model, config)``; the model carries ``streaming_info``
    and ``streaming_stats()``. Split from ``load_streaming`` so tests
    can use synthetic checkpoints without a tokenizer.
    """
    from .utils import _get_classes, load_config

    budget_bytes, cache_bytes = validate_budgets(memory_budget, expert_cache)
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
            f"{', '.join(SUPPORTED_MODEL_TYPES)} models; got "
            f"model_type={model_type!r}. Dense and other MoE families "
            "are not streamed yet — load without memory_budget for the "
            "resident path."
        )

    model_class, model_args_class = _get_classes(config=config)
    args = model_args_class.from_dict(config)
    layout = _LAYOUTS[model_type]
    store = WeightStore(model_path)
    layout.check(store, args)
    expert_keys = layout.expert_keys(args)
    dtype = _storage_dtype(store)
    trunk_bytes, per_expert_disk, per_expert_resident, total_expert = _sizing(
        store, args, layout, expert_keys, dtype
    )
    cache_bytes = _plan_cache(
        budget_bytes, cache_bytes, trunk_bytes, per_expert_resident, total_expert
    )
    cache = ExpertCache(cache_bytes)

    def provider_for_layer(layer):
        return layout.make_provider(
            store, cache, args, layer, per_expert_resident,
            per_expert_disk, dtype,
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
            setattr(parent, attr, nn.Parameter(tensor, requires_grad=False))
            consumed.add(name)
    _materialize_rope_buffers(model)
    leftover = set(store.keys()) - consumed - expert_keys - {"lm_head.weight"}
    if leftover:
        raise ValueError(
            "memory_budget streaming: checkpoint tensors not accounted "
            f"for: {sorted(leftover)[:5]}; unsupported layout."
        )

    model.eval()
    info = {
        "streaming": True,
        "model_type": model_type,
        "expert_layout": layout.name,
        "memory_budget_gb": float(memory_budget),
        "expert_cache_gb": cache_bytes / GB,
        "trunk_bytes": trunk_bytes,
        "reserve_bytes": RESERVE_BYTES,
        "total_expert_bytes": total_expert,
        "per_expert_bytes": per_expert_resident,
        "dtype": str(dtype).removeprefix("torch."),
        "total_expert_params": (
            total_expert // torch.empty((), dtype=dtype).element_size()
        ),
        "budget_covers": "trunk weights + expert cache + KV/activation reserve",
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
                   adapter_path=None, return_config=False, revision=None):
    """Streaming counterpart of ``utils.load``; same return shape."""
    # Validate before any download.
    validate_budgets(memory_budget, expert_cache)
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
        model_config=model_config,
    )
    tokenizer = load_tokenizer(
        model_path, tokenizer_config, eos_token_ids=config.get("eos_token_id")
    )
    if return_config:
        return model, tokenizer, config
    return model, tokenizer
