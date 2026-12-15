"""Second, separate load path: expert streaming under a memory budget.

Selected only by passing ``memory_budget`` (a float, in GB) alongside
the model name. The existing resident path in ``utils.load_model`` is
not changed and stays the default; this module shares only small
helpers (download, config, tokenizer, model-class lookup) with it.

MVP scope: Granite MoE (``granitemoe``) checkpoints on CPU. The dense
trunk (embeddings, attention, routers, norms) loads resident in
float32, matching the resident path's compute dtype; routed experts
stay in the checkpoint on disk and are fetched per token through a
byte-budgeted LRU cache. Anything else is a clear error, never a
silent fallback to the resident path.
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

SUPPORTED_MODEL_TYPES = ("granitemoe",)


def _numel(shape):
    count = 1
    for dim in shape:
        count *= dim
    return count


def _expert_keys(layer):
    prefix = f"model.layers.{layer}.block_sparse_moe"
    return f"{prefix}.input_linear.weight", f"{prefix}.output_linear.weight"


def _check_granite_layout(store, args):
    """Verify the fused stacked-expert layout; return sizing numbers."""
    hidden, intermediate = args.hidden_size, args.intermediate_size
    experts = args.num_local_experts
    for layer in range(args.num_hidden_layers):
        in_key, out_key = _expert_keys(layer)
        for key, expected in (
            (in_key, (experts, 2 * intermediate, hidden)),
            (out_key, (experts, hidden, intermediate)),
        ):
            if key not in store:
                raise ValueError(
                    f"memory_budget streaming: checkpoint is missing {key}; "
                    "only the fused Granite MoE expert layout "
                    "(block_sparse_moe.input_linear/output_linear) is "
                    "supported in this version."
                )
            if store.shape(key) != expected:
                raise ValueError(
                    f"memory_budget streaming: {key} has shape "
                    f"{store.shape(key)}, expected {expected}; unsupported "
                    "checkpoint layout."
                )


def _sizing(store, args):
    """Trunk/expert byte counts at float32 compute dtype."""
    expert_keys = set()
    for layer in range(args.num_hidden_layers):
        expert_keys.update(_expert_keys(layer))
    trunk_bytes = 0
    for name in store.keys():
        if name in expert_keys or name == "lm_head.weight":
            continue
        stored = store.stored_bytes(name)
        # Floating trunk weights run in float32, as on the resident path.
        trunk_bytes += stored * 2 if store.dtype(name) in ("BF16", "F16") else stored
    per_expert_disk = sum(
        store.stored_bytes(k) for k in _expert_keys(0)
    ) // args.num_local_experts
    # Experts compute in float32, as on the resident path, whatever
    # dtype the checkpoint stores them in.
    expert_params = sum(
        _numel(store.shape(k)[1:]) for k in _expert_keys(0)
    )
    per_expert_resident = expert_params * 4
    total_expert_resident = (
        per_expert_resident * args.num_local_experts * args.num_hidden_layers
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
                f"trunk alone is {trunk_bytes / GB:.2f} GB in float32, plus "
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
            f"({per_expert_resident / 1024**2:.2f} MiB in float32); "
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
    """Load a Granite MoE model with streamed experts from a local dir.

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
    store = WeightStore(model_path)
    _check_granite_layout(store, args)
    trunk_bytes, per_expert_disk, per_expert_resident, total_expert = _sizing(
        store, args
    )
    cache_bytes = _plan_cache(
        budget_bytes, cache_bytes, trunk_bytes, per_expert_resident, total_expert
    )
    cache = ExpertCache(cache_bytes)

    def make_provider(layer):
        in_key, out_key = _expert_keys(layer)
        intermediate = args.intermediate_size

        def provider(expert_id):
            def loader():
                fused = store.get_slice(in_key, expert_id)
                gate = fused[:intermediate].float()
                up = fused[intermediate:].float()
                down = store.get_slice(out_key, expert_id).float()
                return (gate, up, down), per_expert_resident, per_expert_disk

            return cache.get((layer, expert_id), loader)

        return provider

    with torch.device("meta"):
        model = model_class(args)
    for layer_idx, layer in enumerate(model.model.layers):
        layer.block_sparse_moe.switch_mlp = StreamingSwitchGLU(
            args.hidden_size,
            args.intermediate_size,
            args.num_local_experts,
            make_provider(layer_idx),
        )

    expert_keys = set()
    for layer in range(args.num_hidden_layers):
        expert_keys.update(_expert_keys(layer))
    consumed = set()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in store:
                raise ValueError(
                    f"memory_budget streaming: trunk weight {name} is "
                    "missing from the checkpoint; unsupported layout."
                )
            tensor = store.get(name)
            if tensor.is_floating_point():
                tensor = tensor.float()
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
        "memory_budget_gb": float(memory_budget),
        "expert_cache_gb": cache_bytes / GB,
        "trunk_bytes": trunk_bytes,
        "reserve_bytes": RESERVE_BYTES,
        "total_expert_bytes": total_expert,
        "per_expert_bytes": per_expert_resident,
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
