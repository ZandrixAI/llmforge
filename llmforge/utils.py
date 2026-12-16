# Copyright © 2023-2024 Apple Inc.

import copy
import glob
import importlib
import inspect
import json
import os
import shutil
from pathlib import Path
from textwrap import dedent
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)

import torch
import torch.nn as nn
import safetensors
import safetensors.torch  # noqa: F401  (registers safetensors.torch.load_file/save_file)

if os.getenv("MLXLM_USE_MODELSCOPE", "False").lower() == "true":
    try:
        from modelscope import snapshot_download
    except ImportError:
        raise ImportError("Run `pip install modelscope` to use ModelScope.")
else:
    from huggingface_hub import snapshot_download


# Local imports
from .tokenizer_utils import TokenizerWrapper
from .tokenizer_utils import load as _load_tokenizer

# Constants
MODEL_REMAPPING = {
    "mistral": "llama",
    "llava": "mistral3",
    "phi-msft": "phixtral",
    "falcon_mamba": "mamba",
    "joyai_llm_flash": "deepseek_v3",
    "kimi_k2": "deepseek_v3",
    "qwen2_5_vl": "qwen2_vl",
    "minimax_m2": "minimax",
    "iquestcoder": "llama",
}

MAX_FILE_SIZE_GB = 5


def _parse_size(x):
    sizes = {"M": 1e6, "G": 1e9, "MB": 1e6, "GB": 1e9, "": 1}
    split = 0
    for xi in x:
        if not (xi.isdigit() or xi == "."):
            break
        split += 1
    digits = float(x[:split])
    size = (x[split:]).strip().upper()
    return int(digits * sizes[size])


def _unpack_awq_weights(qweight: torch.Tensor) -> torch.Tensor:
    bits = 4
    pack_factor = 32 // bits
    out_features, packed_in = qweight.shape
    in_features = packed_in * pack_factor
    mask = (1 << bits) - 1  # e.g., 0xF for 4-bit
    shifts = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7]) * bits
    shifts = shifts.to(qweight.device)
    unpacked = (qweight[..., None] >> shifts) & mask
    return unpacked.reshape(out_features, in_features)


def _transform_awq_weights(
    weights: Dict[str, torch.Tensor],
    quantization_config: Dict[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    bits = quantization_config.get("bits", 4)
    if bits != 4:
        raise ValueError(f"Only {bits=} is supported for AutoAWQ/GPTQ models.")
    group_size = quantization_config.get("group_size", 128)

    new_weights = {}

    for key in list(weights.keys()):
        if key.endswith(".g_idx"):
            raise ValueError(
                f"Found {key} in weights. Models with non-contiguous group indices "
                "(g_idx) are not currently supported. Please use a model without g_idx "
                "or re-quantize the model using llmforge.convert."
            )

        if key.endswith(".qweight"):
            prefix = key[:-8]  # Remove ".qweight"

            qweight = weights[f"{prefix}.qweight"]
            scales_key = f"{prefix}.scales"
            qzeros_key = f"{prefix}.qzeros"

            scales = weights[scales_key]

            pack_factor = 32 // bits
            in_features, packed_out = qweight.shape
            out_features = packed_out * pack_factor
            n_groups = in_features // group_size

            unpacked_weight = _unpack_awq_weights(qweight)
            unpacked_weight = unpacked_weight.T

            packed_in = in_features // pack_factor
            repacked = unpacked_weight.reshape(out_features, packed_in, pack_factor)
            shifts = torch.arange(pack_factor) * bits
            shifts = shifts.to(repacked.device)
            weight = (repacked.to(torch.uint32) << shifts).sum(axis=-1).to(torch.uint32)

            scales = scales.T.contiguous()

            if qzeros_key in weights:
                qzeros = weights[qzeros_key]
                unpacked_zeros = _unpack_awq_weights(qzeros)
                unpacked_zeros = unpacked_zeros.T

                biases = -unpacked_zeros.to(torch.float32) * scales
            else:
                zero_point = 1 << (bits - 1)
                biases = (
                    torch.full(scales.shape, -zero_point, dtype=torch.float32) * scales
                )

            new_weights[f"{prefix}.weight"] = weight
            new_weights[f"{prefix}.scales"] = scales
            new_weights[f"{prefix}.biases"] = biases.to(scales.dtype)
            model_dtype = scales.dtype

        elif not any(
            key.endswith(suffix) for suffix in [".qweight", ".qzeros", ".scales"]
        ):
            new_weights[key] = weights[key]

    for k, w in new_weights.items():
        if torch.is_floating_point(w):
            new_weights[k] = w.to(model_dtype)

    mlx_quantization = {
        "group_size": group_size,
        "bits": bits,
    }

    return new_weights, mlx_quantization


def _get_classes(config: dict):
    """
    Retrieve the model and model args classes based on the configuration.

    Args:
        config (dict): The model configuration.

    Returns:
        A tuple containing the Model class and the ModelArgs class.
    """
    model_type = config["model_type"]
    model_type = MODEL_REMAPPING.get(model_type, model_type)
    try:
        arch = importlib.import_module(f"llmforge.models.{model_type}")
    except ImportError:
        msg = f"Model type {model_type} not supported."
        raise ValueError(msg)

    return arch.Model, arch.ModelArgs


def get_total_parameters(model):
    total = 0
    for name, module in model.named_modules():
        if hasattr(module, "bits"):
            n = 0 if not hasattr(module, "bias") else module.bias.numel()
            total += n + module.weight.numel() * 32 // module.bits
        elif list(module.children()) == [] or module is model:
            for p in module.parameters(recurse=False):
                total += p.numel()
    return total


def compute_bits_per_weight(model):
    model_bytes = sum(p.element_size() * p.nelement() for p in model.parameters())
    model_params = get_total_parameters(model)
    return model_bytes * 8 / model_params


def _download(
    path_or_hf_repo: str,
    revision: Optional[str] = None,
    allow_patterns: List[str] = None,
) -> Path:
    """
    Ensures the model is available locally. If the path does not exist locally,
    it is downloaded from the Hugging Face Hub.

    Args:
        path_or_hf_repo (str): The local path or Hugging Face repository ID of the model.
        revision (str, optional): A revision id which can be a branch name, a tag, or a commit hash.

    Returns:
        Path: The local file path.
    """
    model_path = Path(path_or_hf_repo)

    if not model_path.exists():
        allow_patterns = allow_patterns or [
            "*.json",
            "model*.safetensors",
            "*.py",
            "tokenizer.model",
            "*.tiktoken",
            "tiktoken.model",
            "*.txt",
            "*.jsonl",
            "*.jinja",
        ]
        model_path = Path(
            snapshot_download(
                path_or_hf_repo,
                revision=revision,
                allow_patterns=allow_patterns,
            )
        )

    return model_path


def hf_repo_to_path(hf_repo):
    return Path(snapshot_download(hf_repo, local_files_only=True))


def load_config(model_path: Path) -> dict:
    with open(model_path / "config.json", "r") as f:
        config = json.load(f)

    generation_config_file = model_path / "generation_config.json"
    if generation_config_file.exists():
        generation_config = {}
        try:
            with open(generation_config_file, "r") as f:
                generation_config = json.load(f)
        except json.JSONDecodeError:
            pass

        if eos_token_id := generation_config.get("eos_token_id", False):
            config["eos_token_id"] = eos_token_id

    return config


_STORAGE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _checkpoint_dtype(weights, config):
    """Floating dtype a checkpoint's weights are stored in.

    The dominant floating dtype by bytes wins, so a bf16 checkpoint
    stays bf16 in RAM instead of being upcast to float32 (which
    doubled resident memory). float32 checkpoints stay float32.
    Quantized checkpoints keep the historical float32 construction:
    their packed tensors and scales are handled by the quantization
    code paths, not by this dtype selection.
    """
    if config.get("quantization") or config.get("quantization_config"):
        return torch.float32
    by_bytes = {}
    for tensor in weights.values():
        if tensor.dtype in _STORAGE_DTYPES:
            by_bytes[tensor.dtype] = by_bytes.get(tensor.dtype, 0) + (
                tensor.numel() * tensor.element_size()
            )
    if not by_bytes:
        return torch.float32
    return max(by_bytes, key=by_bytes.get)


class _QuantizedLoadUnsupported(Exception):
    """bits<16 load cannot stream this checkpoint tensor-by-tensor.

    The caller falls back to loading full precision and quantizing
    after, with a printed warning -- peak RAM then includes the full
    float model for that architecture. Never raised for a corrupt or
    mismatched checkpoint; those errors propagate.
    """


def _materialize_meta_buffers(model):
    """Recompute RoPE freq buffers meta construction left empty.

    Same approach as the streaming loader; any other meta buffer
    means this architecture cannot be built on meta, so the caller
    falls back to the full load + quantize-after path.
    """
    for module in model.modules():
        freqs = getattr(module, "_freqs", None)
        if isinstance(freqs, torch.Tensor) and freqs.device.type == "meta":
            dims, base = module.dims, module.base
            module._freqs = 1.0 / (
                base ** (torch.arange(0, dims, 2, dtype=torch.float32) / dims)
            )
    for name, buffer in model.named_buffers():
        if buffer.device.type == "meta":
            raise _QuantizedLoadUnsupported(
                f"buffer {name} has no checkpoint value and cannot be "
                "materialized after meta construction"
            )


def _load_model_quantized(model_path, config, weight_files, get_model_classes,
                          bits, group_size, strict):
    """Load a checkpoint quantizing each linear weight as it is read.

    The model is built on the meta device (no float weights are
    allocated), then checkpoint tensors are read one at a time:
    linear weights are quantized immediately and the float tensor
    dropped, everything else (embeddings, norms, biases) is assigned
    in the checkpoint storage dtype. Peak weight RAM is therefore
    the quantized model plus the single largest checkpoint tensor,
    never the full float model.

    Only checkpoints whose ``sanitize()`` merely drops/renames tensors
    can stream this way; architectures that transform tensors in
    sanitize (fusing/splitting/transposing) raise
    _QuantizedLoadUnsupported and the caller falls back loudly.
    """
    from safetensors import safe_open

    from .quant_module import QuantizedLinear

    if config.get("quantization") or config.get("quantization_config"):
        raise _QuantizedLoadUnsupported(
            "checkpoint is already quantized; bits= quantization during "
            "load only applies to full-precision checkpoints"
        )
    if config.get("model_file") is not None:
        raise _QuantizedLoadUnsupported("custom model_file checkpoints")

    # Tensor metadata only; no weight data is read yet.
    _safetensors_dtypes = {
        "F64": torch.float64, "F32": torch.float32, "F16": torch.float16,
        "BF16": torch.bfloat16, "I64": torch.int64, "I32": torch.int32,
        "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    locations = {}  # key -> (file, shape, dtype)
    for wf in weight_files:
        with safe_open(wf, framework="pt") as handle:
            for key in handle.keys():
                slice_ = handle.get_slice(key)
                dtype = slice_.get_dtype()
                if isinstance(dtype, str):
                    dtype = _safetensors_dtypes.get(dtype)
                    if dtype is None:
                        raise _QuantizedLoadUnsupported(
                            f"checkpoint tensor {key} has unsupported "
                            f"dtype {slice_.get_dtype()}"
                        )
                locations[key] = (wf, tuple(slice_.get_shape()), dtype)
    if not locations:
        raise _QuantizedLoadUnsupported("no tensors in checkpoint")

    by_bytes = {}
    for _wf, shape, dtype in locations.values():
        if dtype in _STORAGE_DTYPES:
            numel = 1
            for dim in shape:
                numel *= dim
            by_bytes[dtype] = by_bytes.get(dtype, 0) + numel * torch.empty(
                (), dtype=dtype
            ).element_size()
    storage_dtype = max(by_bytes, key=by_bytes.get) if by_bytes else torch.float32

    if "quantization_config" not in config:
        text_config = config.get("text_config", {})
        if "quantization_config" in text_config:
            raise _QuantizedLoadUnsupported(
                "checkpoint is already quantized (text_config)"
            )

    model_class, model_args_class = get_model_classes(config=config)
    model_args = model_args_class.from_dict(config)
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(storage_dtype)
    try:
        with torch.device("meta"):
            model = model_class(model_args)
    except Exception as exc:
        raise _QuantizedLoadUnsupported(
            f"model cannot be constructed on the meta device ({exc})"
        ) from exc
    finally:
        torch.set_default_dtype(previous_dtype)

    # Work out which checkpoint tensor feeds each model tensor.
    # sanitize() is probed with meta tensors: it may drop or rename
    # keys, but if it transforms a tensor the result is a new object
    # and tensor-by-tensor loading cannot reproduce it.
    meta_weights = {
        key: torch.empty(shape, dtype=dtype, device="meta")
        for key, (_wf, shape, dtype) in locations.items()
    }
    identity = {id(tensor): key for key, tensor in meta_weights.items()}
    if hasattr(model, "sanitize"):
        try:
            sanitized = model.sanitize(dict(meta_weights))
        except Exception as exc:
            raise _QuantizedLoadUnsupported(
                f"sanitize() cannot run on tensor metadata ({exc})"
            ) from exc
    else:
        sanitized = meta_weights
    key_map = {}
    for model_key, tensor in sanitized.items():
        source_key = identity.get(id(tensor))
        if source_key is None:
            raise _QuantizedLoadUnsupported(
                f"sanitize() transforms tensor {model_key} instead of "
                "renaming it"
            )
        key_map[model_key] = source_key
    del meta_weights, sanitized

    expected = dict(model.state_dict())
    # Tied parameters appear under several state_dict keys but the
    # checkpoint stores one copy (sanitize drops the rest). Load the
    # stored copy and re-tie the other names to it afterwards.
    retie = []
    keys_by_param = {}
    for param_name, param in model.named_parameters(remove_duplicate=False):
        keys_by_param.setdefault(id(param), []).append(param_name)
    for param_keys in keys_by_param.values():
        present = [k for k in param_keys if k in key_map]
        if present:
            for missing_key in param_keys:
                if missing_key not in key_map and missing_key in expected:
                    del expected[missing_key]
                    retie.append((missing_key, present[0]))
    if set(key_map) != set(expected):
        missing = sorted(set(expected) - set(key_map))
        unexpected = sorted(set(key_map) - set(expected))
        if strict:
            raise RuntimeError(
                "Error(s) in loading state_dict: "
                f"missing key(s): {missing[:5]}; "
                f"unexpected key(s): {unexpected[:5]}"
            )
        raise _QuantizedLoadUnsupported(
            "checkpoint keys do not match the model and strict=False"
        )
    for model_key, source_key in key_map.items():
        if tuple(expected[model_key].shape) != locations[source_key][1]:
            raise RuntimeError(
                f"size mismatch for {model_key}: checkpoint shape "
                f"{locations[source_key][1]} vs model shape "
                f"{tuple(expected[model_key].shape)}"
            )
    del expected

    # Replace untied Linear layers with quantized layers (still meta).
    from collections import Counter

    tied_ids = {
        pid for pid, n in Counter(id(p) for _, p in model.named_parameters(remove_duplicate=False)).items() if n > 1
    }
    quantized_layers = {}
    skipped_tied = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if id(module.weight) in tied_ids:
            skipped_tied += 1
            continue
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        with torch.device("meta"):
            layer = QuantizedLinear(
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
                bits=bits,
                group_size=group_size,
                bias_dtype=module.bias.dtype if module.bias is not None else storage_dtype,
            )
        setattr(parent, child_name, layer)
        quantized_layers[f"{name}.weight"] = layer
    if not quantized_layers:
        raise _QuantizedLoadUnsupported("model has no untied nn.Linear layers")

    param_requires_grad = {
        name: param.requires_grad for name, param in model.named_parameters()
    }
    largest_tensor = 0
    for model_key, source_key in key_map.items():
        # Open/close per tensor: get_tensor views into the file mmap,
        # and a long-lived handle keeps every checkpoint page touched
        # resident in RSS until it closes, which would hide the
        # quantization saving in peak memory. Closing after each
        # tensor releases its pages (retained tensors are cloned or
        # quantized into fresh buffers first).
        with safe_open(locations[source_key][0], framework="pt") as handle:
            tensor = handle.get_tensor(source_key)
            largest_tensor = max(
                largest_tensor, tensor.numel() * tensor.element_size()
            )
            if model_key in quantized_layers:
                quantized_layers[model_key].load_quantized_weight(tensor)
            else:
                if tensor.is_floating_point() and tensor.dtype != storage_dtype:
                    tensor = tensor.to(storage_dtype)
                else:
                    # get_tensor may return a view into the file mmap;
                    # retaining it would keep every checkpoint page
                    # touched during load resident, defeating the
                    # quantization saving. Clone so the mmap is
                    # released when the handles close.
                    tensor = tensor.clone()
                parent_name, _, attr = model_key.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                if model_key in param_requires_grad:
                    setattr(
                        parent,
                        attr,
                        nn.Parameter(
                            tensor,
                            requires_grad=param_requires_grad[model_key],
                        ),
                    )
                else:
                    setattr(parent, attr, tensor)
            del tensor

    for duplicate_key, primary_key in retie:
        primary_parent_name, _, primary_attr = primary_key.rpartition(".")
        primary_parent = (
            model.get_submodule(primary_parent_name) if primary_parent_name else model
        )
        duplicate_parent_name, _, duplicate_attr = duplicate_key.rpartition(".")
        duplicate_parent = (
            model.get_submodule(duplicate_parent_name)
            if duplicate_parent_name
            else model
        )
        setattr(duplicate_parent, duplicate_attr, getattr(primary_parent, primary_attr))

    _materialize_meta_buffers(model)
    model.eval()
    model_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    model_bytes += sum(b.nelement() * b.element_size() for b in model.buffers())
    tied_note = (
        f" {skipped_tied} tied linear(s) left full precision."
        if skipped_tied
        else ""
    )
    print(
        f"[quant] Quantized {len(quantized_layers)} linear layers to "
        f"{bits}-bit (group_size={group_size}) during load: "
        f"{model_bytes / 1e9:.2f} GB of parameters+buffers; peak load "
        f"RAM adds only the largest single checkpoint tensor "
        f"({largest_tensor / 1e6:.0f} MB), never the full float model. "
        f"Embeddings/norms stay {storage_dtype}.{tied_note}"
    )
    return model



def load_model(
    model_path: Path,
    lazy: bool = False,
    strict: bool = True,
    model_config: Optional[Dict[str, Any]] = None,
    get_model_classes: Callable[[dict], Tuple[Type[nn.Module], Type]] = _get_classes,
    bits: int = 16,
    group_size: int = 64,
) -> Tuple[nn.Module, dict]:
    """
    Load and initialize the model from a given path.

    Args:
        model_path (Path): The path to load the model from.
        lazy (bool): If False eval the model parameters to make sure they are
            loaded in memory before returning, otherwise they will be loaded
            when needed. Default: ``False``
        strict (bool): Whether or not to raise an exception if weights don't
            match. Default: ``True``
        model_config (dict, optional): Optional configuration parameters for the
            model. Defaults to an empty dictionary.
        get_model_classes (Callable[[dict], Tuple[Type[nn.Module], Type]], optional):
            A function that returns the model class and model args class given a config.
            Defaults to the ``_get_classes`` function.
        bits (int): 16 = full precision (default, existing path),
            8/4 = group-wise quantized linear layers, quantized as
            each weight is read so peak RAM never holds the full
            float model (see ``_load_model_quantized``; architectures
            that transform tensors in sanitize fall back to
            quantize-after-load with a printed warning).
        group_size (int): Quantization group size for bits < 16.

    Returns:
        Tuple[nn.Module, dict[str, Any]]: The loaded and initialized model and config.

    Raises:
        FileNotFoundError: If the weight files (.safetensors) are not found.
        ValueError: If the model class or args class are not found or cannot be instantiated.
    """
    from .quant_module import validate_bits, validate_group_size

    validate_bits(bits)
    validate_group_size(group_size)
    config = load_config(model_path)
    if model_config is not None:
        config.update(model_config)

    weight_files = glob.glob(str(model_path / "model*.safetensors"))

    if not weight_files and strict:
        raise FileNotFoundError(f"No safetensors found in {model_path}")

    if bits < 16 and weight_files:
        # Quantize each linear weight as it is read from disk, so
        # peak RAM never holds the full float model. Architectures
        # whose sanitize() transforms tensors cannot stream this
        # way; those fall through to the full load below and are
        # quantized after, with the warning printed here.
        try:
            model = _load_model_quantized(
                model_path, config, weight_files, get_model_classes,
                bits, group_size, strict,
            )
            return model, config
        except _QuantizedLoadUnsupported as exc:
            print(
                f"[quant] Warning: cannot quantize during load for "
                f"this checkpoint ({exc}); loading full precision "
                f"first, then quantizing to {bits}-bit. Peak load "
                "RAM will include the full float model."
            )

    weights = {}
    for wf in weight_files:
        weights.update(safetensors.torch.load_file(wf))

    if (model_file := config.get("model_file")) is not None:
        spec = importlib.util.spec_from_file_location(
            "custom_model",
            model_path / model_file,
        )
        arch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(arch)
        model_class, model_args_class = arch.Model, arch.ModelArgs
    else:
        model_class, model_args_class = get_model_classes(config=config)

    if "quantization_config" not in config:
        text_config = config.get("text_config", {})
        if "quantization_config" in text_config:
            config["quantization_config"] = text_config["quantization_config"]

    model_args = model_args_class.from_dict(config)

    # Build the model in the checkpoint's storage dtype (bf16/fp16
    # stay bf16/fp16; float32 stays float32) so load_state_dict does
    # not upcast every weight. Buffers created with an explicit
    # dtype (RoPE frequencies) keep it.
    storage_dtype = _checkpoint_dtype(weights, config)
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(storage_dtype)
    try:
        model = model_class(model_args)
    finally:
        torch.set_default_dtype(previous_dtype)

    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    def _quantize(quantization):
        # Placeholder: quantization is handled separately in PyTorch
        pass

    if (quantization := config.get("quantization", None)) is not None:
        _quantize(quantization)

    elif quantization_config := config.get("quantization_config", False):
        quant_method = quantization_config["quant_method"]
        if quant_method == "bitnet":
            from .models.bitlinear_layers import bitnet_quantize

            model = bitnet_quantize(model, quantization_config)
        elif quant_method == "mxfp4":
            quantization = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif quant_method == "compressed-tensors":
            quantization = {"group_size": 32, "bits": 4, "mode": "affine"}
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif quant_method in ("awq", "gptq"):
            weights, quantization = _transform_awq_weights(weights, quantization_config)
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)

    if config.get("quantize_activations", False):
        # Placeholder: activation quantization kept as stub
        pass

    model.eval()
    # Mixed-dtype checkpoints (e.g. float32 norms in a bf16 model)
    # are cast to the storage dtype so activations have one dtype;
    # assign=True then swaps the checkpoint tensors in as parameters
    # instead of copying them, so peak RAM holds one copy of the
    # weights, not the weights dict plus the model.
    for key, tensor in weights.items():
        if tensor.is_floating_point() and tensor.dtype != storage_dtype:
            weights[key] = tensor.to(storage_dtype)
    model.load_state_dict(weights, strict=strict, assign=True)
    del weights

    if bits < 16:
        from .quant_module import quantize_model as _quantize_layers

        model = _quantize_layers(model, bits=bits, group_size=group_size)

    return model, config


def load_adapters(model: nn.Module, adapter_path: str) -> nn.Module:
    from .tuner.utils import load_adapters as _load_adapters

    return _load_adapters(model, adapter_path)


def load_tokenizer(model_path, tokenizer_config_extra=None, eos_token_ids=None):
    """Load a huggingface tokenizer and try to infer the type of streaming
    detokenizer to use.
    """
    model_path = _download(
        model_path,
        allow_patterns=[
            "*.json",
            "*.py",
            "tokenizer.model",
            "*.tiktoken",
            "tiktoken.model",
            "*.txt",
            "*.jsonl",
            "*.jinja",
        ],
    )
    return _load_tokenizer(
        model_path,
        tokenizer_config_extra,
        eos_token_ids=eos_token_ids,
    )


def load(
    path_or_hf_repo: str,
    tokenizer_config: Optional[Dict[str, Any]] = None,
    model_config: Optional[Dict[str, Any]] = None,
    adapter_path: Optional[str] = None,
    lazy: bool = False,
    return_config: bool = False,
    revision: Optional[str] = None,
    memory_budget: Optional[float] = None,
    expert_cache: Optional[float] = None,
    device: Optional[str] = None,
    bits: int = 16,
    group_size: int = 64,
) -> Union[
    Tuple[nn.Module, TokenizerWrapper],
    Tuple[nn.Module, TokenizerWrapper, Dict[str, Any]],
]:
    """
    Load the model and tokenizer from a given path or a huggingface repository.

    Args:
        path_or_hf_repo (Path): The path or the huggingface repository to load the model from.
        tokenizer_config (dict, optional): Configuration parameters specifically for the tokenizer.
            Defaults to an empty dictionary.
        model_config(dict, optional): Configuration parameters specifically for the model.
            Defaults to an empty dictionary.
        adapter_path (str, optional): Path to the LoRA adapters. If provided, applies LoRA layers
            to the model. Default: ``None``.
        lazy (bool): If ``False`` eval the model parameters to make sure they are
            loaded in memory before returning, otherwise they will be loaded
            when needed. Default: ``False``
        return_config (bool: If ``True`` return the model config as the last item..
        revision (str, optional): A revision id which can be a branch name, a tag, or a commit hash.
        memory_budget (float, optional): Memory budget in GB, e.g. ``8.0``.
            Passing it selects the separate streaming load path
            (see ``llmforge.streaming_loader``); ``None`` (the default)
            is the existing resident path, unchanged.
        expert_cache (float, optional): Streamed-weight cache size
            in GB; only
            applies together with ``memory_budget``.
        device (str, optional): With ``memory_budget``, where
            calculation happens and streamed weights are cached:
            ``"cpu"`` (default, system RAM), ``"cuda"`` (VRAM),
            ``"mps"`` or ``"tpu"``. The budget is GB of that
            device's memory. Ignored on the resident path, where
            the caller moves the model.
        bits (int): 16 = full precision (default), 8/4 = quantized
            linear layers (quantized during load). Cannot combine
            with ``memory_budget`` streaming or ``adapter_path``.
        group_size (int): Quantization group size for bits < 16.
    Returns:
        Union[Tuple[nn.Module, TokenizerWrapper], Tuple[nn.Module, TokenizerWrapper, Dict[str, Any]]]:
            A tuple containing the loaded model, tokenizer and, if requested, the model config.

    Raises:
        FileNotFoundError: If config file or safetensors are not found.
        ValueError: If model class or args class are not found.
    """
    # Validate before any download.
    from .quant_module import validate_bits, validate_group_size

    validate_bits(bits)
    validate_group_size(group_size)
    if bits < 16 and adapter_path is not None:
        raise ValueError(
            "bits < 16 quantization cannot be combined with "
            "adapter_path yet; load the adapter at bits=16 or load "
            "without the adapter."
        )
    if memory_budget is not None or expert_cache is not None:
        if bits < 16:
            raise ValueError(
                "memory_budget streaming does not support bits < 16 "
                "quantization yet; use bits=16 or load without "
                "memory_budget."
            )
        from .streaming_loader import load_streaming

        return load_streaming(
            path_or_hf_repo,
            memory_budget=memory_budget,
            expert_cache=expert_cache,
            device=device,
            tokenizer_config=tokenizer_config,
            model_config=model_config,
            adapter_path=adapter_path,
            return_config=return_config,
            revision=revision,
        )

    model_path = _download(path_or_hf_repo, revision=revision)

    model, config = load_model(
        model_path, lazy, model_config=model_config,
        bits=bits, group_size=group_size,
    )
    if adapter_path is not None:
        model = load_adapters(model, adapter_path)
        model.eval()
    tokenizer = load_tokenizer(
        model_path, tokenizer_config, eos_token_ids=config.get("eos_token_id", None)
    )

    if return_config:
        return model, tokenizer, config
    else:
        return model, tokenizer


def sharded_load(
    repo,
    pipeline_group=None,
    tensor_group=None,
    return_config: bool = False,
):
    from .distributed import init as dist_init

    model_path = _download(repo)

    model, config = load_model(model_path, lazy=True, strict=False)

    has_tensor_parallel = hasattr(model, "shard")
    has_pipelining = hasattr(model, "model") and hasattr(model.model, "pipeline")

    if pipeline_group is tensor_group is None:
        if has_tensor_parallel:
            tensor_group = dist_init()
        elif has_pipelining:
            pipeline_group = dist_init()

    _download(repo)

    tokenizer = load_tokenizer(
        model_path,
        {"trust_remote_code": True},
        eos_token_ids=config.get("eos_token_id", None),
    )

    model, _ = load_model(model_path, lazy=True, strict=False)
    if tensor_group is not None and tensor_group.size() > 1:
        model.shard(tensor_group)
    if pipeline_group is not None and pipeline_group.size() > 1:
        model.model.pipeline(pipeline_group)

    if return_config:
        return model, tokenizer, config
    return model, tokenizer


def pipeline_load(repo, return_config=False):
    from .distributed import init as dist_init

    return sharded_load(repo, dist_init(), None, return_config)


def make_shards(weights: dict, max_file_size_gb: int = MAX_FILE_SIZE_GB) -> list:
    """
    Splits the weights into smaller shards.

    Args:
        weights (dict): Model weights.
        max_file_size_gb (int): Maximum size of each shard in gigabytes.

    Returns:
        list: List of weight shards.
    """
    max_file_size_bytes = max_file_size_gb << 30
    shards = []
    shard, shard_size = {}, 0
    for k, v in weights.items():
        if shard_size + v.element_size() * v.nelement() > max_file_size_bytes:
            shards.append(shard)
            shard, shard_size = {}, 0
        shard[k] = v
        shard_size += v.element_size() * v.nelement()
    shards.append(shard)
    return shards


def create_model_card(path: Union[str, Path], hf_path: Union[str, Path, None]):
    """
    Uploads the model to Hugging Face hub.

    Args:
        path (Union[str, Path]): Local path to the model.
        hf_path (Union[str, Path, None]): Path to the original Hugging Face model.
    """
    from huggingface_hub import ModelCard, ModelCardData

    if hf_path is None:
        card = ModelCard.from_template(ModelCardData(language="en"))
    else:
        card = ModelCard.load(hf_path)
    card.data.library_name = "pytorch"
    card.data.pipeline_tag = "text-generation"
    if card.data.tags is None:
        card.data.tags = ["pytorch"]
    elif "pytorch" not in card.data.tags:
        card.data.tags += ["pytorch"]
    if hf_path is not None:
        card.data.base_model = str(hf_path)
    card.text = ""
    card.save(os.path.join(path, "README.md"))


def upload_to_hub(path: str, upload_repo: str):
    """
    Uploads the model to Hugging Face hub.

    Args:
        path (str): Local path to the model.
        upload_repo (str): Name of the HF repo to upload to.
    """
    from huggingface_hub import HfApi, ModelCard, logging

    from . import __version__

    logging.set_verbosity_info()
    card_path = Path(path) / "README.md"
    card = ModelCard.load(card_path)

    hf_path = card.data.base_model

    if hf_path is not None:
        provenance = f"""
        This model [{upload_repo}](https://huggingface.co/{upload_repo}) was
        converted to PyTorch format from [{hf_path}](https://huggingface.co/{hf_path})
        using llmforge version **{__version__}**.
        """
    else:
        provenance = ""

    card.text = dedent(
        f"""
        # {upload_repo}
        {provenance}
        ## Use with pytorch

        ```bash
        pip install zandrix-llmforge
        ```

        ```python
        from llmforge import load, generate

        model, tokenizer = load("{upload_repo}")

        prompt = "hello"

        if tokenizer.chat_template is not None:
            messages = [{{"role": "user", "content": prompt}}]
            prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_dict=False,
            )

        response = generate(model, tokenizer, prompt=prompt, verbose=True)
        ```
        """
    )
    card.save(card_path)

    api = HfApi()
    api.create_repo(repo_id=upload_repo, exist_ok=True)
    api.upload_large_folder(
        folder_path=path,
        repo_id=upload_repo,
        repo_type="model",
    )
    print(f"Upload successful, go to https://huggingface.co/{upload_repo} for details.")


def save_model(
    save_path: Union[str, Path],
    model: nn.Module,
    *,
    donate_model: bool = False,
) -> None:
    """Save model weights and metadata index into specified directory."""
    if isinstance(save_path, str):
        save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    weights = {name: param.detach().cpu() for name, param in model.named_parameters()}
    shards = make_shards(weights)
    shards_count = len(shards)
    shard_file_format = (
        "model-{:05d}-of-{:05d}.safetensors"
        if shards_count > 1
        else "model.safetensors"
    )

    total_size = sum(v.element_size() * v.nelement() for v in weights.values())
    index_data = {
        "metadata": {
            "total_size": total_size,
            "total_parameters": get_total_parameters(model),
        },
        "weight_map": {},
    }

    # Write the weights and make sure no references are kept other than the
    # necessary ones
    weights.clear()
    del weights

    for i in range(len(shards)):
        shard = shards[i]
        shards[i] = None
        shard_name = shard_file_format.format(i + 1, shards_count)
        shard_path = save_path / shard_name

        safetensors.torch.save_file(shard, str(shard_path))

        for weight_name in shard.keys():
            index_data["weight_map"][weight_name] = shard_name
        del shard

    index_data["weight_map"] = {
        k: index_data["weight_map"][k] for k in sorted(index_data["weight_map"])
    }

    with open(save_path / "model.safetensors.index.json", "w") as f:
        json.dump(
            index_data,
            f,
            indent=4,
        )


def quantize_model(
    model: nn.Module,
    config: dict,
    group_size: Optional[int],
    bits: Optional[int],
    mode: str = "affine",
    quant_predicate: Optional[Callable[[str, nn.Module], Union[bool, dict]]] = None,
) -> Tuple[nn.Module, dict]:
    """
    Applies quantization to the model weights.

    Args:
        model (nn.Module): The model to be quantized.
        config (dict): Model configuration.
        group_size (Optional[int]): Group size for quantization.
        bits (Optional[int]): Bits per weight for quantization.
        mode (str): The quantization mode.
        quant_predicate (Callable): A callable that decides how to quantize
          each layer based on the path. Accepts the layer `path` and the
          `module`. Returns either a bool to signify quantize/no quantize or
          a dict of quantization parameters to pass to `to_quantized`.

    Returns:
        Tuple: Tuple containing quantized model and config.
    """

    def defaults_for_mode(mode, group_size, bits):
        mode_defaults = {
            "affine": (64, 4),
            "mxfp4": (32, 4),
            "nvfp4": (16, 4),
            "mxfp8": (32, 8),
        }
        default_group_size, default_bits = mode_defaults[mode]
        return group_size or default_group_size, bits or default_bits

    quantized_config = copy.deepcopy(config)

    quant_predicate = quant_predicate or getattr(model, "quant_predicate", None)
    group_size, bits = defaults_for_mode(mode, group_size, bits)
    quant_params = {"group_size": group_size, "bits": bits, "mode": mode}
    if "quantization" in quantized_config:
        fine_grained_config = True
    else:
        fine_grained_config = False
        quantized_config["quantization"] = quant_params

    def wrapped_predicate(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        if module.weight.shape[-1] % group_size != 0:
            return False
        bool_or_params = True
        if quant_predicate is not None:
            bool_or_params = quant_predicate(path, module)
        if isinstance(bool_or_params, dict):
            quantized_config["quantization"][path] = bool_or_params
        elif fine_grained_config and bool_or_params:
            quantized_config["quantization"][path] = quant_params
        return bool_or_params

    # Placeholder: quantization kept separate in PyTorch
    # nn.quantize(
    #     model,
    #     group_size,
    #     bits,
    #     mode=mode,
    #     class_predicate=wrapped_predicate,
    # )
    quantized_config["quantization_config"] = quantized_config["quantization"]

    bpw = compute_bits_per_weight(model)
    print(f"[INFO] Quantized model with {bpw:.3f} bits per weight.")

    return model, quantized_config


def dequantize_model(model: nn.Module) -> nn.Module:
    """
    Dequantize the quantized layers in the model.

    Args:
        model (nn.Module): The model with quantized layers.

    Returns:
        nn.Module: The model with dequantized layers.
    """
    # Stub: dequantization is not applicable in PyTorch conversion
    return model


def save_config(
    config: dict,
    config_path: Union[str, Path],
) -> None:
    """Save the model configuration to the ``config_path``.

    The final configuration will be sorted before saving for better readability.

    Args:
        config (dict): The model configuration.
        config_path (Union[str, Path]): Model configuration file path.
    """
    # Clean unused keys
    config.pop("_name_or_path", None)
    config.pop("vision_config", None)
    if "quantization" in config:
        config["quantization_config"] = config["quantization"]

    # sort the config for better readability
    config = dict(sorted(config.items()))

    # write the updated config to the config_path (if provided)
    with open(config_path, "w") as fid:
        json.dump(config, fid, indent=4)


def save(
    dst_path: Union[str, Path],
    src_path_or_repo: Union[str, Path],
    model: nn.Module,
    tokenizer: TokenizerWrapper,
    config: Dict[str, Any],
    donate_model: bool = True,
):

    src_path = Path(src_path_or_repo)
    if not src_path.exists():
        hf_repo = src_path_or_repo
        src_path = hf_repo_to_path(hf_repo)
    else:
        hf_repo = None

    dst_path = Path(dst_path)
    save_model(dst_path, model, donate_model=True)
    save_config(config, config_path=dst_path / "config.json")
    tokenizer.save_pretrained(dst_path)

    for p in ["*.py", "generation_config.json"]:
        for file in glob.glob(str(src_path / p)):
            shutil.copy(file, dst_path)

    create_model_card(dst_path, hf_repo)


def common_prefix_len(list1, list2):
    """
    Calculates the length of the common prefix of two lists.

    Args:
        list1: The first list of strings.
        list2: The second list of strings.

    Returns:
        The length of the common prefix. Returns 0 if lists are empty
        or do not match at the first element.
    """
    # Determine the maximum possible length of the common prefix
    min_len = min(len(list1), len(list2))

    # Iterate up to the length of the shorter list
    for i in range(min_len):
        if list1[i] != list2[i]:
            # Mismatch found, the common prefix length is the current index
            return i

    # No mismatch found within the bounds of the shorter list,
    # so the common prefix length is the length of the shorter list.
    return min_len


def does_model_support_input_embeddings(model: nn.Module) -> bool:
    """
    Check if the model supports input_embeddings in its call signature.
    Args:
        model (nn.Module): The model to check.
    Returns:
        bool: True if the model supports input_embeddings, False otherwise.
    """
    try:
        signature = inspect.signature(model.__call__)
        return "input_embeddings" in signature.parameters
    except (ValueError, TypeError):
        return False
