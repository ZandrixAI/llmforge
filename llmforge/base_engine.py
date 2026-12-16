"""
LLMForge - Base Engine for Inference and RL
Provides common model loading, device handling, quantization, and forward pass logic.
""" 

import os
from typing import Generator, List, Optional

import torch
import torch.nn as nn

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

_TPU_AVAILABLE = False
try:
    import torch_xla.core.xla_model as xm

    _TPU_AVAILABLE = True
except ImportError:
    pass


def _format_params(n: int) -> str:
    """Human-readable parameter count (4.9M, 135M, 0.6B, 70B)."""
    if n >= 1_000_000_000:
        return f"{n / 1e9:.1f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.0f}M" if n >= 10_000_000 else f"{n / 1e6:.1f}M"
    return f"{n / 1e3:.0f}K"


def available_devices() -> dict:
    """Return a dict of available devices with info."""
    devices = {"cpu": {"name": "CPU", "available": True}}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        devices["cuda"] = {
            "name": f"CUDA ({props.name})",
            "available": True,
            "memory": f"{props.total_memory / 1e9:.1f} GB",
        }
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices["mps"] = {"name": "MPS (Apple Silicon)", "available": True}
    if _TPU_AVAILABLE:
        devices["tpu"] = {"name": f"TPU ({xm.xla_device()})", "available": True}
    return devices


def _detect_device() -> str:
    """Auto-detect best device: CUDA > TPU > MPS > CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if _TPU_AVAILABLE:
        return "tpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _validate_device(device: str) -> str:
    """Validate and return device string."""
    device = device.lower().strip()
    if device == "auto":
        return _detect_device()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use device='cpu' or device='mps'.")
    if device == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError(
                "MPS is not available. Use device='cpu' or device='cuda'."
            )
    if device == "tpu":
        if not _TPU_AVAILABLE:
            raise RuntimeError(
                "TPU is not available. Install torch_xla or use device='cpu'."
            )
    if device not in ("cpu", "cuda", "mps", "tpu"):
        raise ValueError(
            f"Unknown device '{device}'. Choose from: cpu, cuda, mps, tpu, auto"
        )
    return device


def _torch_device(device: str) -> torch.device:
    """Map an llmforge device name to the torch device that runs it.

    ``tpu`` is llmforge's name; torch_xla registers the device type
    as ``xla``, so ``model.to("tpu")`` / ``torch.tensor(...,
    device="tpu")`` would fail without this mapping.
    """
    if device == "tpu":
        return xm.xla_device()
    return torch.device(device)


class BaseEngine:
    """
    Base engine providing common functionality for model loading, device handling,
    quantization, tensor parallelism, and core forward pass.

    Subclasses should implement generation-specific logic.
    """

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        tensor_parallel: Optional[bool] = None,
        bits: int = 16,
        offload: bool = False,
        memory_budget: Optional[float] = None,
        expert_cache: Optional[float] = None,
        group_size: int = 64,
        trust_remote_code: bool = False,
    ):
        """
        Args:
            model_name: HuggingFace model name or local path
            device: "cuda", "cpu", "mps", "tpu", "auto", or None (auto-detect)
            tensor_parallel: Auto-shard across GPU + CPU if model too large
            bits: Quantization bits (16=full precision, 8=INT8,
                  4=INT4 group-wise quantized linear layers, quantized
                  during load so peak RAM never holds the full float
                  model). Anything else is an error.
            group_size: Quantization group size for bits < 16.
            trust_remote_code: Execute Python code shipped in the
                checkpoint (tokenizer/model_file). Default False:
                loading a model must not run its code.
            offload: Enable layer offloading (layers move GPU↔CPU on-the-fly)
            memory_budget: Memory budget as a float in GB (e.g. 8.0).
                Passing it selects the separate streaming load path
                (MoE experts for granitemoe/olmoe, dense transformer
                layers for qwen2/qwen3); None (the default) is the
                existing resident path. The budget is GB of the
                selected device's memory: system RAM on cpu, VRAM on
                cuda, MPS unified memory, TPU HBM — streamed weights
                are cached on that device, where calculation happens.
            expert_cache: Streamed-weight cache size as a float in GB
                (experts for MoE models, layers for dense Qwen); only
                applies together with memory_budget.
        """
        # Validate bits before device checks or any download: an
        # unsupported value must error, never silently load dense.
        from llmforge.quant_module import validate_bits, validate_group_size

        validate_bits(bits)
        validate_group_size(group_size)
        self.bits = bits
        self.group_size = group_size
        self.model_name = model_name
        self.device = _validate_device(device) if device else _detect_device()
        self.memory_budget = memory_budget
        self.expert_cache = expert_cache
        streaming = memory_budget is not None or expert_cache is not None
        if streaming:
            # Validate before any download; combos the streaming MVP
            # does not support are errors, never silently ignored.
            from llmforge.expert_cache import validate_budgets

            validate_budgets(memory_budget, expert_cache)
            if offload:
                raise ValueError(
                    "memory_budget streaming does not support offload=True "
                    "yet; the expert cache is the offloading mechanism."
                )
            if tensor_parallel:
                raise ValueError(
                    "memory_budget streaming does not support tensor "
                    "parallelism yet; pass tensor_parallel=False."
                )
        if tensor_parallel is None:
            # Historical default: on for the resident path. Streaming
            # rejects an explicit True above and runs single-device.
            tensor_parallel = not streaming

        from llmforge.utils import load

        self.model, self.tokenizer = load(
            model_name,
            tokenizer_config={"trust_remote_code": trust_remote_code},
            memory_budget=memory_budget,
            expert_cache=expert_cache,
            bits=bits,
            group_size=group_size,
            device=self.device if streaming else None,
        )
        self.model.eval()

        model_bytes = sum(
            p.element_size() * p.nelement() for p in self.model.parameters()
        )
        model_bytes += sum(
            b.element_size() * b.nelement() for b in self.model.buffers()
        )

        if offload:
            from llmforge.offload import OffloadedLayer
            import psutil

            ram_avail = psutil.virtual_memory().available
            gpu_mem = 0
            if torch.cuda.is_available():
                gpu_mem = torch.cuda.get_device_properties(0).total_memory

            if model_bytes > gpu_mem * 0.8:
                gpu_budget = gpu_mem * 0.6
                gpu_used = 0
                for name, module in list(self.model.named_modules()):
                    if isinstance(module, nn.Linear):
                        mod_mem = sum(
                            p.element_size() * p.nelement() for p in module.parameters()
                        )
                        if gpu_used + mod_mem > gpu_budget:
                            parent_name = ".".join(name.split(".")[:-1])
                            parent = (
                                self.model.get_submodule(parent_name)
                                if parent_name
                                else self.model
                            )
                            submodule_name = name.split(".")[-1]
                            setattr(parent, submodule_name, OffloadedLayer(module))
                            gpu_used = 0
                        else:
                            gpu_used += mod_mem

        if tensor_parallel:
            try:
                from llmforge.tensor_parallel import auto_tensor_parallel

                self.model = auto_tensor_parallel(self.model)
                print(f"[llmforge] Auto tensor parallelism enabled")
            except Exception:
                pass

        # Resident: move the whole model. Streaming: the trunk is
        # already on the device and streamed weights live in the
        # device cache outside parameters(), so this only re-affirms
        # trunk/buffer placement.
        self.model = self.model.to(_torch_device(self.device))
        self.model_params = sum(p.numel() for p in self.model.parameters())
        from llmforge.quant_module import QuantizedLinear

        self.model_params += sum(
            module.in_features * module.out_features
            for module in self.model.modules()
            if isinstance(module, QuantizedLinear)
        )
        if streaming:
            # Streamed weights live on disk, not in parameters().
            info = self.model.streaming_info
            self.model_params += info.get(
                "total_streamed_params", info.get("total_expert_params", 0)
            )
        self._use_rust = False
        self._tensor_parallel = tensor_parallel

        print(
            f"[llmforge] Model: {model_name} | "
            f"Params: {_format_params(self.model_params)} | "
            f"Device: {self.device} | "
            f"Bits: {bits}"
        )

    def streaming_stats(self) -> dict:
        """Streaming cache/budget stats for this engine."""
        stats = getattr(self.model, "streaming_stats", None)
        if stats is None:
            raise RuntimeError(
                "streaming_stats() only applies when the model was "
                "loaded with memory_budget (float, in GB)."
            )
        return stats()

    def _get_eos_ids(self) -> set:
        """Get end-of-sequence token IDs."""
        eos_ids = set()
        if (
            hasattr(self.tokenizer, "eos_token_id")
            and self.tokenizer.eos_token_id is not None
        ):
            eos_ids.add(self.tokenizer.eos_token_id)
        if hasattr(self.tokenizer, "eos_token_ids"):
            for eos_id in self.tokenizer.eos_token_ids:
                eos_ids.add(eos_id)
        return eos_ids

    def _forward(self, input_ids: torch.Tensor):
        """Single-shot forward pass, no KV cache. Returns last-token logits.

        Generation goes through generate_step with a real prompt cache
        (see InferenceEngine); this stays for callers that just need the
        logits for one sequence.
        """
        with torch.no_grad():
            # Ensure input is 2D [batch, seq]
            if len(input_ids.shape) == 1:
                input_ids = input_ids.unsqueeze(0)
            
            #print(f"DEBUG _forward: input_ids shape: {input_ids.shape}", flush=True)

            outputs = self.model(input_ids)

            # Handle different model output formats
            if isinstance(outputs, tuple):
                logits = outputs[0]
            elif hasattr(outputs, "logits"):
                logits = outputs.logits
            else:
                # Raw tensor output
                logits = outputs

            # Get last token logits
            if len(logits.shape) == 3:
                # [batch, seq, vocab] -> [batch, vocab]
                logits = logits[0, -1, :]
            elif len(logits.shape) == 2:
                # [seq, vocab] -> [vocab]
                logits = logits[-1, :]
            else:
                logits = logits.squeeze()

            return logits.unsqueeze(0)  # Return [1, vocab]

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        bits: Optional[int] = None,
        device: Optional[str] = None,
        offload: Optional[bool] = None,
        use_accelerate: bool = False,
        memory_budget: Optional[float] = None,
        expert_cache: Optional[float] = None,
        group_size: int = 64,
        trust_remote_code: bool = False,
    ):
        """
        Load any model (including 400B-500B param models) with automatic
        quantization and offloading.

        Examples:
            # 400B model on 6GB GPU + 16GB RAM + disk
            engine = BaseEngine.from_pretrained("meta-llama/Llama-3-405B", bits=4)

            # Use Accelerate for 100B+ models needing disk offloading
            engine = BaseEngine.from_pretrained("meta-llama/Llama-3-70B", bits=16, offload=False, use_accelerate=True)
        """
        from llmforge.quant_module import validate_bits, validate_group_size

        if bits is not None:
            validate_bits(bits)
        validate_group_size(group_size)
        if memory_budget is not None or expert_cache is not None:
            if use_accelerate:
                raise ValueError(
                    "memory_budget streaming cannot be combined with "
                    "use_accelerate=True."
                )
            return cls(
                model_name,
                device=device,
                bits=16 if bits is None else bits,
                offload=False if offload is None else offload,
                memory_budget=memory_budget,
                expert_cache=expert_cache,
                group_size=group_size,
            )
        if bits is None:
            bits = 4
        if offload is None:
            offload = True
        if use_accelerate:
            if bits != 16:
                raise ValueError(
                    "use_accelerate=True does not support bits < 16 "
                    "quantization yet; pass bits=16 or load without "
                    "use_accelerate so weights quantize during load."
                )
            if offload:
                raise ValueError(
                    "use_accelerate=True already shards/offloads the "
                    "model; pass offload=False with it."
                )
            from llmforge.offload import AccelerateOffload

            model, tokenizer = AccelerateOffload.load_model(model_name)
            engine = cls.__new__(cls)
            engine.model_name = model_name
            engine.device = _validate_device(device) if device else _detect_device()
            engine.bits = bits
            engine.group_size = group_size
            engine.memory_budget = None
            engine.expert_cache = None
            engine.model = model
            engine.tokenizer = tokenizer
            engine.model_params = sum(p.numel() for p in model.parameters())
            engine._use_rust = False
            engine._tensor_parallel = False
            print(f"[llmforge] Model: {model_name} (Accelerate auto-sharded)")
            return engine

        return cls(
            model_name, device=device, bits=bits, offload=offload,
            group_size=group_size,
        )
