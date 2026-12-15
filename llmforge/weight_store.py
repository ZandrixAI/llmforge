"""Lazy safetensors weight store for the streaming load path.

Indexes checkpoint shards (tensor name -> shard, shape, dtype, byte
offsets) from their safetensors headers via ``safe_open``, then
materializes individual tensors, or one dim-0 slice of a stacked
tensor, on demand. Whole shards are never loaded into RAM the way
the resident ``load_model`` path does.

Tensor bytes are read with ``os.pread`` rather than through the
memory map: pages touched through an mmap count toward the process
RSS, so streaming gigabytes of experts through a map inflates peak
RSS with reclaimable page cache and makes the memory budget look
broken. ``pread`` keeps those pages in the kernel cache, out of the
process accounting.
"""

import glob
import json
import os
import struct
from pathlib import Path

import torch
from safetensors import safe_open

_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I32": torch.int32,
    "F32": torch.float32,
    "I64": torch.int64,
    "F64": torch.float64,
}


class WeightStore:
    """Index over the ``model*.safetensors`` shards in a model directory."""

    def __init__(self, model_path):
        model_path = Path(model_path)
        files = sorted(glob.glob(str(model_path / "model*.safetensors")))
        if not files:
            raise FileNotFoundError(f"No safetensors found in {model_path}")
        self._fds = []
        self._index = {}  # name -> (fd, data_start, offsets, shape, dtype_str)
        for file in files:
            fd = os.open(file, os.O_RDONLY)
            self._fds.append(fd)
            header_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            header = json.loads(os.pread(fd, header_len, 8))
            data_start = 8 + header_len
            # Cross-check the header against safe_open's own index.
            with safe_open(file, framework="pt") as handle:
                names = set(handle.keys())
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                if name not in names:
                    raise ValueError(f"{file}: header/index mismatch for {name}")
                self._index[name] = (
                    fd,
                    data_start,
                    tuple(meta["data_offsets"]),
                    tuple(meta["shape"]),
                    meta["dtype"],
                )

    def __contains__(self, name):
        return name in self._index

    def keys(self):
        return self._index.keys()

    def shape(self, name):
        return self._index[name][3]

    def dtype(self, name):
        return self._index[name][4]

    def stored_bytes(self, name):
        """Bytes the tensor occupies in the checkpoint file."""
        _, _, (start, end), _, _ = self._index[name]
        return end - start

    def _read(self, name, byte_start, byte_len, shape):
        fd, data_start, (start, _), _, dtype = self._index[name]
        raw = os.pread(fd, byte_len, data_start + start + byte_start)
        if len(raw) != byte_len:
            raise IOError(f"short read for {name}: {len(raw)} of {byte_len} bytes")
        tensor = torch.frombuffer(bytearray(raw), dtype=_DTYPES[dtype])
        return tensor.reshape(shape)

    def get(self, name):
        """Materialize one whole tensor."""
        _, _, (start, end), shape, _ = self._index[name]
        return self._read(name, 0, end - start, shape)

    def get_slice(self, name, index):
        """Materialize ``tensor[index]`` (dim 0) of a stacked tensor."""
        _, _, (start, end), shape, _ = self._index[name]
        if not shape or not 0 <= index < shape[0]:
            raise IndexError(f"{name} has shape {shape}; no slice {index}")
        slice_bytes = (end - start) // shape[0]
        return self._read(name, index * slice_bytes, slice_bytes, shape[1:])

    def close(self):
        for fd in self._fds:
            os.close(fd)
        self._fds = []
        self._index = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
