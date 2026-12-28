"""Load the weights of a reading model from a ``.safetensors`` file (or a PyTorch checkpoint).

The safetensors layout is simple and holds numbers only: 8 bytes with the header length, a JSON header naming each
array with its type, shape and position, then the raw little-endian data.  Loading it never runs code.  The network
settings are stored in the header's ``__metadata__`` under ``args``.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32,
          "I16": np.int16, "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_}


def read_safetensors(path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """(arrays by name, metadata)."""
    raw = Path(path).read_bytes()
    (size,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + size].decode("utf-8"))
    data = memoryview(raw)[8 + size:]
    metadata = header.pop("__metadata__", {})
    out = {}
    for name, info in header.items():
        begin, end = info["data_offsets"]
        array = np.frombuffer(data[begin:end], dtype=np.dtype(DTYPES[info["dtype"]]).newbyteorder("<"))
        out[name] = array.reshape(info["shape"]).copy()
    return out, metadata


def load_reader_weights(path, dev="cpu") -> tuple[dict, dict]:
    """(network settings, state dict) for ``riichiaudit.reader.net.ReaderNet``."""
    import torch

    path = Path(path)
    if path.suffix == ".safetensors":
        arrays, metadata = read_safetensors(path)
        state = {name: torch.from_numpy(value).to(dev) for name, value in arrays.items()}
        return json.loads(metadata["args"]), state
    checkpoint = torch.load(path, map_location=dev, weights_only=True)
    return checkpoint["args"], checkpoint["model"]
