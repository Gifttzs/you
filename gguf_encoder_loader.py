"""
Drop-in loader: load a GGUF text encoder wherever safetensors is expected.

Usage (monkey-patch approach):
    import gguf_encoder_loader
    gguf_encoder_loader.patch()          # from this point safetensors.torch.load_file
                                         # transparently handles .gguf files too

Or use the helper directly:
    from gguf_encoder_loader import load_encoder
    state_dict = load_encoder("flux2-klein-9b-uncensored-q6_k.gguf")
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Core loader
# ---------------------------------------------------------------------------

def load_encoder(path: str | Path, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Load a GGUF text-encoder and return a PyTorch state dict."""
    try:
        from gguf import GGUFReader, GGMLQuantizationType
        from gguf.quants import dequantize as gguf_dequantize
    except ImportError:
        raise ImportError("gguf package required: pip install gguf")

    reader = GGUFReader(str(path), "r")
    state_dict: dict[str, torch.Tensor] = {}

    for tensor in reader.tensors:
        qt = GGMLQuantizationType(tensor.tensor_type)

        # tensor.data is a numpy memmap (float32/float16 for F32/F16, raw
        # uint8 for every other type).  gguf's dequantize() needs an ndarray,
        # not bytes, so keep it as an array all the way through.
        data = np.asarray(tensor.data)

        if qt == GGMLQuantizationType.F32:
            arr = data.view(np.float32)
        elif qt == GGMLQuantizationType.F16:
            arr = data.view(np.float16).astype(np.float32)
        elif qt == GGMLQuantizationType.BF16:
            u16 = data.view(np.uint16).astype(np.uint32)
            arr = (u16 << 16).view(np.float32)
        else:
            arr = gguf_dequantize(data, qt).astype(np.float32)

        # GGUF stores dims innermost-first; reverse for PyTorch.
        # tensor.shape holds numpy uint64 values -> cast to plain ints.
        shape = torch.Size(int(d) for d in reversed(tensor.shape))
        t     = torch.from_numpy(_fit(arr, shape))

        state_dict[tensor.name] = t.to(device)

    return state_dict


def _fit(arr: np.ndarray, shape: torch.Size) -> np.ndarray:
    """Trim block padding (if any) and reshape to `shape`."""
    arr = np.atleast_2d(arr)
    cols = shape[-1] if shape else arr.shape[-1]
    if arr.shape[-1] > cols:          # rows padded up to a whole quant block
        arr = arr[..., :cols]
    out = np.ascontiguousarray(arr.reshape(tuple(shape)))
    # F32/F16 tensors are views on a read-only memmap; torch needs writable
    return out if out.flags.writeable else out.copy()


# ---------------------------------------------------------------------------
# Monkey-patch for safetensors.torch.load_file
# ---------------------------------------------------------------------------

_original_load_file: Any = None


def _patched_load_file(filename: str | Path, device: str = "cpu",
                       **kwargs: Any) -> dict[str, torch.Tensor]:
    p = Path(filename)
    if p.suffix.lower() == ".gguf":
        return load_encoder(p, device=device)
    return _original_load_file(filename, device=device, **kwargs)


def patch() -> None:
    """Monkey-patch safetensors.torch.load_file to also accept .gguf files."""
    global _original_load_file

    try:
        import safetensors.torch as _st
    except ImportError:
        raise ImportError("safetensors package required: pip install safetensors")

    if _original_load_file is not None:
        return  # already patched

    _original_load_file  = _st.load_file
    _st.load_file        = _patched_load_file

    # Also patch the module-level reference many libraries use
    if "safetensors.torch" in sys.modules:
        sys.modules["safetensors.torch"].load_file = _patched_load_file


def unpatch() -> None:
    """Restore the original safetensors.torch.load_file."""
    global _original_load_file
    if _original_load_file is None:
        return
    import safetensors.torch as _st
    _st.load_file = _original_load_file
    if "safetensors.torch" in sys.modules:
        sys.modules["safetensors.torch"].load_file = _original_load_file
    _original_load_file = None
