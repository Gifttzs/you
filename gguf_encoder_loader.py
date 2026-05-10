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
        qt   = GGMLQuantizationType(tensor.tensor_type)
        data = bytes(tensor.data)

        if qt == GGMLQuantizationType.F32:
            arr = np.frombuffer(data, dtype=np.float32)
        elif qt == GGMLQuantizationType.F16:
            arr = np.frombuffer(data, dtype=np.float16).astype(np.float32)
        elif qt == GGMLQuantizationType.BF16:
            u16 = np.frombuffer(data, dtype=np.uint16).astype(np.uint32)
            arr = (u16 << 16).view(np.float32)
        else:
            arr = gguf_dequantize(data, qt).astype(np.float32)

        # GGUF stores dims innermost-first; reverse for PyTorch
        shape = torch.Size(reversed(tensor.shape))
        n     = shape.numel()
        t     = torch.from_numpy(arr[:n].copy()).reshape(shape)

        state_dict[tensor.name] = t.to(device)

    return state_dict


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
