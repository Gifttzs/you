#!/usr/bin/env python3
"""
Convert a GGUF text encoder to safetensors format.

Works with all GGUF quantization types (Q4_K, Q6_K, Q8_0, F16, F32, BF16, …).

Usage:
    python convert_gguf_to_safetensors.py flux2-klein-9b-uncensored-q6_k.gguf
    python convert_gguf_to_safetensors.py input.gguf -o encoder.safetensors --dtype bf16
"""

import argparse
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------

def _require(package: str, pip_name: str | None = None) -> None:
    import importlib
    try:
        importlib.import_module(package)
    except ImportError:
        name = pip_name or package
        print(f"ERROR: package '{name}' is required.  Install with:\n"
              f"    pip install {name}")
        sys.exit(1)


_require("gguf")
_require("torch")
_require("safetensors", "safetensors")

import numpy as np
import torch
from safetensors.torch import save_file
import gguf
from gguf import GGUFReader, GGMLQuantizationType


# ---------------------------------------------------------------------------
# Dtype helpers
# ---------------------------------------------------------------------------

DTYPE_MAP = {
    "f32":  torch.float32,
    "f16":  torch.float16,
    "bf16": torch.bfloat16,
}


# ---------------------------------------------------------------------------
# Dequantization
# ---------------------------------------------------------------------------

def _dequantize(raw_data: np.ndarray, qtype: int) -> np.ndarray:
    """Return a float32 numpy array, dequantized from any GGUF qtype.

    `raw_data` must be the numpy array exposed by GGUFReader (float32/float16
    for F32/F16, raw uint8 otherwise).  gguf's own dequantize() reshapes the
    array it is handed, so passing bytes raises AttributeError.
    """
    qt   = GGMLQuantizationType(qtype)
    data = np.asarray(raw_data)

    if qt == GGMLQuantizationType.F32:
        return data.view(np.float32)

    if qt == GGMLQuantizationType.F16:
        return data.view(np.float16).astype(np.float32)

    if qt == GGMLQuantizationType.BF16:
        u16 = data.view(np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32)

    # All k-quant and legacy quant types
    from gguf.quants import dequantize
    return dequantize(data, qt).astype(np.float32)


def _fit(arr: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Trim block padding (if any), reshape to `shape` and make it writable."""
    arr  = np.atleast_2d(arr)
    cols = shape[-1] if shape else arr.shape[-1]
    if arr.shape[-1] > cols:          # rows padded up to a whole quant block
        arr = arr[..., :cols]
    out = np.ascontiguousarray(arr.reshape(shape))
    # F32/F16 tensors are views on a read-only memmap; torch needs writable
    return out if out.flags.writeable else out.copy()


# ---------------------------------------------------------------------------
# Main converter
# ---------------------------------------------------------------------------

def convert(input_path: Path, output_path: Path, out_dtype: torch.dtype) -> None:
    print(f"Reading  {input_path}  ({input_path.stat().st_size / 1024**3:.2f} GB) …")
    reader = GGUFReader(str(input_path), "r")

    # -- metadata summary --------------------------------------------------
    arch = None
    for key, field in reader.fields.items():
        if key == "general.architecture":
            arch = bytes(field.parts[-1]).decode("utf-8", errors="replace")
    if arch:
        print(f"Architecture: {arch}")
    print(f"Tensors: {len(reader.tensors)}\n")

    state_dict: dict[str, torch.Tensor] = {}
    total = len(reader.tensors)

    for idx, tensor in enumerate(reader.tensors, 1):
        name   = tensor.name
        qtype  = tensor.tensor_type
        # GGUF stores dimensions innermost-first → reverse for PyTorch.
        # tensor.shape holds numpy uint64 values → cast to plain ints.
        shape  = tuple(int(d) for d in reversed(tensor.shape))
        qt_str = GGMLQuantizationType(qtype).name

        src_shape = [int(d) for d in tensor.shape]
        print(f"[{idx:>{len(str(total))}}/{total}]  {name}  {src_shape} → {list(shape)}  ({qt_str})",
              end="", flush=True)

        arr = _dequantize(tensor.data, qtype)
        t   = torch.from_numpy(_fit(arr, shape)).to(out_dtype)
        state_dict[name] = t

        mb = t.nelement() * t.element_size() / 1024**2
        print(f"  {t.dtype}  {mb:.1f} MB", flush=True)

    print(f"\nSaving {len(state_dict)} tensors → {output_path} …")
    save_file(state_dict, str(output_path))
    size_gb = output_path.stat().st_size / 1024**3
    print(f"Done.  Output: {size_gb:.2f} GB")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a GGUF text encoder to safetensors format"
    )
    parser.add_argument("input",
                        help="Path to the source .gguf file")
    parser.add_argument("-o", "--output",
                        help="Destination .safetensors file "
                             "(default: same name, .safetensors extension)")
    parser.add_argument("--dtype", choices=list(DTYPE_MAP), default="f16",
                        help="Output tensor dtype (default: f16)")
    args = parser.parse_args()

    input_path  = Path(args.input)
    output_path = Path(args.output) if args.output \
                  else input_path.with_suffix(".safetensors")

    if not input_path.exists():
        parser.error(f"File not found: {input_path}")

    convert(input_path, output_path, DTYPE_MAP[args.dtype])


if __name__ == "__main__":
    main()
