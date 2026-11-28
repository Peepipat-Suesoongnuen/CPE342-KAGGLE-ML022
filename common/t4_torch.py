"""Torch import shim for this Windows machine.

Why: this environment's `torch` DLLs (caffe2_nvrtc.dll -> nvrtc64_120_0.dll) are
not found by the default loader, giving `OSError: [WinError 126]`. Registering
torch/lib as a DLL directory before importing torch fixes it (verified with
torch 2.11.0+cu128 on the RTX 5050, sm_120, bf16 OK).

Call `prepare()` before `import torch` in every script that uses torch.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path


def prepare() -> str | None:
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        return None
    lib = Path(spec.origin).parent / "lib"
    if not lib.exists():
        return None
    try:
        os.add_dll_directory(str(lib))
    except (AttributeError, OSError):
        pass
    os.environ["PATH"] = f"{lib}{os.pathsep}" + os.environ.get("PATH", "")
    return str(lib)


def get_amp_config(device) -> tuple:
    """Return (amp_dtype, use_grad_scaler) compatible with A100/L4/RTX5050 and T4/V100."""
    import torch

    if getattr(device, "type", str(device)) != "cuda":
        return torch.float32, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True
