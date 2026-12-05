"""Device discovery and execution-mode helpers shared by training and the UI.

The repository installs CPU-only PyTorch by default. These helpers let the
same code base run on CPU-only hosts and on optional CUDA installations without
importing CUDA-specific modules at import time.
"""

from __future__ import annotations

import torch

DEVICE_CHOICES = ("auto", "cpu", "cuda")


def cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - a broken driver must not crash startup
        return False


def cuda_device_count() -> int:
    if not cuda_available():
        return 0
    try:
        return max(0, int(torch.cuda.device_count()))
    except Exception:  # noqa: BLE001 - treat probe failures as unavailable
        return 0


def cuda_device_name(index: int = 0) -> str | None:
    if not cuda_available():
        return None
    try:
        return str(torch.cuda.get_device_name(index))
    except Exception:  # noqa: BLE001 - name is optional metadata
        return None


def resolve_device(requested: str = "auto") -> str:
    """Resolve auto/cpu/cuda to the concrete torch device string."""
    value = (requested or "auto").strip().lower()
    if value not in DEVICE_CHOICES:
        raise ValueError(
            f"unknown device {requested!r}; choose one of: "
            + ", ".join(DEVICE_CHOICES))
    if value == "cpu":
        return "cpu"
    if value == "cuda":
        if cuda_available() and cuda_device_count() > 0:
            return "cuda"
        raise ValueError(
            "CUDA requested but no usable CUDA device is available; install a "
            "CUDA-enabled PyTorch build or use --device cpu/auto")
    return "cuda" if cuda_available() and cuda_device_count() > 0 else "cpu"


def device_name(device: str) -> str:
    if device == "cuda":
        return cuda_device_name() or "CUDA device"
    return "CPU"


def device_details() -> dict:
    """JSON-friendly device inventory for the dashboard."""
    available = cuda_available()
    count = cuda_device_count() if available else 0
    return {
        "cuda": bool(available and count > 0),
        "count": count,
        "name": cuda_device_name(0) if available and count else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def free_vram_gib() -> float | None:
    """Free memory on the current CUDA device, in GiB, or None if unavailable."""
    if not (cuda_available() and cuda_device_count() > 0):
        return None
    try:
        free, _total = torch.cuda.mem_get_info()
        return float(free) / 2**30
    except Exception:  # noqa: BLE001 - the caller treats None as unknown
        return None
