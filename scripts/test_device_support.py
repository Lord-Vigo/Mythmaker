import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "scripts"))

import device_support  # noqa: E402
import train  # noqa: E402


def resolution_smoke():
    saved = (device_support.cuda_available, device_support.cuda_device_count,
             device_support.cuda_device_name)
    try:
        device_support.cuda_available = lambda: False
        device_support.cuda_device_count = lambda: 0
        device_support.cuda_device_name = lambda index=0: None
        assert device_support.resolve_device("auto") == "cpu"
        assert device_support.resolve_device("cpu") == "cpu"
        try:
            device_support.resolve_device("cuda")
        except ValueError as exc:
            assert "CUDA requested" in str(exc)
        else:
            raise AssertionError("explicit CUDA should fail without a device")
        try:
            device_support.resolve_device("npu")
        except ValueError as exc:
            assert "unknown device" in str(exc)
        else:
            raise AssertionError("invalid device should fail")

        device_support.cuda_available = lambda: True
        device_support.cuda_device_count = lambda: 1
        device_support.cuda_device_name = lambda index=0: "Mock CUDA"
        assert device_support.resolve_device("auto") == "cuda"
        assert device_support.resolve_device("cuda") == "cuda"
        assert device_support.device_name("cuda") == "Mock CUDA"
        assert device_support.device_details() == {
            "cuda": True, "count": 1, "name": "Mock CUDA",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
    finally:
        (device_support.cuda_available, device_support.cuda_device_count,
         device_support.cuda_device_name) = saved


def amp_setup_smoke():
    ctx, scaler = train.amp_setup("auto", "cpu")
    with ctx:
        pass
    assert scaler is None
    ctx, scaler = train.amp_setup("off", "cuda")
    assert scaler is None

    old = torch.cuda.is_bf16_supported
    try:
        torch.cuda.is_bf16_supported = lambda: True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ctx, scaler = train.amp_setup("auto", "cuda")
        assert ctx.fast_dtype == torch.bfloat16
        assert scaler is not None and not scaler.is_enabled()
    finally:
        torch.cuda.is_bf16_supported = old


def optimizer_state_device_smoke():
    param = torch.empty(2, device="meta")
    optimizer = SimpleNamespace(param_groups=[{"params": [param]}], state={})
    saved = {
        "param_groups": [{"params": [0]}],
        "state": {0: {
            "step": torch.tensor(7),
            "exp_avg": torch.ones(2),
            "exp_avg_sq": torch.ones(2),
        }},
    }
    train.load_optimizer_state(optimizer, saved)
    state = optimizer.state[param]
    pending = optimizer._pending_owned_states[param]
    for key in ("step", "exp_avg", "exp_avg_sq"):
        assert state[key].device.type == "cpu", (key, state[key].device)
        assert pending[key].device.type == "cpu", (key, pending[key].device)
    train.materialize_owned_states(optimizer)
    for key in ("step", "exp_avg", "exp_avg_sq"):
        assert state[key].device.type == "meta", (key, state[key].device)


def cli_error_smoke():
    if device_support.cuda_available():
        return
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train.py"),
         "--device", "cuda"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "CUDA requested" in (proc.stderr + proc.stdout), proc.stderr


def main():
    resolution_smoke()
    amp_setup_smoke()
    optimizer_state_device_smoke()
    cli_error_smoke()
    print("device support smoke tests passed")


if __name__ == "__main__":
    main()
