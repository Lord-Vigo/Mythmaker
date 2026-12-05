"""Verify the training environment: libraries, CPU config, and GPU detection."""

import platform
import subprocess
import sys


def main() -> None:
    print("=" * 60)
    print("Environment verification")
    print("=" * 60)

    print(f"\nPython        : {sys.version.split()[0]} ({platform.machine()})")

    import numpy as np
    import torch
    import transformers
    import datasets
    import matplotlib
    import tqdm

    from device_support import device_details, resolve_device

    print(f"torch         : {torch.__version__}")
    print(f"transformers  : {transformers.__version__}")
    print(f"datasets      : {datasets.__version__}")
    print(f"numpy         : {np.__version__}")
    print(f"matplotlib    : {matplotlib.__version__}")
    print(f"tqdm          : {tqdm.__version__}")

    # --- CPU configuration ---
    print("\n--- CPU ---")
    torch.set_num_threads(torch.get_num_threads())
    print(f"Logical cores : {torch.get_num_threads()}")
    print(f"MKL enabled   : {torch.backends.mkl.is_available()}")
    print(f"oneDNN (MKLDNN): {torch.backends.mkldnn.is_available()}")

    # Quick compute sanity check on CPU
    a = torch.randn(1024, 1024)
    b = torch.randn(1024, 1024)
    c = a @ b
    assert c.shape == (1024, 1024) and torch.isfinite(c).all()
    print("Matmul check  : OK (1024x1024 @ 1024x1024)")

    # --- Accelerator detection ---
    print("\n--- Accelerators ---")
    details = device_details()
    print(f"CUDA available   : {details['cuda']}")
    print(f"auto device      : {resolve_device('auto')}")
    if details["cuda"]:
        print(f"CUDA version     : {details['cuda_version']}")
        print(f"CUDA devices     : {details['count']}")
        for index in range(details["count"]):
            print(f"  [{index}] {torch.cuda.get_device_name(index)}")
    else:
        print("CUDA build       : none (CPU-only PyTorch)")
        print("                   install an optional CUDA-enabled PyTorch "
              "build to use --device cuda")
    try:
        import intel_extension_for_pytorch as ipex  # noqa: F401

        print(f"IPEX available   : True, XPU count: {torch.xpu.device_count()}")
    except ImportError:
        print("IPEX available   : False")

    # PCIe detection of the Intel UHD 620
    print("\n--- PCIe display hardware ---")
    try:
        lspci = subprocess.run(
            ["lspci"], capture_output=True, text=True, check=True
        ).stdout
        gpu_lines = [
            line
            for line in lspci.splitlines()
            if any(k in line.lower() for k in ("vga", "3d controller", "display"))
        ]
        if gpu_lines:
            for line in gpu_lines:
                print(f"Detected: {line}")
        else:
            print("No display controller found via lspci")
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"lspci unavailable: {e}")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
