# CPU-first with optional CUDA

Mythmaker targets CPU-only machines first. `requirements.txt` pins CPU PyTorch;
CUDA is an optional separate install, and `--device auto` chooses CUDA only when
a usable device is present. Checkpoints read tensors on CPU and move them to the
parameter device so runs cross CPU/CUDA.

## Considered Options

- **CUDA-first**: faster on GPU hosts, but the project's stated environment is
  CPU-first and a CUDA-only default would break the common case.
- **CPU-only**: simpler, but excludes the optional acceleration the dashboard
  and device resolver already expose.

## Consequences

- CI runs the CPU-only suite; CUDA is validated with a manual smoke checklist.
- Reinstalling `requirements.txt` replaces a CUDA wheel, so it must be installed
  last or into a separate environment.
