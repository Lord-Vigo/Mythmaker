"""Offline MoE loss-landscape sweep for a saved checkpoint.

Usage:
  .venv/bin/python scripts/analyze_loss_landscape.py \
    --ckpt models/checkpoints/<run>.pt --run <run> --grid 9 --scale 0.02

Writes runs/<run>/loss_landscape.json for the dashboard's landscape panel.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "models"))

from data_loader import get_batch
from moe_gpt import MoEConfig, MoEGPT


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--grid", type=int, default=9)
    p.add_argument("--scale", type=float, default=0.02)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except (RuntimeError, ValueError, TypeError):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = MoEConfig(**ckpt["config"])
    if args.block_size:
        cfg.block_size = args.block_size
    device = ("cuda" if torch.cuda.is_available() and args.device == "auto"
              else args.device if args.device != "auto" else "cpu")
    model = MoEGPT(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    data_dir = Path(args.data_dir) if args.data_dir else PROJECT_ROOT / "data" / "processed"
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    params = [p for p in model.parameters() if p.requires_grad]
    dirs = []
    for _ in range(2):
        direction = []
        for p in params:
            d = torch.randn_like(p)
            n = d.norm()
            if n > 0:
                d.mul_(p.norm() / n)
            direction.append(d.to(device))
        dirs.append(direction)

    def loss_at():
        total = 0.0
        with torch.no_grad():
            for _ in range(max(1, args.batches)):
                x, y = get_batch("val", batch_size=args.batch_size,
                                 block_size=cfg.block_size, device=device,
                                 data_dir=data_dir)
                ce, _, _, _, _, _ = model(x, y)
                total += ce.item()
        return total / max(1, args.batches)

    grid = max(2, args.grid)
    alphas = [-1.0 + 2.0 * i / (grid - 1) for i in range(grid)]
    losses = [[0.0] * grid for _ in range(grid)]
    cur_a = cur_b = 0.0
    for ai, alpha in enumerate(alphas):
        for bi, beta in enumerate(alphas):
            da, db = (alpha - cur_a) * args.scale, (beta - cur_b) * args.scale
            for p, d1, d2 in zip(params, dirs[0], dirs[1]):
                p.data.add_(d1, alpha=da).add_(d2, alpha=db)
            cur_a, cur_b = alpha, beta
            losses[bi][ai] = round(loss_at(), 6)
    for p, d1, d2 in zip(params, dirs[0], dirs[1]):
        p.data.add_(d1, alpha=-cur_a * args.scale).add_(d2, alpha=-cur_b * args.scale)

    run_dir = PROJECT_ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else run_dir / "loss_landscape.json"
    out.write_text(json.dumps({
        "run": args.run,
        "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)
                          if ckpt_path.is_relative_to(PROJECT_ROOT) else ckpt_path),
        "data_dir": str(data_dir.relative_to(PROJECT_ROOT)
                        if data_dir.is_relative_to(PROJECT_ROOT) else data_dir),
        "seed": args.seed,
        "scale": args.scale,
        "grid": grid,
        "alpha": alphas,
        "beta": alphas,
        "loss": losses,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    print(f"[landscape] wrote {out} ({grid}x{grid}, scale {args.scale})")


if __name__ == "__main__":
    main()
