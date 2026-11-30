"""Data loaders for pre-tokenized streams (data/processed/*.bin).

Provides:
  - LMTokenDataset: torch Dataset yielding (x, y) fixed-length next-token chunks
  - create_dataloaders(): train/val DataLoaders with batching (80/20 split)
  - get_batch(): random-sampled batches (nanoGPT style) as an alternative

The bin dtype comes from each dataset's meta.json ("dtype": uint16 for
gpt2-sized vocabs, uint32 for e.g. Qwen2's 151k).
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
DTYPE = np.uint16  # legacy default (bins without a meta.json)


def bin_dtype(data_dir: Path = DATA_DIR) -> np.dtype:
    """np dtype for the split bins: meta.json wins, legacy default uint16."""
    try:
        d = json.loads((Path(data_dir) / "meta.json").read_text()).get("dtype")
    except (OSError, json.JSONDecodeError, AttributeError):
        d = None
    return np.dtype(d) if d in ("uint16", "uint32") else DTYPE


class LMTokenDataset(Dataset):
    """Memmap-backed dataset of fixed-length token windows."""

    def __init__(self, split: str = "train", block_size: int = 256, data_dir: Path = DATA_DIR):
        data_dir = Path(data_dir)
        path = data_dir / f"{split}.bin"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python scripts/preprocess.py` first."
            )
        self.data = np.memmap(path, dtype=bin_dtype(data_dir), mode="r")
        self.block_size = block_size
        self.split = split

    def __len__(self):
        # number of non-overlapping windows that still leave one target token
        return max(1, (len(self.data) - 1) // self.block_size)

    def __getitem__(self, idx):
        start = idx * self.block_size
        chunk = torch.from_numpy(
            self.data[start : start + self.block_size + 1].astype(np.int64)
        )
        x, y = chunk[:-1], chunk[1:]  # inputs, next-token targets
        return x, y


def load_meta(data_dir: Path = DATA_DIR) -> dict:
    return json.loads((data_dir / "meta.json").read_text())


def create_dataloaders(batch_size: int = 32, block_size: int = 256,
                       num_workers: int = 2, data_dir: Path = DATA_DIR):
    """Sequentially-iterated DataLoaders for train/val with next-token batching."""
    train_ds = LMTokenDataset("train", block_size, data_dir)
    val_ds = LMTokenDataset("val", block_size, data_dir)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True, drop_last=True)
    return train_loader, val_loader


def get_batch(split: str, batch_size: int = 32, block_size: int = 256,
              device: str = "cpu", data_dir: Path = DATA_DIR):
    """Random batch of (x, y) from the split's token stream (nanoGPT style)."""
    data_dir = Path(data_dir)
    data = np.memmap(data_dir / f"{split}.bin", dtype=bin_dtype(data_dir),
                     mode="r")
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([
        torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix
    ])
    y = torch.stack([
        torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix
    ])
    if device != "cpu":
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y


if __name__ == "__main__":
    train_loader, val_loader = create_dataloaders(batch_size=8, block_size=128, num_workers=0)
    xb, yb = next(iter(train_loader))
    print(f"train windows: {len(train_loader.dataset):,} | val windows: {len(val_loader.dataset):,}")
    print(f"batch shapes: x={tuple(xb.shape)} y={tuple(yb.shape)} | dtype={xb.dtype}")
    x, y = get_batch("train", batch_size=4, block_size=64)
    print(f"get_batch sample: x={tuple(x.shape)}, first tokens: {x[0][:10].tolist()}")
