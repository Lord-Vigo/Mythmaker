"""Show sample tokenized outputs to verify the pipeline works.

- Round-trips raw text through GPT-2 BPE (encode -> decode) to prove fidelity
- Decodes real token windows straight out of the train.bin / val.bin streams
- Exercises the data loaders end to end
"""

import json

import numpy as np
import torch
from transformers import AutoTokenizer, GPT2TokenizerFast, PreTrainedTokenizerFast

from data_loader import DATA_DIR, create_dataloaders, get_batch, load_meta

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")


def dataset_tokenizer(meta: dict):
    name = meta.get("tokenizer", "gpt2")
    tok_file = DATA_DIR / "tokenizer.json"
    if name in ("custom-bpe", "qwen2-restricted") and tok_file.exists():
        return PreTrainedTokenizerFast(tokenizer_file=str(tok_file),
                                       eos_token="<|endoftext|>")
    if name == "qwen2" and tok_file.exists():
        return AutoTokenizer.from_pretrained(str(DATA_DIR))
    return tokenizer


def roundtrip_demo():
    print("=" * 70)
    print("1) GPT-2 byte-level BPE round-trip (encode -> decode)")
    print("=" * 70)
    texts = [
        "Hello, how are you today?",
        "The transformer architecture revolutionized NLP.",
        "def train(model, dataloader):\n    for batch in dataloader: ...",
        "I need to isolate x on one side of the equation: 3x + 7 = 22.",
    ]
    for t in texts:
        ids = tokenizer.encode(t)
        back = tokenizer.decode(ids)
        print(f"\n  text:    {t!r}")
        print(f"  ids:     {ids}")
        print(f"  decoded: {back!r}")
        assert back == t, "round-trip mismatch!"
    print("\n  [ok] all round-trips exact")


def sample_files_demo():
    meta = load_meta()
    print("\n" + "=" * 70)
    print("2) Token streams in data/processed/")
    print("=" * 70)
    print(f"  meta: {json.dumps(meta, indent=10)}")

    dtype = np.dtype(meta.get("dtype", "uint16"))
    tok = dataset_tokenizer(meta)
    for split in ("train", "val"):
        data = np.memmap(DATA_DIR / f"{split}.bin", dtype=dtype, mode="r")
        eot = meta["eot_token_id"]
        eots = np.flatnonzero(data == eot)
        if len(eots) < 2:
            print(f"\n  [{split}.bin] {len(data):,} tokens | fewer than 2 EOT ids")
            continue
        ids = data[eots[0] + 1 : eots[1]].tolist()
        text = tok.decode(ids)
        print(f"\n  [{split}.bin] {len(data):,} tokens | first document: "
              f"{len(ids)} tokens")
        print(f"  ids:    {ids[:20]} ...")
        print(f"  text:   {text[:200]!r}")


def loader_demo():
    print("\n" + "=" * 70)
    print("3) Data loader batches (80/20 train/val)")
    print("=" * 70)
    train_loader, val_loader = create_dataloaders(batch_size=4, block_size=64,
                                                  num_workers=0)
    xb, yb = next(iter(train_loader))
    print(f"  train windows: {len(train_loader.dataset):,}  "
          f"batches: {len(train_loader):,}")
    print(f"  val   windows: {len(val_loader.dataset):,}  "
          f"batches: {len(val_loader):,}")
    print(f"  batch x: {tuple(xb.shape)} {xb.dtype} | y: {tuple(yb.shape)}")
    print(f"  x[0][:12]: {xb[0][:12].tolist()}")
    print(f"  y[0][:12]: {yb[0][:12].tolist()}  (targets = inputs shifted by 1)")
    assert torch.equal(xb[0, 1:], yb[0, :-1]), "shift misalignment!"
    print("  [ok] x/y next-token alignment verified")

    x, y = get_batch("val", batch_size=2, block_size=32)
    print(f"  random get_batch: x={tuple(x.shape)} y={tuple(y.shape)}")


if __name__ == "__main__":
    roundtrip_demo()
    sample_files_demo()
    loader_demo()
    print("\nALL CHECKS PASSED")
