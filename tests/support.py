"""Shared test fixtures that are cheap to build at runtime.

Scripts under ``scripts/`` may import this after adding ``tests/`` to
``sys.path``. Keep it dependency-free and deterministic.
"""

from __future__ import annotations


def qwen_native_tokenizer() -> dict:
    """A small, valid Qwen-shaped BPE tokenizer JSON.

    Real parity runs use ``data/datasets/qwen-test/tokenizer.json`` when it is
    present. On a clean checkout that generated file is absent, so tests fall
    back to this fixture: 60,000-token BPE vocab, 22 added special tokens, and
    ``<|endoftext|>`` at id 60,000, which mirrors the shape the restricted
    Qwen builder expects.
    """
    reserved = (50_000, 50_001, 50_002, 50_003)
    vocab = {f"t{i}": i for i in range(60_000) if i not in reserved}
    vocab.update({"t0t1": 50_000, "a": 50_001, "b": 50_002, "ab": 50_003})
    contents = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    contents += [f"<|special{i}|>" for i in range(19)]
    added = [
        {
            "id": 60_000 + i,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, content in enumerate(contents)
    ]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Whitespace", "invert": False},
        "post_processor": None,
        "decoder": {"type": "BPEDecoder", "suffix": ""},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [["a", "b"], ["t0", "t1"], ["t50000", "t1"]],
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
        },
    }
